# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Mapping, Sequence
from http.cookiejar import parse_ns_headers
from time import time
from typing import Any

import httpx

from data_designer_gym.config import GymRequestConfig
from data_designer_gym.conversion import _source_value


class GymCallError(ValueError):
    """A request, transport, protocol, or incomplete harness failure."""

    def __init__(self, kind: str, reason: str, *, response: Any = None, http_status: int | None = None):
        super().__init__(reason)
        self.kind = kind
        self.response = response
        self.http_status = http_status


def final_assistant_answer(response: dict) -> str:
    """Extract a terminal assistant message, rejecting unfinished tool loops."""
    if (
        response.get("status") not in (None, "completed")
        or response.get("incomplete_details")
        or response.get("error")
        or response.get("required_action")
    ):
        raise GymCallError("incomplete", "harness response is not completed")
    output = response.get("output")
    if not isinstance(output, list) or not output or not isinstance(output[-1], dict):
        raise GymCallError("incomplete", "harness response has no terminal assistant message")
    if not all(isinstance(item, dict) for item in output):
        raise GymCallError("response", "harness output must contain JSON objects")
    completed_calls = {
        item.get("call_id")
        for item in output
        if item.get("type") in ("function_call_output", "custom_tool_call_output")
    }
    if any(
        item.get("type") in ("function_call", "custom_tool_call")
        and (not item.get("call_id") or item["call_id"] not in completed_calls)
        for item in output
    ):
        raise GymCallError("incomplete", "harness response contains a pending tool call")
    message = output[-1]
    if (
        message.get("type") != "message"
        or message.get("role") != "assistant"
        or message.get("status") != "completed"
        or message.get("phase") == "commentary"
    ):
        raise GymCallError("incomplete", "harness response ends in an intermediate item")
    content = message.get("content")
    if not isinstance(content, list) or not all(isinstance(part, dict) for part in content):
        raise GymCallError("response", "assistant message content must be a list of objects")
    text = "".join(
        part["text"] for part in content if part.get("type") == "output_text" and isinstance(part.get("text"), str)
    )
    if not text.strip():
        raise GymCallError("incomplete", "harness has no final assistant text")
    return text


def _validate_call_timeout(timeout: float | None) -> None:
    if timeout is not None and not 0 < timeout < float("inf"):
        raise ValueError("Gym call timeout must be positive and finite")


def _load_bearer_token(name: str) -> str:
    token = os.environ.get(name)
    if not token:
        raise ValueError(f"missing Gym credential environment variable: {name}")
    if not token.isascii() or "\r" in token or "\n" in token:
        raise ValueError("Gym credentials must contain valid HTTP header values")
    return token


class GymEpisode:
    """Share session state across ordered calls to trusted Gym services.

    Use one async context per episode. Supply teardown requests before making
    calls so they can run after partial initialization or cancellation.
    """

    def __init__(
        self,
        endpoint: str,
        *,
        timeout: float = 60,
        cleanup: Sequence[tuple[GymRequestConfig, dict]] = (),
        cleanup_timeout: float = 10,
        bearer_token_env: str | None = None,
        bearer_tokens: Mapping[str, str] | None = None,
    ):
        validated_endpoint = GymRequestConfig.validate_endpoint(endpoint)
        if validated_endpoint is None:
            raise ValueError("Gym episode endpoint is required")
        if not 0 < timeout < float("inf") or not 0 < cleanup_timeout < float("inf"):
            raise ValueError("Gym episode timeouts must be positive and finite")
        self._endpoint = validated_endpoint
        self._timeout = timeout
        self._cleanup_requests = tuple(cleanup)
        self._cleanup_timeout = cleanup_timeout
        self._bearer_token_env = bearer_token_env
        self._tokens = dict(bearer_tokens or {})
        self._client: httpx.AsyncClient | None = None
        self._close_task: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        self._cookies: dict[str, str] = {}
        self._headers: dict[str, str] = {}
        self.cleanup_responses: list[dict] = []
        self.cleanup_errors: list[dict[str, str]] = []

    async def __aenter__(self) -> GymEpisode:
        if self._client is not None:
            raise RuntimeError("A GymEpisode can only be entered once")
        self._client = httpx.AsyncClient(timeout=self._timeout, follow_redirects=False, trust_env=False)
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        errors = await self.close()
        if exc_type is None and errors:
            raise GymCallError("cleanup", "Gym session cleanup failed")

    async def call(
        self,
        request: GymRequestConfig | str,
        body: dict,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> dict:
        """Send one JSON request, optionally overriding the episode deadline in seconds."""
        timeout = self._timeout if timeout is None else timeout
        _validate_call_timeout(timeout)
        step = GymRequestConfig(route=request) if isinstance(request, str) else request
        if not isinstance(body, dict):
            raise GymCallError("request", "Gym request must be a JSON object")
        if headers and any(key.lower() in ("authorization", "cookie", "host", "content-length") for key in headers):
            raise GymCallError("request", "Gym call headers cannot override transport or authentication headers")

        async with self._lock:
            if self._client is None or self._close_task is not None:
                raise RuntimeError("Gym calls require an active episode context")
            try:
                result = await asyncio.wait_for(
                    self._post(self._client, step, body, headers=headers, timeout=timeout), timeout=timeout
                )
            except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
                raise GymCallError("timeout", "Gym execution deadline exceeded") from exc
            except httpx.HTTPError as exc:
                raise GymCallError("transport", "Gym transport failed; request was not retried") from exc
            self._retain_headers(step, result)
            return result

    async def close(self) -> list[dict[str, str]]:
        """Finish teardown once and return any failed cleanup steps."""
        if self._client is None:
            return self.cleanup_errors
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._cleanup(self._client))
        cancelled = False
        while not self._close_task.done():
            try:
                await asyncio.shield(self._close_task)
            except asyncio.CancelledError:
                cancelled = True
        self._close_task.result()
        if cancelled:
            raise asyncio.CancelledError
        return self.cleanup_errors

    def _retain_headers(self, step: GymRequestConfig, result: dict) -> None:
        for header, path in step.response_headers.items():
            try:
                value = _source_value(result, path)
            except ValueError as exc:
                raise GymCallError("response", "initialization did not return the configured session token") from exc
            if not isinstance(value, str) or not value or not value.isascii() or "\r" in value or "\n" in value:
                raise GymCallError("response", "initialization returned an invalid session token")
            self._headers[header] = value

    async def _post(
        self,
        client: httpx.AsyncClient,
        step: GymRequestConfig,
        body: dict,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float,
        allow_empty: bool = False,
    ) -> dict:
        # Carry Gym cookies between the configured resource and agent hosts.
        client.cookies.clear()
        client.cookies.update(self._cookies)
        endpoint = step.endpoint or self._endpoint
        token_env = step.bearer_token_env
        if token_env is None and endpoint == self._endpoint:
            token_env = self._bearer_token_env
        call_headers = httpx.Headers(self._headers)
        if headers:
            call_headers.update(headers)
        if token_env:
            if token_env not in self._tokens:
                self._tokens[token_env] = _load_bearer_token(token_env)
            call_headers["Authorization"] = f"Bearer {self._tokens[token_env]}"
        response = await client.request(
            step.method, endpoint + step.route, json=body, headers=call_headers, timeout=timeout
        )
        self._retain_cookies(response)
        try:
            value = response.json()
            json.dumps(value, allow_nan=False)
            valid_json = True
        except ValueError:
            value = {"body_text": response.text}
            valid_json = False
        if not 200 <= response.status_code < 300:
            kind = "server" if response.status_code >= 500 else "http"
            raise GymCallError(
                kind, f"Gym returned HTTP {response.status_code}", response=value, http_status=response.status_code
            )
        if allow_empty and response.status_code == 204:
            return {}
        if not valid_json or not isinstance(value, dict):
            raise GymCallError(
                "response", "Gym must return a JSON object", response=value, http_status=response.status_code
            )
        return value

    def _retain_cookies(self, response: httpx.Response) -> None:
        # Deleted cookies are absent from HTTPX's response cookie jar.
        for parts in parse_ns_headers(response.headers.get_list("set-cookie")):
            name, _ = parts[0]
            attributes = dict(parts[1:])
            if "max-age" in attributes:
                try:
                    expired = int(attributes["max-age"]) <= 0
                except (TypeError, ValueError):
                    continue
            else:
                expires = attributes.get("expires")
                expired = expires is not None and expires <= time()
            if expired:
                # Let HTTPX validate the deletion's origin as a live cookie.
                live = [parts[0], ("max-age", "60")]
                live.extend((key, value) for key, value in parts[1:] if key not in {"max-age", "expires"})
                header = "; ".join(key if value is None else f"{key}={value}" for key, value in live)
                validation = httpx.Response(
                    response.status_code,
                    headers=[(b"set-cookie", header.encode(response.headers.encoding))],
                    request=response.request,
                )
                if name in validation.cookies:
                    self._cookies.pop(name, None)
        self._cookies.update({cookie.name: cookie.value for cookie in response.cookies.jar})

    async def _cleanup(self, client: httpx.AsyncClient) -> None:
        async with self._lock:
            try:
                for step, body in self._cleanup_requests:
                    try:
                        response = await asyncio.wait_for(
                            self._post(client, step, body, timeout=self._cleanup_timeout, allow_empty=True),
                            timeout=self._cleanup_timeout,
                        )
                    except (TypeError, ValueError, httpx.HTTPError, asyncio.TimeoutError) as exc:
                        self.cleanup_errors.append(
                            {"route": step.route, "failure_kind": getattr(exc, "kind", "cleanup")}
                        )
                    else:
                        self.cleanup_responses.append(response)
            finally:
                await client.aclose()
