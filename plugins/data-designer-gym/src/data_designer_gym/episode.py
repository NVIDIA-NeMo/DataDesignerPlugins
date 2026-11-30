# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from http.cookiejar import parse_ns_headers
from time import time
from typing import Any

import httpx

from data_designer_gym.config import GymRequestConfig
from data_designer_gym.conversion import _source_value

_FEEDBACK_CALLBACKS: ContextVar[tuple[object, ...]] = ContextVar("gym_feedback_callbacks", default=())


class GymCallError(ValueError):
    """A request, transport, protocol, or incomplete harness failure."""

    def __init__(self, kind: str, reason: str, *, response: Any = None, http_status: int | None = None):
        super().__init__(reason)
        self.kind = kind
        self.response = response
        self.http_status = http_status


class _FeedbackCallbackError(Exception):
    def __init__(self, error: Exception):
        super().__init__(error)
        self.error = error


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
        self._feedback_callback_scope: object | None = None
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
    ) -> dict:
        """Send one JSON request. A caller can reuse its activation header on retry."""
        self._check_feedback_callback()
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
                    self._post(self._client, step, body, headers=headers), timeout=self._timeout
                )
            except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
                raise GymCallError("timeout", "Gym execution deadline exceeded") from exc
            except httpx.HTTPError as exc:
                raise GymCallError("transport", "Gym transport failed; request was not retried") from exc
            self._retain_headers(step, result)
            return result

    async def run_with_feedback(
        self,
        body: dict,
        *,
        activation_id: int,
        on_checkpoint: Callable[[dict], Awaitable[str | None]],
    ) -> dict:
        """Run an OpenCode activation with an optional reply to its first tool result.

        Callback errors propagate. Calling back into this episode raises RuntimeError.
        """
        self._check_feedback_callback()
        if type(activation_id) is not int or activation_id < 1:
            raise GymCallError("request", "activation_id must be a positive integer")
        if not isinstance(body, dict):
            raise GymCallError("request", "Gym request must be a JSON object")
        metadata = body.get("metadata")
        if metadata is not None and not isinstance(metadata, dict):
            raise GymCallError("request", "Gym request metadata must be a JSON object")
        body = {**body, "metadata": {**(metadata or {}), "agent_tool_feedback": "first"}}

        async with self._lock:
            if self._client is None or self._close_task is not None:
                raise RuntimeError("Gym calls require an active episode context")
            async with httpx.AsyncClient(timeout=self._timeout, follow_redirects=False, trust_env=False) as control:
                try:
                    return await asyncio.wait_for(
                        self._run_feedback(self._client, control, body, activation_id, on_checkpoint),
                        timeout=self._timeout,
                    )
                except _FeedbackCallbackError as exc:
                    callback_error = exc.error
                except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
                    raise GymCallError("timeout", "Gym execution deadline exceeded") from exc
                except httpx.HTTPError as exc:
                    raise GymCallError("transport", "Gym transport failed; request was not retried") from exc
                raise callback_error

    async def _run_feedback(
        self,
        client: httpx.AsyncClient,
        control: httpx.AsyncClient,
        body: dict,
        activation_id: int,
        on_checkpoint: Callable[[dict], Awaitable[str | None]],
    ) -> dict:
        activation = asyncio.create_task(
            self._post(
                client,
                GymRequestConfig(route="/v1/responses"),
                body,
                headers={"X-Ng-Agent-Activation": str(activation_id)},
            )
        )
        reply_started = asyncio.Event()
        feedback = asyncio.create_task(self._reply_to_checkpoint(control, activation_id, on_checkpoint, reply_started))
        try:
            done, _ = await asyncio.wait((activation, feedback), return_when=asyncio.FIRST_COMPLETED)
            if feedback in done:
                feedback.result()
            result = await activation
            if reply_started.is_set() and result.get("status") == "completed":
                await feedback
            return result
        finally:
            for task in (feedback, activation):
                if not task.done():
                    task.cancel()
            await asyncio.gather(feedback, activation, return_exceptions=True)

    async def _reply_to_checkpoint(
        self,
        client: httpx.AsyncClient,
        activation_id: int,
        on_checkpoint: Callable[[dict], Awaitable[str | None]],
        reply_started: asyncio.Event,
    ) -> None:
        route = GymRequestConfig(route="/v1/agent_sessions/tool_feedback")
        while True:
            result = await self._post(client, route, {"activation_id": activation_id}, retain_cookies=False)
            checkpoint = result.get("checkpoint")
            if checkpoint is not None:
                break
            await asyncio.sleep(0.1)
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("id"), str) or not checkpoint["id"]:
            raise GymCallError("response", "Gym returned an invalid tool feedback checkpoint")
        scope = self._feedback_callback_scope = object()
        token = _FEEDBACK_CALLBACKS.set((*_FEEDBACK_CALLBACKS.get(), scope))
        try:
            text = await on_checkpoint(checkpoint)
        except (asyncio.TimeoutError, httpx.HTTPError) as exc:
            raise _FeedbackCallbackError(exc) from exc
        finally:
            _FEEDBACK_CALLBACKS.reset(token)
            self._feedback_callback_scope = None
        if text is not None and (not isinstance(text, str) or not 0 < len(text) <= 8192):
            raise GymCallError("request", "Tool feedback must be null or a string of 1 to 8192 characters")
        reply = {"activation_id": activation_id, "checkpoint_id": checkpoint["id"], "text": text}
        reply_started.set()
        if (await self._post(client, route, reply, retain_cookies=False)).get("accepted") is not True:
            raise GymCallError("response", "Gym did not accept the tool feedback reply")

    async def close(self) -> list[dict[str, str]]:
        """Finish teardown once and return any failed cleanup steps."""
        self._check_feedback_callback()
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

    def _check_feedback_callback(self) -> None:
        if self._feedback_callback_scope in _FEEDBACK_CALLBACKS.get():
            raise RuntimeError("A feedback callback cannot call back into the same GymEpisode")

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
        allow_empty: bool = False,
        retain_cookies: bool = True,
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
        response = await client.request(step.method, endpoint + step.route, json=body, headers=call_headers)
        if retain_cookies:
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
                            self._post(client, step, body, allow_empty=True), timeout=self._cleanup_timeout
                        )
                    except (TypeError, ValueError, httpx.HTTPError, asyncio.TimeoutError) as exc:
                        self.cleanup_errors.append(
                            {"route": step.route, "failure_kind": getattr(exc, "kind", "cleanup")}
                        )
                    else:
                        self.cleanup_responses.append(response)
            finally:
                await client.aclose()
