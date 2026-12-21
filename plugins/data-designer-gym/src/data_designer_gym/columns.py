# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import monotonic
from typing import Any
from urllib.parse import quote
from uuid import uuid4

from data_designer.config.scheduling import SchedulingMetadata
from data_designer.engine.column_generators.generators.base import ColumnGenerator, ColumnGeneratorCellByCell

from data_designer_gym.config import GymColumnConfig, GymHarnessColumnConfig, GymRequestConfig, GymResourceColumnConfig
from data_designer_gym.conversion import _json_compatible, _json_value, _source_value
from data_designer_gym.episode import GymCallError, GymEpisode, _load_bearer_token

logger = logging.getLogger(__name__)
_artifact_executor: ThreadPoolExecutor | None


def _reset_artifact_executor() -> None:
    """Discard any inherited pool and lock in a forked child."""
    global _artifact_executor, _artifact_executor_lock, _active_artifact_writes
    _artifact_executor = None
    _artifact_executor_lock = Lock()
    _active_artifact_writes = 0


_reset_artifact_executor()
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_artifact_executor)


@contextmanager
def _use_artifact_executor() -> Iterator[ThreadPoolExecutor]:
    """Share a dedicated pool while artifact writes are pending."""
    global _artifact_executor, _active_artifact_writes
    with _artifact_executor_lock:
        if _artifact_executor is None:
            _artifact_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="gym-artifacts")
        executor = _artifact_executor
        _active_artifact_writes += 1
    try:
        yield executor
    finally:
        with _artifact_executor_lock:
            _active_artifact_writes -= 1
            if _active_artifact_writes == 0:
                _artifact_executor = None
                # The last caller has already waited for its write.
                executor.shutdown()


def _artifact_row_directory(row_id: str | None) -> str:
    if row_id is None:
        return "no-row-id"
    encoded = quote(row_id, safe="", errors="surrogatepass")
    digest = hashlib.sha256(row_id.encode(errors="surrogatepass")).hexdigest()
    return f"row-{encoded}-{digest[:16]}" if len(encoded) <= 200 else f"sha256-{digest}"


def _write_artifact(artifact: Path, evidence: dict, request: Any, response: Any) -> None:
    artifact.parent.mkdir(parents=True, exist_ok=True)
    temporary = artifact.with_suffix(".tmp")
    try:
        temporary.write_text(
            json.dumps({**evidence, "request": request, "response": response}, allow_nan=False),
            encoding="utf-8",
        )
        temporary.replace(artifact)
    except BaseException:
        with suppress(OSError):
            temporary.unlink(missing_ok=True)
        raise


async def _wait_through_cancellation(future: asyncio.Future) -> bool:
    """Wait for a future without cancelling it or consuming its result."""
    cancelled = False
    while not future.done():
        try:
            await asyncio.wait((future,))
        except asyncio.CancelledError:
            cancelled = True
    return cancelled


def gym_request_from_row(data: dict, config: GymRequestConfig) -> dict:
    """Assemble and validate a JSON object at the request boundary."""
    if config.request_column is not None:
        request = _json_value(_source_value(data, config.request_column), config.request_column)
    else:
        request = _json_compatible(config.request_values, "request_values")
        request.update(
            {key: _json_compatible(_source_value(data, path), path) for key, path in config.request_columns.items()}
        )
    if not isinstance(request, dict):
        raise ValueError("Gym request must be a JSON object")
    # HTTP JSON cannot carry NaN or Infinity, including values loaded from JSON strings.
    json.dumps(request, allow_nan=False)
    return request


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


def project_response(response: Any, fields: dict[str, str] | None) -> Any:
    """Select named JSON object paths, retaining null for missing optional fields."""
    if response is None or fields is None:
        return response
    projected = {}
    for name, path in fields.items():
        value = response
        for part in path.split("."):
            value = value.get(part) if isinstance(value, dict) else None
        projected[name] = value
    return projected


def gym_episode_outcome(response: dict) -> dict:
    """Validate Gym outcome fields separately from transport and task quality."""
    result, failure = response.get("result"), response.get("failure")
    if (result is None) == (failure is None) or not isinstance(result if failure is None else failure, dict):
        raise GymCallError("response", "Gym episode must contain exactly one result or failure object")
    outcome = result if failure is None else failure
    if failure is not None and (
        not isinstance(failure.get("failure_reason"), str) or not isinstance(failure.get("terminal"), bool)
    ):
        raise GymCallError("response", "Gym episode failure requires failure_reason and boolean terminal")
    metadata_fields = ("failure_kind", "stage") if failure is not None else ("failure_kind",)
    if any(outcome.get(field) is not None and not isinstance(outcome[field], str) for field in metadata_fields):
        raise GymCallError("response", "Gym episode failure metadata must be strings or null")
    reward = result.get("reward") if result is not None else None
    mask_sample = result.get("mask_sample") if result is not None else None
    if reward is not None and (isinstance(reward, bool) or not isinstance(reward, (int, float))):
        raise GymCallError("response", "Gym episode reward must be a number or null")
    if mask_sample is not None and not isinstance(mask_sample, bool):
        raise GymCallError("response", "Gym episode mask_sample must be a boolean or null")
    return {
        "episode_status": "failed" if failure is not None else "completed",
        "episode_failure_kind": outcome.get("failure_kind"),
        "episode_failure_reason": failure["failure_reason"] if failure is not None else None,
        "episode_failure_stage": failure.get("stage") if failure is not None else None,
        "episode_terminal": failure["terminal"] if failure is not None else None,
        "mask_sample": mask_sample,
        "reward": reward,
    }


class GymColumnGenerator(ColumnGeneratorCellByCell[GymColumnConfig]):
    """Execute one bounded, isolated Gym request per row without replaying it."""

    def _initialize(self) -> None:
        self._slots = BoundedSemaphore(self.config.max_parallel_requests)
        steps = [self.config]
        if self.config.session is not None:
            steps.extend((*self.config.session.initialize, *self.config.session.cleanup))
        self._tokens = {}
        for step in steps:
            if step.bearer_token_env is not None:
                self._tokens[step.bearer_token_env] = _load_bearer_token(step.bearer_token_env)
        column_key = hashlib.sha256(self.config.name.encode()).hexdigest()[:16]
        self._artifact_dir = self.base_dataset_path / "gym" / column_key
        self._artifact_dir.mkdir(parents=True, exist_ok=True)

    def get_scheduling_metadata(self) -> SchedulingMetadata:
        """Declare service-backed work for DD admission control."""
        endpoint_key = hashlib.sha256(self.config.endpoint.encode()).hexdigest()[:16]
        return SchedulingMetadata.custom_model(
            "data_designer_gym", endpoint_key, "v1", weight=self.config.max_parallel_requests
        )

    def generate(self, data: dict) -> dict:
        """Use DD's supported bridge when called synchronously."""
        return ColumnGenerator.generate(self, data)

    async def agenerate(self, data: dict) -> dict:
        """Retain the original row, evidence, and row-local lifecycle outcome."""
        attempt_id = uuid4().hex
        evidence = {
            "attempt_id": attempt_id,
            "column": self.config.name,
            "status": "failed",
            "row_id": None,
            "provenance": {},
            "started_at": None,
            "elapsed_s": None,
            "exception_type": None,
            "failure_stage": "request",
            "failure_route": None,
        }
        request = None
        response = None
        answer = None
        started = None
        acquired = False
        cleanup_requests = []
        try:
            row_id = _json_compatible(_source_value(data, self.config.row_id_column), self.config.row_id_column)
            if not isinstance(row_id, (str, int)) or isinstance(row_id, bool) or not str(row_id).strip():
                raise ValueError("row_id_column must contain a non-empty string or integer")
            evidence["row_id"] = str(row_id)
            provenance = {
                path: _json_compatible(_source_value(data, path), path) for path in self.config.provenance_columns
            }
            json.dumps(provenance, allow_nan=False)
            evidence["provenance"] = provenance
            request = gym_request_from_row(data, self.config)
            if isinstance(self.config, GymHarnessColumnConfig):
                if "input" not in request or request.get("stream") or request.get("background"):
                    raise ValueError("harness requests require input and foreground, non-streaming responses")
            setup_requests = []
            if self.config.session is not None:
                setup_requests = [(step, gym_request_from_row(data, step)) for step in self.config.session.initialize]
                cleanup_requests = [(step, gym_request_from_row(data, step)) for step in self.config.session.cleanup]
            evidence["failure_stage"] = "admission"
            try:
                await asyncio.wait_for(self._acquire(), timeout=self.config.queue_timeout)
            except asyncio.TimeoutError as exc:
                raise GymCallError("queue_timeout", "Gym admission deadline exceeded before sending a request") from exc
            acquired = True
            started = monotonic()
            evidence["started_at"] = datetime.now(timezone.utc).isoformat()
            episode = GymEpisode(
                self.config.endpoint,
                timeout=self.config.timeout,
                cleanup=cleanup_requests,
                cleanup_timeout=self.config.session.cleanup_timeout if self.config.session else 10,
                bearer_token_env=self.config.bearer_token_env,
                bearer_tokens=self._tokens,
            )
            try:
                async with episode:
                    response = await asyncio.wait_for(
                        self._execute(episode, setup_requests, request, evidence),
                        timeout=self.config.timeout,
                    )
                    if isinstance(self.config, GymHarnessColumnConfig):
                        answer = final_assistant_answer(response)
                    elif (
                        isinstance(self.config, GymResourceColumnConfig)
                        and self.config.response_protocol == "gym-episode"
                    ):
                        evidence.update(gym_episode_outcome(response))
                    evidence["status"] = "completed"
                    if cleanup_requests:
                        evidence.update(failure_stage="cleanup", failure_route=None)
            finally:
                if episode.cleanup_errors:
                    evidence["cleanup_errors"] = episode.cleanup_errors
                    if evidence["status"] == "completed":
                        evidence.update(status="failed", failure_route=episode.cleanup_errors[0]["route"])
                        answer = None
        except asyncio.CancelledError:
            evidence.update(status="cancelled", failure_kind="cancelled", failure_reason="Gym call was cancelled")
            raise
        except GymCallError as exc:
            evidence.update(failure_kind=exc.kind, failure_reason=str(exc))
            if exc.kind not in ("cleanup", "timeout", "transport"):
                evidence["http_status"] = exc.http_status
            if exc.kind in ("timeout", "transport") and exc.__cause__ is not None:
                evidence["exception_type"] = type(exc.__cause__).__name__
            if exc.response is not None:
                response = exc.response
        except asyncio.TimeoutError as exc:
            evidence.update(
                failure_kind="timeout",
                failure_reason="Gym execution deadline exceeded",
                exception_type=type(exc).__name__,
            )
        except (ValueError, TypeError) as exc:
            evidence.update(failure_kind="request", failure_reason=str(exc))
        finally:
            if started is not None:
                evidence["elapsed_s"] = monotonic() - started
            if acquired:
                self._slots.release()
            artifact_dir = self._artifact_dir
            if self.config.row_addressable_artifacts:
                artifact_dir /= _artifact_row_directory(evidence["row_id"])
            artifact = artifact_dir / f"{attempt_id}.json"
            evidence["artifact"] = str(artifact.relative_to(self.base_dataset_path))
            if evidence["status"] == "completed":
                evidence.update(failure_stage=None, failure_route=None)
            with _use_artifact_executor() as executor:
                write = asyncio.get_running_loop().run_in_executor(
                    executor, _write_artifact, artifact, evidence, request, response
                )
                write_cancelled = await _wait_through_cancellation(write)
            try:
                write.result()
            except OSError as exc:
                if failure_kind := evidence.get("failure_kind"):
                    logger.warning(
                        "Original Gym failure for attempt %s: kind=%s stage=%s http_status=%s exception_type=%s",
                        attempt_id,
                        failure_kind,
                        evidence["failure_stage"],
                        evidence.get("http_status"),
                        evidence.get("exception_type"),
                    )
                evidence.update(
                    status="failed",
                    failure_kind="storage",
                    failure_reason="Could not persist Gym evidence",
                    failure_stage="storage",
                    failure_route=None,
                    http_status=None,
                    exception_type=type(exc).__name__,
                    artifact=None,
                )
                answer = None
                logger.exception("Could not persist Gym evidence for attempt %s", attempt_id)
            finally:
                if write_cancelled:
                    raise asyncio.CancelledError
        # JSON payloads stay lossless and Parquet-safe even with mixed SQL values or empty objects.
        cell = {
            key: evidence.get(key)
            for key in (
                "attempt_id",
                "column",
                "status",
                "row_id",
                "failure_kind",
                "failure_reason",
                "failure_stage",
                "failure_route",
                "http_status",
                "started_at",
                "elapsed_s",
                "exception_type",
                "artifact",
            )
        }
        cell["provenance_json"] = json.dumps(evidence["provenance"])
        cell["cleanup_errors_json"] = json.dumps(evidence.get("cleanup_errors", []))
        if isinstance(self.config, GymResourceColumnConfig) and self.config.response_protocol == "gym-episode":
            cell.update(
                {
                    key: evidence.get(key)
                    for key in (
                        "episode_status",
                        "episode_failure_kind",
                        "episode_failure_reason",
                        "episode_failure_stage",
                        "episode_terminal",
                        "mask_sample",
                        "reward",
                    )
                }
            )
        if not self.config.inline_response:
            cell["artifact_path"] = str(artifact.absolute()) if evidence["artifact"] is not None else None
        elif isinstance(self.config, GymResourceColumnConfig) or self.config.response_fields is not None:
            cell["response_json"] = json.dumps(project_response(response, self.config.response_fields))
        if isinstance(self.config, GymHarnessColumnConfig):
            return {**data, self.config.name: answer, self.config.evidence_column: cell}
        return {**data, self.config.name: cell}

    async def _acquire(self) -> None:
        """Wait for a worker-local lifecycle slot with cancellable backoff."""
        delay = 0.01
        while not self._slots.acquire(blocking=False):
            await asyncio.sleep(delay)
            delay = min(delay * 2, 0.25)

    async def _execute(self, episode: GymEpisode, setup_requests, request, evidence) -> dict:
        """Initialize row-local services, then execute the main request once."""
        for step, body in setup_requests:
            evidence.update(failure_stage="initialize", failure_route=step.route)
            try:
                await episode.call(step, body)
            except GymCallError as exc:
                exc.response = None
                raise
        evidence.update(failure_stage="execute", failure_route=self.config.route)
        return await episode.call(self.config, request)


class GymResourceColumnGenerator(GymColumnGenerator, ColumnGeneratorCellByCell[GymResourceColumnConfig]):
    """Expose resource responses as structured DD evidence."""


class GymHarnessColumnGenerator(GymColumnGenerator, ColumnGeneratorCellByCell[GymHarnessColumnConfig]):
    """Expose final harness text and a declared evidence side-effect column."""
