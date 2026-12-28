# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A resumable agent borrowing a workspace from a Gym Resources Server."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from copy import deepcopy
from uuid import uuid4

from data_designer_gym.config import GymRequestConfig
from data_designer_gym.episode import GymCallError, GymEpisode, _validate_call_timeout, final_assistant_answer

# Match Gym's capture filename limit, reserving room for retries.
_MAX_CAPTURE_KEY_LENGTH = 255 - len(".capture.incomplete")


class GymTaskSession:
    """Use gym_task_session to open one session per task."""

    def __init__(
        self,
        resources: GymEpisode,
        agent: GymEpisode,
        session_id: str,
        task_data: dict,
        activation_timeout: float,
        *,
        rollout_id: str | None = None,
        attempt: int = 0,
        use_rollout_prefix: bool = False,
    ):
        rollout_id = session_id if rollout_id is None else rollout_id
        if not isinstance(rollout_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", rollout_id):
            raise ValueError("Invalid Gym rollout_id")
        if re.search(r"-a[1-9][0-9]*$", rollout_id):
            raise ValueError("Gym reserves the rollout_id suffix -a<N> for attempts")
        if type(attempt) is not int or attempt < 0:
            raise ValueError("Gym attempt must be a nonnegative integer")
        if not isinstance(use_rollout_prefix, bool):
            raise TypeError("use_rollout_prefix must be a boolean")
        self.rollout_id = rollout_id
        self.attempt = attempt
        self.capture_key = f"{rollout_id}-a{attempt}" if attempt else rollout_id
        if use_rollout_prefix and (
            len(rollout_id) > _MAX_CAPTURE_KEY_LENGTH - len("-a9999") or len(self.capture_key) > _MAX_CAPTURE_KEY_LENGTH
        ):
            raise ValueError("Gym rollout_id or attempt too long for capture")
        self._responses_route = (
            f"/ng-rollout/{self.capture_key}/v1/responses" if use_rollout_prefix else "/v1/responses"
        )
        self.resources = resources
        self._agent = agent
        self._agent_closed = False
        self._session_id = session_id
        self._task_data = task_data
        self._timeout = activation_timeout
        self._activation = 0
        self._responding = False
        self._harness_id = None
        self._submission = None

    async def respond(self, message: str, *, timeout: float | None = None) -> dict:
        """Send only the new user text. A failed activation invalidates the previous submission."""
        if self._agent_closed:
            raise RuntimeError("Cannot respond after closing the agent")
        if self._responding:
            raise RuntimeError("A Gym task response is already in progress")
        if not isinstance(message, str):
            raise TypeError("Gym messages must be strings")
        _validate_call_timeout(timeout)
        if self._activation and self._harness_id is None:
            raise GymCallError("response", "Cannot resume without a confirmed harness session")
        self._submission = None
        self._activation += 1
        body = {"input": message}
        self._responding = True
        try:
            response = await self._agent.call(
                self._responses_route,
                body,
                headers={"X-Ng-Agent-Activation": str(self._activation)},
                timeout=self._timeout if timeout is None else timeout,
            )
        finally:
            self._responding = False
        metadata = response.get("metadata")
        if not isinstance(metadata, dict):
            raise GymCallError("response", "Malformed agent response metadata")
        harness_id = metadata.get("harness_session_id")
        if not isinstance(harness_id, str) or not harness_id or self._harness_id not in (None, harness_id):
            raise GymCallError("response", "Missing or changed harness session")
        if metadata.get("activation_id") != str(self._activation):
            raise GymCallError("response", "Unexpected activation ID")
        # Even an incomplete activation establishes which harness owns the conversation.
        self._harness_id = harness_id
        answer = final_assistant_answer(response)
        usage = response.get("usage")
        if usage is not None and not isinstance(usage, dict):
            raise GymCallError("response", "Malformed agent response usage")
        self._submission = {**self._task_data, "responses_create_params": body, "response": deepcopy(response)}
        return {"content": answer, "usage": usage or {}, "response": response}

    @property
    def agent_close_receipt(self) -> dict | None:
        """Return the confirmed agent receipt, including any trajectory and observations."""
        if not self._agent.cleanup_responses:
            return None
        (receipt,) = self._agent.cleanup_responses
        if receipt.get("cleanup_confirmed") is True and receipt.get("agent_session_id") == self._session_id:
            return receipt
        return None

    async def close_agent(self) -> dict:
        """Require a positive close receipt before a verifier can consume the workspace."""
        self._agent_closed = True
        if await self._agent.close():
            raise GymCallError("cleanup", "Gym agent cleanup failed")
        receipt = self.agent_close_receipt
        if receipt is None:
            raise GymCallError("cleanup", "Gym agent close was not confirmed")
        return receipt

    async def verify(self, *, timeout: float | None = None) -> dict:
        """Close the agent and grade the last completed turn once."""
        _validate_call_timeout(timeout)
        if self._submission is None:
            raise GymCallError("request", "Verification requires a completed activation")
        submission, self._submission = self._submission, None
        await self.close_agent()
        verdict = await self.resources.call("/verify", submission, timeout=timeout)
        if verdict.get("mask_sample"):
            raise GymCallError("verification", "Gym masked the sample", response=verdict)
        if type(verdict.get("reward")) not in (int, float):
            raise GymCallError("verification", "Gym returned an invalid reward", response=verdict)
        return verdict


@asynccontextmanager
async def gym_task_session(
    *,
    resources_endpoint: str,
    agent_endpoint: str,
    task_id: dict,
    task_data: dict,
    rollout_id: str | None = None,
    attempt: int = 0,
    use_rollout_prefix: bool = False,
    activation_timeout: float = 600,
    timeout: float = 900,
    cleanup_timeout: float = 10,
) -> AsyncIterator[GymTaskSession]:
    """Seed the task, lend its sandbox to the agent, and always release both in reverse order."""
    if not isinstance(task_data, dict) or not isinstance(task_id, dict):
        raise TypeError("Gym task_id and task_data must be dictionaries")
    if not 0 < activation_timeout < float("inf"):
        raise ValueError("activation_timeout must be positive and finite")
    session_id = uuid4().hex
    rollout_id = session_id if rollout_id is None else rollout_id
    episode = {"episode_id": {"rollout_id": rollout_id, "attempt": attempt}}
    task = {**episode, "resources_session_id": session_id}
    agent = {**episode, "agent_session_id": session_id}
    resources = GymEpisode(
        resources_endpoint,
        timeout=timeout,
        cleanup_timeout=cleanup_timeout,
        cleanup=[(GymRequestConfig(route="/close_session"), task)],
    )
    client = GymEpisode(
        agent_endpoint,
        timeout=timeout,
        cleanup_timeout=cleanup_timeout,
        cleanup=[(GymRequestConfig(route="/v1/agent_sessions/close"), agent)],
    )
    session = GymTaskSession(
        resources,
        client,
        session_id,
        task_data,
        activation_timeout,
        rollout_id=rollout_id,
        attempt=attempt,
        use_rollout_prefix=use_rollout_prefix,
    )
    async with resources:
        seed = await resources.call("/seed_session", {**task, "task_id": task_id, "task_data": task_data})
        if seed.get("resources_session_id") != session_id or not seed.get("sandbox_access"):
            raise GymCallError("response", "Invalid task session or missing sandbox access")
        async with client:
            seeded = await client.call(
                "/v1/agent_sessions",
                {
                    **agent,
                    "task_id": task_id,
                    "sandbox_access": seed["sandbox_access"],
                    "continuation": {"mode": "resume_harness_session"},
                },
            )
            if seeded.get("agent_session_id") != session_id:
                raise GymCallError("response", "Unexpected agent session")
            yield session
            await session.close_agent()
    (receipt,) = resources.cleanup_responses
    if receipt.get("resources_session_id") != session_id:
        raise GymCallError("cleanup", "Gym task close was not confirmed")
