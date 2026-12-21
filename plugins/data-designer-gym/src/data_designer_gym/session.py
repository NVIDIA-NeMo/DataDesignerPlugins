# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A resumable agent borrowing a workspace from a Gym Resources Server."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import uuid4

from data_designer_gym.columns import final_assistant_answer
from data_designer_gym.config import GymRequestConfig
from data_designer_gym.episode import GymCallError, GymEpisode


class GymTaskSession:
    """Use gym_task_session to open one session per task."""

    def __init__(
        self, resources: GymEpisode, agent: GymEpisode, session_id: str, task_data: dict, activation_timeout: float
    ):
        self.resources = resources
        self._agent = agent
        self._session_id = session_id
        self._task_data = task_data
        self._timeout = activation_timeout
        self._activation = 0
        self._harness_id = None
        self._submission = None

    async def respond(self, message: str, *, timeout: float | None = None) -> dict:
        """Send only the new user text. A failed activation invalidates the previous submission."""
        self._submission = None
        self._activation += 1
        body = {"input": message}
        response = await self._agent.call(
            "/v1/responses",
            body,
            headers={"X-Ng-Agent-Activation": str(self._activation)},
            timeout=self._timeout if timeout is None else timeout,
        )
        answer = final_assistant_answer(response)
        metadata = response.get("metadata")
        usage = response.get("usage")
        if not isinstance(metadata, dict) or (usage is not None and not isinstance(usage, dict)):
            raise GymCallError("response", "Malformed agent response metadata or usage")
        harness_id = metadata.get("harness_session_id")
        if not isinstance(harness_id, str) or not harness_id or self._harness_id not in (None, harness_id):
            raise GymCallError("response", "Missing or changed harness session")
        if metadata.get("activation_id") != str(self._activation):
            raise GymCallError("response", "Unexpected activation ID")
        self._harness_id = harness_id
        self._submission = {**self._task_data, "responses_create_params": body, "response": response}
        return {"content": answer, "usage": usage or {}}

    async def close_agent(self) -> None:
        """Require a positive close receipt before a verifier can consume the workspace."""
        if await self._agent.close():
            raise GymCallError("cleanup", "Gym agent cleanup failed")
        (receipt,) = self._agent.cleanup_responses
        if receipt.get("cleanup_confirmed") is not True or receipt.get("agent_session_id") != self._session_id:
            raise GymCallError("cleanup", "Gym agent close was not confirmed")

    async def verify(self, *, timeout: float | None = None) -> dict:
        """Close the agent and grade the last completed turn once."""
        if self._submission is None:
            raise GymCallError("request", "Verification requires a completed activation")
        await self.close_agent()
        submission, self._submission = self._submission, None
        verdict = await self.resources.call("/verify", submission, timeout=timeout)
        if verdict.get("mask_sample") or type(verdict.get("reward")) not in (int, float):
            raise GymCallError("verification", "Gym did not return a usable verdict")
        return verdict


@asynccontextmanager
async def gym_task_session(
    *,
    resources_endpoint: str,
    agent_endpoint: str,
    task_id: dict,
    task_data: dict,
    activation_timeout: float = 600,
    timeout: float = 900,
) -> AsyncIterator[GymTaskSession]:
    """Seed the task, lend its sandbox to the agent, and always release both in reverse order."""
    if not 0 < activation_timeout < float("inf"):
        raise ValueError("activation_timeout must be positive and finite")
    session_id = uuid4().hex
    episode = {"episode_id": {"rollout_id": session_id, "attempt": 0}}
    task = {**episode, "resources_session_id": session_id}
    agent = {**episode, "agent_session_id": session_id}
    resources = GymEpisode(
        resources_endpoint,
        timeout=timeout,
        cleanup_timeout=timeout,
        cleanup=[(GymRequestConfig(route="/close_session"), task)],
    )
    client = GymEpisode(
        agent_endpoint,
        timeout=timeout,
        cleanup_timeout=timeout,
        cleanup=[(GymRequestConfig(route="/v1/agent_sessions/close"), agent)],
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
            session = GymTaskSession(resources, client, session_id, task_data, activation_timeout)
            yield session
            await session.close_agent()
    (receipt,) = resources.cleanup_responses
    if receipt.get("resources_session_id") != session_id:
        raise GymCallError("cleanup", "Gym task close was not confirmed")
