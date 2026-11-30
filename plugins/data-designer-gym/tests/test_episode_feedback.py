# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from dataclasses import dataclass, field
from functools import partial

import httpx
import pytest

from data_designer_gym import GymEpisode
from data_designer_gym.config import GymRequestConfig

CONTROL = "/v1/agent_sessions/tool_feedback"
INPUT = {"input": "Read the fixture"}
CLOSE = GymRequestConfig(route="/close")
pytestmark = pytest.mark.anyio


@dataclass
class FeedbackService:
    received_reply: asyncio.Event = field(default_factory=asyncio.Event)
    receipt: asyncio.Event = field(default_factory=asyncio.Event)
    completed: asyncio.Event = field(default_factory=asyncio.Event)
    routes: list[str] = field(default_factory=list)

    async def __call__(self, request):
        route = request.url.path
        self.routes.append(route)
        if route == "/v1/responses":
            await self.received_reply.wait()
            self.completed.set()
            return httpx.Response(200, json={"status": "completed"})
        if route == CONTROL:
            if "text" in json.loads(request.content):
                self.received_reply.set()
                await self.receipt.wait()
                return httpx.Response(200, json={"accepted": True})
            return httpx.Response(200, json={"checkpoint": {"id": "first-tool"}})
        assert route in ("/probe", "/close")
        return httpx.Response(200, json={"ok": True})


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def service(monkeypatch):
    service = FeedbackService()
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(service)))
    return service


@pytest.fixture
def episode():
    return GymEpisode("http://gym", timeout=5, cleanup=[(CLOSE, {})])


async def no_op(checkpoint):
    return None


async def use_episode(episode, method, checkpoint):
    if method == "call":
        operation = episode.call("/probe", {})
    elif method == "close":
        operation = episode.close()
    else:
        operation = episode.run_with_feedback(INPUT, activation_id=2, on_checkpoint=no_op)
    return await asyncio.create_task(operation)


async def fail_callback(error, checkpoint):
    raise error


@pytest.mark.parametrize("method", ["call", "close", "run_with_feedback"])
async def test_feedback_callback_rejects_same_episode_calls(episode, service, method):
    async with episode:
        with pytest.raises(RuntimeError, match="feedback callback cannot call back into the same GymEpisode"):
            await asyncio.wait_for(
                episode.run_with_feedback(INPUT, activation_id=1, on_checkpoint=partial(use_episode, episode, method)),
                timeout=1,
            )
    assert not service.received_reply.is_set()
    assert service.routes.count("/close") == 1
    assert "/probe" not in service.routes


async def test_feedback_callback_allows_a_different_episode(episode, service):
    service.receipt.set()
    async with episode, GymEpisode("http://gym") as other:
        result = await episode.run_with_feedback(INPUT, activation_id=1, on_checkpoint=partial(call_other, other))
    assert result["status"] == "completed"
    assert "/probe" in service.routes


async def call_other(other, checkpoint):
    assert (await other.call("/probe", {}))["ok"]
    return None


@pytest.mark.parametrize("error_type", [asyncio.TimeoutError, httpx.ReadTimeout, httpx.ConnectError, ValueError])
async def test_feedback_callback_preserves_its_error(episode, service, error_type):
    error = error_type("callback failed")
    async with episode:
        with pytest.raises(error_type) as caught:
            await episode.run_with_feedback(INPUT, activation_id=1, on_checkpoint=partial(fail_callback, error))
    assert caught.value is error
    assert not service.received_reply.is_set()
    assert episode.cleanup_responses == [{"ok": True}]


async def test_feedback_waits_for_acknowledgment_after_activation_completes(episode, service):
    async with episode:
        task = asyncio.create_task(episode.run_with_feedback(INPUT, activation_id=1, on_checkpoint=no_op))
        try:
            await asyncio.wait_for(service.completed.wait(), timeout=1)
            done, _ = await asyncio.wait((task,), timeout=0.05)
            assert not done
        finally:
            service.receipt.set()
            assert (await asyncio.wait_for(task, timeout=1))["status"] == "completed"
