# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from functools import partial

import httpx
import pytest

from data_designer_gym import GymCallError, GymEpisode
from data_designer_gym.config import GymRequestConfig
from data_designer_gym.session import gym_task_session

CLOSE = "/v1/agent_sessions/close"
RESPOND = "/v1/responses"


def handle(request, *, failure, calls):
    sandbox = {"workdir": "/work"}
    route = request.url.path
    calls.append(route)
    body = json.loads(request.content)
    host = request.url.host
    if route in ("/seed_session", "/v1/agent_sessions"):
        assert "cookie" not in request.headers
        headers = {"set-cookie": f"session={host}; Path=/"}
        if route == "/seed_session":
            assert body["task_data"] == {"name": "test"}
            return httpx.Response(
                200,
                headers=headers,
                json={
                    "resources_session_id": body["resources_session_id"],
                    "sandbox_access": None if failure == "seed" else sandbox,
                },
            )
        assert body["sandbox_access"] == sandbox
        assert body["continuation"]["mode"] == "resume_harness_session"
        return httpx.Response(
            200,
            headers=headers,
            json={"agent_session_id": "wrong" if failure == "agent" else body["agent_session_id"]},
        )
    assert request.headers["cookie"] == f"session={host}"
    if route == RESPOND:
        turn = calls.count(RESPOND)
        assert request.extensions["timeout"]["read"] == (600 if turn == 1 else 75)
        assert body == {"input": f"text {turn}"}
        assert request.headers["x-ng-agent-activation"] == str(turn)
        return httpx.Response(
            200,
            json={
                "metadata": {
                    "activation_id": "0" if failure == "activation" else str(turn),
                    "harness_session_id": "other" if failure == "harness" and turn == 2 else "same",
                },
                "output": [
                    {
                        "role": "assistant",
                        "type": "message",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "done"}],
                    }
                ],
            },
        )
    if route == CLOSE:
        return httpx.Response(200, json={**body, "cleanup_confirmed": failure != "close"})
    if route == "/verify":
        assert request.extensions["timeout"]["read"] == 42
        assert calls[-2] == CLOSE
        assert body["name"] == "test" and body["response"]["metadata"]["activation_id"] == "2"
        return httpx.Response(200, json={"reward": 0, "mask_sample": failure == "verify"})
    assert route == "/close_session"
    return httpx.Response(200, json={} if failure == "task_close" else body)


async def run_session(failure):
    async with gym_task_session(
        resources_endpoint="http://resources",
        agent_endpoint="http://agent",
        task_id={"taskset": "tests", "task_id": "one"},
        task_data={"name": "test"},
    ) as session:
        if failure == "cancel":
            raise asyncio.CancelledError
        for i in (1, 2):
            assert (await session.respond(f"text {i}", timeout=None if i == 1 else 75))["content"] == "done"
        assert (await session.verify(timeout=42))["reward"] == 0
        with pytest.raises(GymCallError, match="completed activation"):
            await session.verify()


@pytest.mark.parametrize(
    "failure", [None, "seed", "agent", "activation", "harness", "close", "verify", "task_close", "cancel"]
)
def test_borrowed_workspace_lifecycle(monkeypatch, failure):
    calls = []
    handler = partial(handle, failure=failure, calls=calls)
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(handler)))
    if failure:
        with pytest.raises(asyncio.CancelledError if failure == "cancel" else GymCallError):
            asyncio.run(run_session(failure))
    else:
        asyncio.run(run_session(failure))
    assert calls[-1] == "/close_session" and calls.count("/close_session") == 1
    assert calls.count(CLOSE) == (0 if failure == "seed" else 1)
    assert calls.count("/verify") == int(failure in (None, "verify", "task_close"))


async def check_deadline(request, *, deadlines):
    deadlines.append((request.url.path, request.extensions["timeout"]["read"]))
    if request.url.path == "/slow":
        await asyncio.Event().wait()
    return httpx.Response(200, json={})


async def run_deadlines():
    cleanup = [(GymRequestConfig(route="/close"), {})]
    async with GymEpisode("http://service", timeout=10, cleanup_timeout=3, cleanup=cleanup) as episode:
        for timeout in (0, -1, float("inf"), float("nan")):
            with pytest.raises(ValueError, match="positive and finite"):
                await episode.call("/invalid", {}, timeout=timeout)
        await episode.call("/long", {}, timeout=120)
        with pytest.raises(GymCallError) as exc:
            await episode.call("/slow", {}, timeout=0.05)
        assert exc.value.kind == "timeout"
        await episode.call("/default", {})


def test_call_deadlines(monkeypatch):
    deadlines = []
    transport = httpx.MockTransport(partial(check_deadline, deadlines=deadlines))
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    asyncio.run(run_deadlines())
    assert deadlines == [("/long", 120), ("/slow", 0.05), ("/default", 10), ("/close", 3)]
