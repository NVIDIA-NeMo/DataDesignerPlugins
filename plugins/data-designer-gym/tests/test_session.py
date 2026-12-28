# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from contextlib import nullcontext
from functools import partial
from unittest.mock import Mock

import httpx
import pytest

from data_designer_gym import GymCallError, GymEpisode, GymTaskSession, gym_task_session
from data_designer_gym.config import GymRequestConfig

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
    if route.endswith(RESPOND):
        turn = calls.count(route)
        assert request.extensions["timeout"]["read"] == (600 if turn == 1 else 75)
        assert body == {"input": f"text {turn}"}
        assert request.headers["x-ng-agent-activation"] == str(turn)
        if failure == "missing" and turn == 1:
            return httpx.Response(200, json={"metadata": {"activation_id": "1"}})
        return httpx.Response(
            200,
            json={
                "status": "incomplete" if failure == "interrupted" and turn == 1 else "completed",
                "metadata": {
                    "activation_id": "0" if failure == "activation" else str(turn),
                    "harness_session_id": "other" if failure in ("harness", "interrupted") and turn == 2 else "same",
                },
                "output": [
                    {"type": "function_call", "call_id": "test", "name": "bash", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "test", "output": "passed"},
                    {
                        "role": "assistant",
                        "type": "message",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "done"}],
                    },
                ],
            },
        )
    if route == CLOSE:
        if failure == "wrong_close":
            body["agent_session_id"] = "other"
        return httpx.Response(
            200,
            json={
                **body,
                "cleanup_confirmed": failure != "close",
                "trajectory": {"turns": [1, 2]},
                "agent_observations": {"records": []},
            },
        )
    if route == "/verify":
        assert request.extensions["timeout"]["read"] == 42
        assert calls[-2] == CLOSE
        assert body["name"] == "test" and body["response"]["metadata"]["activation_id"] == "2"
        assert body["response"]["output"][1]["output"] == "passed"
        if failure == "reward":
            return httpx.Response(200, json={"reward": True})
        return httpx.Response(200, json={"reward": 0, "mask_sample": failure == "verify"})
    assert route == "/close_session"
    return httpx.Response(200, json={} if failure == "task_close" else body)


def open_session(**kwargs):
    return gym_task_session(
        resources_endpoint="http://resources",
        agent_endpoint="http://agent",
        task_id={"taskset": "tests", "task_id": "one"},
        task_data=kwargs.pop("task_data", {"name": "test"}),
        **kwargs,
    )


async def capture_session(options):
    async with open_session(**options) as session:
        assert isinstance(session, GymTaskSession)
        assert session.agent_close_receipt is None
        await session.respond("text 1")
        reply = await session.respond("text 2", timeout=75)
        call, output, _ = reply["response"]["output"]
        assert call["name"] == "bash" and call["call_id"] == output["call_id"]
        assert output["output"] == "passed"
        output["output"] = "changed"
        await session.verify(timeout=42)
        assert session.agent_close_receipt["trajectory"]["turns"] == [1, 2]
        assert await session.close_agent() == session.agent_close_receipt
    assert session.agent_close_receipt["agent_observations"] == {"records": []}
    return session


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"rollout_id": "row-1"},
        {"use_rollout_prefix": True},
        {"use_rollout_prefix": True, "rollout_id": "row_2.3", "attempt": 2},
    ],
)
def test_capture_identity_and_evidence(monkeypatch, options):
    calls = []
    handler = Mock(side_effect=partial(handle, failure=None, calls=calls))
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(handler)))
    session = asyncio.run(capture_session(options))
    bodies = [json.loads(call.args[0].content) for call in handler.call_args_list]
    session_id = bodies[0]["resources_session_id"]
    assert bodies[1]["agent_session_id"] == session_id
    assert session.rollout_id == options.get("rollout_id", session_id)
    assert session.attempt == options.get("attempt", 0)
    assert session.capture_key == (
        f"{session.rollout_id}-a{session.attempt}" if session.attempt else session.rollout_id
    )
    route = f"/ng-rollout/{session.capture_key}{RESPOND}" if options.get("use_rollout_prefix") else RESPOND
    assert calls == ["/seed_session", "/v1/agent_sessions", route, route, CLOSE, "/verify", "/close_session"]
    for index in (0, 1, 4, 6):
        assert bodies[index]["episode_id"] == {"rollout_id": session.rollout_id, "attempt": session.attempt}


async def check_auto_close(failure):
    with pytest.raises(GymCallError, match="close was not confirmed") if failure else nullcontext():
        async with open_session() as session:
            await session.respond("text 1")
    if failure:
        assert session.agent_close_receipt is None
    else:
        assert session.agent_close_receipt["cleanup_confirmed"]


@pytest.mark.parametrize("failure", [None, "close", "wrong_close"])
def test_only_confirmed_receipt_after_context_exit(monkeypatch, failure):
    calls = []
    transport = httpx.MockTransport(partial(handle, failure=failure, calls=calls))
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    asyncio.run(check_auto_close(failure))
    assert calls[-2:] == [CLOSE, "/close_session"]


@pytest.mark.parametrize(
    "options",
    [
        {"rollout_id": ""},
        {"rollout_id": "../x"},
        {"rollout_id": "row-a1"},
        {"rollout_id": 7},
        {"rollout_id": "a" * 231, "use_rollout_prefix": True},
        {"attempt": -1},
        {"attempt": True},
        {"attempt": 1.5},
        {"use_rollout_prefix": "false"},
    ],
)
def test_invalid_identity_before_seed(monkeypatch, options):
    client = Mock()
    monkeypatch.setattr(httpx, "AsyncClient", client)
    with pytest.raises((TypeError, ValueError), match="rollout|attempt"):
        asyncio.run(capture_session(options))
    client.assert_not_called()


async def run_session(failure):
    async with open_session() as session:
        if failure == "cancel":
            raise asyncio.CancelledError
        if failure == "missing":
            with pytest.raises(GymCallError, match="Missing"):
                await session.respond("text 1")
        elif failure == "interrupted":
            with pytest.raises(GymCallError, match="not completed"):
                await session.respond("text 1")
        else:
            assert (await session.respond("text 1"))["content"] == "done"
        assert (await session.respond("text 2", timeout=75))["content"] == "done"
        assert (await session.verify(timeout=42))["reward"] == 0
        with pytest.raises(GymCallError, match="completed activation"):
            await session.verify()


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "seed",
        "agent",
        "activation",
        "harness",
        "interrupted",
        "missing",
        "close",
        "verify",
        "reward",
        "task_close",
        "cancel",
    ],
)
def test_borrowed_workspace_lifecycle(monkeypatch, failure):
    calls = []
    handler = partial(handle, failure=failure, calls=calls)
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(handler)))
    if failure:
        with pytest.raises(asyncio.CancelledError if failure == "cancel" else GymCallError) as exc:
            asyncio.run(run_session(failure))
        if failure in ("verify", "reward"):
            assert exc.value.kind == "verification"
            assert exc.value.response == (
                {"reward": 0, "mask_sample": True} if failure == "verify" else {"reward": True}
            )
        if failure == "interrupted":
            assert "changed harness" in str(exc.value)
        if failure == "missing":
            assert "Cannot resume" in str(exc.value) and calls.count(RESPOND) == 1
    else:
        asyncio.run(run_session(failure))
    assert calls[-1] == "/close_session" and calls.count("/close_session") == 1
    assert calls.count(CLOSE) == (0 if failure == "seed" else 1)
    assert calls.count("/verify") == int(failure in (None, "verify", "reward", "task_close"))


async def validate_before_sending(calls):
    with pytest.raises(TypeError, match="task_data"):
        async with open_session(task_data="invalid"):
            pytest.fail("invalid task was seeded")
    assert not calls
    async with open_session() as session:
        await session.respond("text 1")
        with pytest.raises(ValueError, match="positive and finite"):
            await session.respond("text 2", timeout=0)
        with pytest.raises(TypeError, match="strings"):
            await session.respond(None)
        await session.respond("text 2", timeout=75)
        with pytest.raises(ValueError, match="positive and finite"):
            await session.verify(timeout=float("nan"))
        assert CLOSE not in calls
        await session.close_agent()
        with pytest.raises(RuntimeError, match="closing"):
            await session.respond("too late")
        assert (await session.verify(timeout=42))["reward"] == 0


def test_invalid_calls_preserve_session(monkeypatch):
    calls = []
    transport = httpx.MockTransport(partial(handle, failure=None, calls=calls))
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    asyncio.run(validate_before_sending(calls))
    assert calls.count(RESPOND) == 2 and calls.count(CLOSE) == 1


async def delayed_response(request, *, calls):
    await asyncio.sleep(0)  # Let the overlapping call run before the HTTP response arrives.
    return handle(request, failure=None, calls=calls)


async def check_overlap():
    async with open_session() as session:
        await session.respond("text 1")
        reply, rejected = await asyncio.gather(
            session.respond("text 2", timeout=75), session.respond("overlap"), return_exceptions=True
        )
        assert isinstance(rejected, RuntimeError) and "in progress" in str(rejected)
        assert reply["content"] == "done"
        verdict, rejected = await asyncio.gather(
            session.verify(timeout=42), session.verify(timeout=42), return_exceptions=True
        )
        assert isinstance(rejected, GymCallError) and "completed activation" in str(rejected)
        assert verdict["reward"] == 0


def test_overlapping_calls_fail_before_sending(monkeypatch):
    calls = []
    transport = httpx.MockTransport(partial(delayed_response, calls=calls))
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    asyncio.run(check_overlap())
    assert calls.count(RESPOND) == 2
    assert calls[-3:] == [CLOSE, "/verify", "/close_session"]


async def stalled_agent(request, *, calls, started):
    if request.url.path == RESPOND:
        calls.append(RESPOND)
        started.set()
        await asyncio.Event().wait()
    if request.url.path == CLOSE:
        calls.append(CLOSE)
        assert request.extensions["timeout"]["read"] == 0.05
        await asyncio.Event().wait()
    return handle(request, failure=None, calls=calls)


async def send_turn():
    async with open_session(cleanup_timeout=0.05) as session:
        await session.respond("text 1")


async def cancel_turn(monkeypatch, calls):
    started = asyncio.Event()
    handler = partial(stalled_agent, calls=calls, started=started)
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(handler)))
    async with asyncio.timeout(2):
        task = asyncio.create_task(send_turn())
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def test_cancellation_bounds_agent_close_and_releases_task(monkeypatch):
    calls = []
    asyncio.run(cancel_turn(monkeypatch, calls))
    assert calls[-3:] == [RESPOND, CLOSE, "/close_session"]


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
