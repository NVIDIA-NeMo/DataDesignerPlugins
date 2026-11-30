# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import asyncio
import json
import socket
import tempfile
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from uuid import uuid4

import uvicorn
from nemo_gym.agents import AgentSeedSessionRequest
from nemo_gym.client.server_client import ServerClient
from nemo_gym.config import BaseServerConfig
from nemo_gym.config.global_config import scoped_global_config_dict
from nemo_gym.sandbox import AsyncSandbox, SandboxSpec, read_text, resolve_provider_config
from omegaconf import OmegaConf
from responses_api_agents.opencode_agent.app import OpenCodeAgent, OpenCodeAgentConfig
from scripted_model import FEEDBACK, FINAL, FIXTURE, REQUEST_LOG, TOOL_MARKER, WORKSPACE

HERE = Path(__file__).resolve().parent
LOOPBACK = "127.0.0.1"
MODEL_SCRIPT = "/tmp/gym-feedback-model.py"


class LoopbackServer(uvicorn.Server):
    def capture_signals(self):
        return nullcontext()


class ScriptedOpenCode(OpenCodeAgent):
    def resolve_model_base_url(self, model_server_name, rollout_id=None, **kwargs):
        return "http://127.0.0.1:8787/v1"


@asynccontextmanager
async def serve(app):
    with socket.socket() as listener:
        listener.bind((LOOPBACK, 0))
        port = listener.getsockname()[1]
        server = LoopbackServer(uvicorn.Config(app, host=LOOPBACK, port=port, access_log=False))
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            for _ in range(100):
                if task.done():
                    await task
                    raise RuntimeError("Gym exited during startup")
                if server.started:
                    break
                await asyncio.sleep(0.05)
            else:
                raise RuntimeError("Gym startup timed out")
            yield f"http://{LOOPBACK}:{port}"
        finally:
            server.should_exit = True
            await task


async def execute(sandbox: AsyncSandbox, command: str, **kwargs) -> str:
    result = await sandbox.exec(command, cwd="/tmp", timeout_s=25, **kwargs)
    if result.return_code != 0 or result.error_type:
        raise RuntimeError(f"Sandbox command failed: {result.stderr}")
    return result.stdout


def write_json(path: Path, value: dict | list) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def verify(case: str, report: dict, requests: list[dict]) -> None:
    response = report["response"]
    assert response["status"] == "completed" and FINAL in json.dumps(response["output"]), response
    metadata = response["metadata"]
    assert metadata["activation_id"] == "1" and metadata["opencode_version"] == "2.3.2", metadata
    session_id = metadata["harness_session_id"]
    (checkpoint,) = report["checkpoints"]
    assert checkpoint["session_id"] == session_id and report["requests_before_reply"] == 1, report
    assert report["close"]["cleanup_confirmed"], report["close"]
    first, second = requests
    assert first["session"] == second["session"], requests
    assert second["session"].endswith(f":activation-1:{session_id}"), second
    assert any(message["role"] == "tool" and TOOL_MARKER in json.dumps(message) for message in second["messages"])
    initial_user_messages = [message["content"] for message in first["messages"] if message["role"] == "user"]
    assert len(initial_user_messages) == 1
    expected_user_messages = initial_user_messages + ([FEEDBACK] if case == "feedback" else [])
    assert [message["content"] for message in second["messages"] if message["role"] == "user"] == expected_user_messages
    print(f"{case}: two model requests, one activation, agent cleanup confirmed", flush=True)


async def run_case(sandbox: AsyncSandbox, endpoint: str, args: argparse.Namespace, output: Path, case: str) -> None:
    run_id = f"feedback-{case}-{uuid4().hex[:8]}"
    seed = AgentSeedSessionRequest(
        agent_session_id=run_id,
        episode_id={"rollout_id": run_id, "attempt": 0},
        task_id={"taskset": "opencode_feedback", "task_id": "read"},
        sandbox_access={
            "connection": {
                "kind": "direct",
                "provider_config_ref": "sandbox",
                "descriptor": await sandbox.serialize(),
            },
            "workdir": WORKSPACE,
        },
        continuation={"mode": "resume_harness_session"},
    )
    settings_path = output / f"{case}-settings.json"
    report_path = output / f"{case}-report.json"
    write_json(
        settings_path,
        {
            "endpoint": endpoint,
            "seed": seed.model_dump(mode="json"),
            "sandbox_id": sandbox.sandbox_id,
            "case": case,
        },
    )
    controller = await asyncio.create_subprocess_exec(
        str(args.plugin_python.absolute()), str(HERE / "controller.py"), str(settings_path), str(report_path)
    )
    if await controller.wait():
        raise RuntimeError(f"{case} controller failed")
    report = json.loads(report_path.read_text())
    session_id = report["response"]["metadata"]["harness_session_id"]
    log = (await read_text(sandbox, path=str(REQUEST_LOG))).splitlines()
    requests = [record for line in log if (record := json.loads(line))["session"].endswith(":" + session_id)]
    write_json(output / f"{case}-model-requests.json", requests)
    verify(case, report, requests)


async def run(args: argparse.Namespace) -> None:
    output = Path(tempfile.mkdtemp(prefix="gym-opencode-feedback-"))
    print(f"Evidence directory {output}", flush=True)
    config = OmegaConf.load(args.gym_root / "nemo_gym/sandbox/providers/docker/configs/docker.yaml")
    config.sandbox.docker.create.network = "none"
    sandbox = AsyncSandbox(
        resolve_provider_config("sandbox", config),
        SandboxSpec(
            image=args.image,
            workdir="/tmp",
            ttl_s=300,
            ready_timeout_s=30,
            files={FIXTURE: TOOL_MARKER + "\n", MODEL_SCRIPT: (HERE / "scripted_model.py").read_text()},
        ),
    )
    try:
        with scoped_global_config_dict(config):
            await sandbox.start()
            await execute(
                sandbox,
                f"python -u {MODEL_SCRIPT} </dev/null >/tmp/gym-feedback-model.log 2>&1 &",
                preserve_background_services=True,
            )
            await execute(sandbox, f"curl -fsS --retry 5 --retry-connrefused http://{LOOPBACK}:8787/health")
            digest = (await execute(sandbox, "cat /usr/local/share/opencode.sha256")).strip()
            server_client = ServerClient(
                head_server_config=BaseServerConfig(host=LOOPBACK, port=0), global_config_dict=config
            )
            agent = ScriptedOpenCode(
                config=OpenCodeAgentConfig(
                    name="opencode_agent",
                    host=LOOPBACK,
                    port=0,
                    entrypoint="app.py",
                    model="scripted",
                    model_server={"type": "responses_api_models", "name": "scripted"},
                    opencode_version="2.3.2",
                    timeout=65,
                    thinking=False,
                    context_window=32000,
                    max_output_tokens=1024,
                    sandbox_executable_path="/usr/local/bin/opencode",
                    sandbox_executable_sha256=digest,
                    opencode_config={"permission": {"*": "deny", "read": "allow"}},
                    workspace_root=str(output / "gym"),
                ),
                server_client=server_client,
            )
            async with serve(agent.setup_webserver()) as endpoint:
                for case in ("feedback", "noop"):
                    await run_case(sandbox, endpoint, args, output, case)
    finally:
        await sandbox.stop()
        write_json(output / "sandbox-cleanup.json", {"confirmed": sandbox.teardown_confirmed})
    assert sandbox.teardown_confirmed
    print("Docker sandbox cleanup confirmed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the synthetic OpenCode feedback smoke test.")
    parser.add_argument("--gym-root", required=True, type=Path)
    parser.add_argument("--plugin-python", required=True, type=Path)
    parser.add_argument("--image", required=True)
    asyncio.run(run(parser.parse_args()))
