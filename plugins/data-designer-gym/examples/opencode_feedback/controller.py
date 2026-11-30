# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import sys
from pathlib import Path

from scripted_model import FEEDBACK, REQUEST_LOG, TOOL_MARKER

from data_designer_gym import GymCallError, GymEpisode
from data_designer_gym.config import GymRequestConfig


async def run(settings: dict) -> dict:
    seed = settings["seed"]
    close = {key: seed[key] for key in ("agent_session_id", "episode_id")}
    report: dict = {"checkpoints": []}

    async def decide(checkpoint: dict) -> str | None:
        assert checkpoint["tool"] == "read" and checkpoint["status"] == "completed", checkpoint
        assert TOOL_MARKER in checkpoint["result"], checkpoint
        report["checkpoints"].append(checkpoint)
        await asyncio.sleep(0.35)
        log = await asyncio.create_subprocess_exec(
            "docker",
            "exec",
            settings["sandbox_id"],
            "cat",
            str(REQUEST_LOG),
            stdout=asyncio.subprocess.PIPE,
        )
        stdout, _ = await asyncio.wait_for(log.communicate(), timeout=10)
        assert log.returncode == 0, log.returncode
        requests = [json.loads(line) for line in stdout.splitlines()]
        matching = [item for item in requests if item["session"].endswith(":" + checkpoint["session_id"])]
        assert len(matching) == 1, matching
        report["requests_before_reply"] = len(matching)
        return FEEDBACK if settings["case"] == "feedback" else None

    async with GymEpisode(
        settings["endpoint"],
        timeout=120,
        cleanup=[(GymRequestConfig(route="/v1/agent_sessions/close"), close)],
        cleanup_timeout=25,
    ) as episode:
        await episode.call("/v1/agent_sessions", seed)
        report["response"] = await episode.run_with_feedback(
            {"input": "Read the fixture file once, then finish."}, activation_id=1, on_checkpoint=decide
        )
    (report["close"],) = episode.cleanup_responses
    return report


if __name__ == "__main__":
    try:
        result = asyncio.run(run(json.loads(Path(sys.argv[1]).read_text())))
    except GymCallError as error:
        print(f"Gym {error.kind}: {error.response}", file=sys.stderr)
        raise
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n")
