# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A reference runner for ``simulated-conversation``: an agent with tools and a
simulated user, until the user calls the end tool or a turn limit.

A pipeline with its own turn logic, stopping rules or reviews passes its own
runner; this one is the plain loop. ``params``:

- ``agent_prompt`` / ``user_prompt`` / ``opening``: row column names (the agent's and
  the user's system prompts, the user's first utterance);
- ``tools``: OpenAI tool schemas the agent may call; ``state`` (optional): a row
  column holding the initial tool state;
- ``tool_executor``: callable or import string ``fn(name, arguments, state) ->
  (result, state)``;
- ``max_turns`` (default 10), ``max_tool_calls_per_turn`` (default 8).

Returns ``{"messages", "ending", "final_state"}`` (``ending``: ``user_end`` or
``turn_limit``).
"""

from __future__ import annotations

import copy
import json

from data_designer_nemotron_voice_agent_sdg.callables import resolve_callable

END_TOOL = {
    "type": "function",
    "function": {
        "name": "end_conversation",
        "description": "End the conversation once your goal is resolved or cannot progress.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}


async def basic_conversation(row: dict, roles: dict, params: dict) -> dict:
    agent, user = roles["agent"], roles["user"]
    execute = resolve_callable(params["tool_executor"]) if params.get("tool_executor") else None
    tools = params.get("tools") or []
    state = copy.deepcopy(row.get(params["state"])) if params.get("state") else {}
    messages = [{"role": "system", "content": row[params["agent_prompt"]]}]
    user_view = [{"role": "system", "content": row[params["user_prompt"]]}]
    utterance = row[params["opening"]]
    for _ in range(int(params.get("max_turns", 10))):
        messages.append({"role": "user", "content": utterance})
        user_view.append({"role": "assistant", "content": utterance})
        spoken = []
        for _ in range(int(params.get("max_tool_calls_per_turn", 8))):
            reply = await agent.complete(messages, tools or None)
            messages.append({"role": "assistant", "content": reply.content, "tool_calls": reply.tool_calls or None})
            if reply.content:
                spoken.append(reply.content)
            if not reply.tool_calls:
                break
            for call in reply.tool_calls:
                try:
                    arguments = json.loads(call["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                if execute is None:
                    result = {"error": "no tool executor"}
                else:
                    result, state = execute(call["function"]["name"], arguments, state)
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
        user_view.append({"role": "user", "content": "\n".join(spoken)})
        answer = await user.complete(user_view, [END_TOOL])
        ended = any(call["function"]["name"] == END_TOOL["function"]["name"] for call in answer.tool_calls)
        if answer.content:
            utterance = answer.content
        if ended:
            if answer.content:
                messages.append({"role": "user", "content": answer.content})
            return {"messages": _clean(messages), "ending": "user_end", "final_state": state}
        if not answer.content:
            break
    return {"messages": _clean(messages), "ending": "turn_limit", "final_state": state}


def _clean(messages: list[dict]) -> list[dict]:
    return [{key: value for key, value in message.items() if value is not None} for message in messages]
