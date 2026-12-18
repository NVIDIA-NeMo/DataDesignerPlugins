# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""simulated-conversation through Data Designer with the reference runner (offline stub)."""

import json
import unittest

from support import run

from data_designer_nemotron_voice_agent_sdg.config import SimulatedConversationColumnConfig

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add_item",
            "description": "Add an item to the basket.",
            "parameters": {"type": "object", "properties": {"item": {"type": "string"}}, "required": ["item"]},
        },
    }
]


def add_item(name, arguments, state):
    state = {**state, "basket": [*state.get("basket", []), arguments["item"]]}
    return {"ok": True, "basket": state["basket"]}, state


def column(**changes):
    return SimulatedConversationColumnConfig(
        **{
            "name": "dialogue",
            "roles": {"agent": "generator", "user": "judge"},
            "runner": "data_designer_nemotron_voice_agent_sdg.conversation:basic_conversation",
            "params": {
                "agent_prompt": "agent_prompt",
                "user_prompt": "user_prompt",
                "opening": "opening",
                "tools": TOOLS,
                "tool_executor": "test_simulated_conversation:add_item",
                "max_turns": 3,
            },
            "depends_on": ["agent_prompt", "user_prompt", "opening"],
            **changes,
        }
    )


SEED = {
    "agent_prompt": ["AGENT: you run a shop"],
    "user_prompt": ["USER: you want a pear"],
    "opening": ["Hi, I want a pear."],
}


class SimulatedConversationTests(unittest.TestCase):
    def test_the_reference_runner_drives_agent_tools_and_user(self):
        def tool_reply(messages):
            """The agent adds the item, then confirms; the user thanks and ends."""
            system = messages[0]["content"]
            if system.startswith("AGENT") and messages[-1]["role"] == "user":
                return {
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "add_item", "arguments": json.dumps({"item": "pear"})},
                        }
                    ]
                }
            if system.startswith("AGENT"):
                return "Added a pear to your basket."
            if "Added" in messages[-1]["content"]:
                return {
                    "content": "Thanks, bye.",
                    "tool_calls": [
                        {"id": "e1", "type": "function", "function": {"name": "end_conversation", "arguments": "{}"}}
                    ],
                }
            return "Please add a pear."

        (row,), stub = run([column()], tool_reply, seed=SEED)
        dialogue = row["dialogue"]
        self.assertEqual(dialogue["ending"], "user_end")
        self.assertEqual(dialogue["final_state"], {"basket": ["pear"]})
        roles = [m["role"] for m in dialogue["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant", "user"])
        self.assertEqual(stub.requests[0]["tools"][0]["function"]["name"], "add_item")

    def test_callables_in_params_serialize_by_name(self):
        config = column(params={"tool_executor": add_item, "nested": {"fns": [add_item]}, "max_turns": 3})
        dumped = config.model_dump(mode="json")["params"]
        self.assertEqual(dumped, {"tool_executor": "add_item", "nested": {"fns": ["add_item"]}, "max_turns": 3})
        self.assertIs(config.params["tool_executor"], add_item)  # the runner still gets the callable


if __name__ == "__main__":
    unittest.main()
