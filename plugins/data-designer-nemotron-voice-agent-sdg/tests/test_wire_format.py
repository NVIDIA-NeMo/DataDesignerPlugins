# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every column sends text message content as a plain string on the wire.

Data Designer's ``ChatMessage`` sends content as a list of text parts; an
OpenAI-compatible client sends a string, and some servers render the two
differently. The stub records each request as sent (``raw_requests``).
"""

import json
import unittest

import test_critique_and_rewrite as critique
import test_repair_until_valid as repair
import test_simulated_conversation as conversation
import test_staged_repair as staged
from data_designer.engine.models.utils import ChatMessage
from support import run

from data_designer_nemotron_voice_agent_sdg.chat import PlainTextMessage, plain_text, to_chat_message


def contents(stub) -> list:
    return [message.get("content") for request in stub.raw_requests for message in request["messages"]]


def conversation_reply(messages):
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
    return {
        "content": "Thanks, bye.",
        "tool_calls": [{"id": "e1", "type": "function", "function": {"name": "end_conversation", "arguments": "{}"}}],
    }


class WireFormatTests(unittest.TestCase):
    def test_every_column_sends_plain_string_content(self):
        judge = lambda t: json.dumps({"ok": '"n": 3' in t, "issues": ["n must be 3"]})  # noqa: E731
        cases = {
            "repair-until-valid": ([repair.column(system_prompt="Answer in JSON.")], repair.odd_then_even, {}, 2),
            "repair model": ([repair.column(repair_model_alias="judge")], repair.odd_then_even, {}, 2),
            "dd_correction": ([repair.column(feedback="dd_correction")], repair.odd_then_even, {}, 2),
            "staged-repair": (
                [staged.column()],
                staged.script([{"n": 3}, {"n": 4}], [{"text": "n is 3"}, {"text": "n is 4"}]),
                {},
                4,
            ),
            "critique-and-rewrite": (
                [critique.draft(), critique.critic()],
                critique.script(judge, lambda t: json.dumps({"n": 3})),
                {},
                4,
            ),
            "simulated-conversation": ([conversation.column()], conversation_reply, {"seed": conversation.SEED}, 3),
        }
        for name, (columns, reply, kwargs, requests) in cases.items():
            with self.subTest(column=name):
                _, stub = run(columns, reply, **kwargs)
                self.assertEqual(len(stub.raw_requests), requests)
                sent = contents(stub)
                self.assertTrue(sent)
                self.assertTrue(all(isinstance(content, str) for content in sent), sent)
                if name == "repair-until-valid":
                    self.assertEqual(
                        stub.raw_requests[0]["messages"][0], {"role": "system", "content": "Answer in JSON."}
                    )
                if name == "dd_correction":
                    self.assertEqual(stub.raw_requests[1]["messages"][1], {"role": "assistant", "content": '{"n": 3}'})
                if name == "simulated-conversation":
                    roles = [m["role"] for m in stub.raw_requests[1]["messages"]]
                    self.assertEqual(roles, ["system", "user", "assistant", "tool"])

    def test_content_parts_pass_through_and_the_view_keeps_the_facade(self):
        parts = [{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "data:,"}}]
        self.assertEqual(PlainTextMessage(role="user", content=parts).to_dict()["content"], parts)
        self.assertEqual(PlainTextMessage(role="user", content="a").to_dict(), {"role": "user", "content": "a"})
        self.assertEqual(ChatMessage(role="user", content="a").to_dict()["content"], [{"type": "text", "text": "a"}])
        self.assertIsInstance(to_chat_message({"role": "user", "content": "a"}), PlainTextMessage)

        class Facade:
            model_name = "m"

        view = plain_text(Facade())
        self.assertEqual(view.model_name, "m")
        self.assertIs(plain_text(view), view)


if __name__ == "__main__":
    unittest.main()
