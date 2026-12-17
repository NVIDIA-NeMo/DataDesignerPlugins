# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""repair-until-valid end to end through Data Designer, against the offline stub endpoint."""

import json
import unittest

from support import run

from data_designer_nemotron_voice_agent_sdg.callables import StopRepair
from data_designer_nemotron_voice_agent_sdg.config import RepairUntilValidColumnConfig


def even(candidate, row):
    return [] if candidate["n"] % 2 == 0 else [f"n={candidate['n']} must be even"]


def stamp(candidate, row):
    """A completing validator: writes a field the model does not own."""
    return {**candidate, "topic": row["topic"]}, []


def odd_then_even(messages):
    return json.dumps({"n": 2 if "failed validation" in messages[-1]["content"] else 3})


def column(**changes):
    return RepairUntilValidColumnConfig(
        **{
            "name": "obj",
            "model_alias": "generator",
            "prompt": "Pick n for {{ topic }}.",
            "validators": [even],
            **changes,
        }
    )


class RepairUntilValidTests(unittest.TestCase):
    def test_errors_are_fed_back_until_the_candidate_is_valid(self):
        (row,), stub = run([column()], odd_then_even)
        self.assertEqual(row["obj"], {"n": 2})
        trace = row["obj__repair_trace"]
        self.assertTrue(trace["valid"])
        self.assertEqual(trace["attempts"], 2)
        self.assertEqual(trace["rounds"][0]["errors"], ["n=3 must be even"])
        self.assertEqual(trace["rounds"][0]["validator"], "even")
        first, second = stub.user_prompts()
        self.assertEqual(first, "Pick n for apples.")
        self.assertTrue(
            second.startswith("Pick n for apples.\n\nYour previous response failed validation:\n- n=3 must be even")
        )
        self.assertIn('Previous response:\n{"n": 3}', second)
        # reprompt: every attempt is a fresh single-turn request
        self.assertEqual([len(r["messages"]) for r in stub.requests], [1, 1])

    def test_exhausted_attempts_keep_the_last_candidate_and_mark_it_invalid(self):
        (row,), stub = run([column(max_attempts=2)], lambda m: json.dumps({"n": 5}))
        self.assertEqual(row["obj"], {"n": 5})
        self.assertFalse(row["obj__repair_trace"]["valid"])
        self.assertEqual(len(stub.requests), 2)
        (row,), _ = run([column(max_attempts=1, on_failure="null")], lambda m: json.dumps({"n": 5}))
        self.assertIsNone(row["obj"])

    def test_repairs_may_use_another_model(self):
        (row,), stub = run([column(repair_model_alias="judge")], odd_then_even)
        self.assertTrue(row["obj__repair_trace"]["valid"])
        self.assertEqual([r["model"] for r in stub.requests], ["generator", "judge"])

    def test_dd_correction_mode_uses_data_designer_correction_steps(self):
        (row,), stub = run([column(feedback="dd_correction")], odd_then_even)
        self.assertEqual(row["obj"], {"n": 2})
        self.assertEqual([len(r["messages"]) for r in stub.requests], [1, 3])
        correction = stub.requests[1]["messages"]
        self.assertEqual(correction[1], {"role": "assistant", "content": '{"n": 3}'})
        self.assertTrue(correction[2]["content"].startswith("Your response failed validation:\n- n=3 must be even"))

    def test_a_validator_can_stop_the_loop(self):
        def upstream(candidate, row):
            if candidate["n"] == 3:
                raise StopRepair(["the fault is upstream"])
            return []

        for feedback in ("reprompt", "dd_correction"):
            with self.subTest(feedback):
                (row,), stub = run([column(validators=[upstream], feedback=feedback)], odd_then_even)
                trace = row["obj__repair_trace"]
                self.assertEqual((trace["valid"], trace["stopped"], trace["attempts"]), (False, True, 1))
                self.assertEqual(trace["rounds"][0]["errors"], ["the fault is upstream"])
                self.assertEqual(len(stub.requests), 1)

    def test_completing_validators_replace_the_candidate_and_import_strings_resolve(self):
        (row,), _ = run(
            [column(validators=[stamp, "test_repair_until_valid:even"], include_raw=False)],
            odd_then_even,
        )
        self.assertEqual(row["obj"], {"n": 2, "topic": "apples"})
        self.assertNotIn("raw", row["obj__repair_trace"]["rounds"][0])


if __name__ == "__main__":
    unittest.main()
