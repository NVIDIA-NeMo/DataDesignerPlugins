# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""critique-and-rewrite end to end through Data Designer, against the offline stub endpoint."""

import json
import unittest

from support import run

from data_designer_nemotron_voice_agent_sdg.callables import StopRepair
from data_designer_nemotron_voice_agent_sdg.config import CritiqueAndRewriteColumnConfig, RepairUntilValidColumnConfig


def positive(candidate, row):
    return [] if candidate["n"] > 0 else ["n must be positive"]


def verdict(judgment, candidate, row):
    return {"passed": judgment["ok"], "critique": judgment["issues"], "rewrite": judgment.get("rewrite", True)}


def draft():
    return RepairUntilValidColumnConfig(name="draft", model_alias="generator", prompt="Pick n for {{ topic }}.")


def critic(**changes):
    return CritiqueAndRewriteColumnConfig(
        **{
            "name": "final",
            "target_column": "draft",
            "judge_model_alias": "judge",
            "model_alias": "generator",
            "judge_prompt": "JUDGE {{ candidate }} for {{ topic }}",
            "verdict_fn": verdict,
            "validators": [positive],
            **changes,
        }
    )


def script(judge, rewrite, first=json.dumps({"n": 1})):
    def respond(messages):
        text = messages[-1]["content"]
        if text.startswith("JUDGE"):
            return judge(text)
        if text.startswith("Revise"):
            return rewrite(text)
        return first

    return respond


class CritiqueAndRewriteTests(unittest.TestCase):
    def test_a_failed_critique_is_rewritten_and_judged_again(self):
        judge = lambda t: json.dumps({"ok": '"n": 3' in t, "issues": ["n must be 3"]})
        (row,), stub = run([draft(), critic()], script(judge, lambda t: json.dumps({"n": 3})))
        self.assertEqual(row["final"], {"n": 3})
        trace = row["final__critique_trace"]
        self.assertTrue(trace["passed"])
        self.assertEqual(trace["rewrites"], 1)
        self.assertEqual([r["type"] for r in trace["rounds"]], ["judge", "rewrite", "judge"])
        rewrite_prompt = stub.user_prompts()[2]
        self.assertIn('Candidate:\n{"n": 1}', rewrite_prompt)
        self.assertIn("Critique:\n- n must be 3", rewrite_prompt)
        self.assertEqual(stub.user_prompts()[1], 'JUDGE {"n": 1} for apples')

    def test_an_invalid_rewrite_is_retried_with_its_errors_without_rejudging(self):
        rewrites = iter([json.dumps({"n": -1}), json.dumps({"n": 3})])
        judge = lambda t: json.dumps({"ok": '"n": 3' in t, "issues": ["n must be 3"]})
        (row,), stub = run([draft(), critic(max_rewrites=2)], script(judge, lambda t: next(rewrites)))
        trace = row["final__critique_trace"]
        self.assertEqual([r["type"] for r in trace["rounds"]], ["judge", "rewrite", "rewrite", "judge"])
        self.assertEqual(trace["rounds"][1]["errors"], ["n must be positive"])
        self.assertIn("failed validation:\n- n must be positive", stub.user_prompts()[3])
        self.assertTrue(trace["passed"])

    def test_the_budget_bounds_the_rewrites_and_keeps_the_last_valid_candidate(self):
        judge = lambda t: json.dumps({"ok": False, "issues": ["never good"]})
        (row,), _ = run([draft(), critic(max_rewrites=1)], script(judge, lambda t: json.dumps({"n": 7})))
        self.assertEqual(row["final"], {"n": 7})
        self.assertFalse(row["final__critique_trace"]["passed"])
        self.assertEqual(row["final__critique_trace"]["rewrites"], 1)

    def test_budget_from_shares_the_attempt_budget_with_the_repair_column(self):
        # The draft spends 2 of 3 attempts (n=-1 fails "positive"), so one rewrite is left.
        def respond(messages):
            text = messages[-1]["content"]
            if text.startswith("JUDGE"):
                return json.dumps({"ok": False, "issues": ["never good"]})
            if text.startswith("Revise"):
                return json.dumps({"n": 7})
            return json.dumps({"n": 1 if "failed validation" in text else -1})

        draft_column = RepairUntilValidColumnConfig(
            name="draft", model_alias="generator", prompt="Pick n for {{ topic }}.", validators=[positive]
        )
        (row,), _ = run([draft_column, critic(max_rewrites=3, budget_from="draft")], respond)
        self.assertEqual(row["draft__repair_trace"]["attempts"], 2)
        self.assertEqual(row["final__critique_trace"]["rewrites"], 1)
        self.assertEqual(critic(budget_from="draft").required_columns, ["draft", "draft__repair_trace", "topic"])

    def test_a_validator_can_stop_the_rewrites(self):
        def upstream(candidate, row):
            if candidate["n"] == 9:
                raise StopRepair(["the fault is upstream"])
            return []

        judge = lambda t: json.dumps({"ok": False, "issues": ["n must be 3"]})
        (row,), stub = run(
            [draft(), critic(validators=[upstream], max_rewrites=3)], script(judge, lambda t: json.dumps({"n": 9}))
        )
        trace = row["final__critique_trace"]
        self.assertEqual([r["type"] for r in trace["rounds"]], ["judge", "rewrite"])
        self.assertTrue(trace["rounds"][-1]["stopped"])
        self.assertFalse(trace["passed"])


if __name__ == "__main__":
    unittest.main()
