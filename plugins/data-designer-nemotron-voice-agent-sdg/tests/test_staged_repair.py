# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""staged-repair end to end through Data Designer, against the offline stub endpoint.

Two stages: ``plan`` writes {"n": int}, ``detail`` writes {"text": str} from the plan.
The checks need n even and text mentioning n; a routing function sends an odd n
back to ``plan`` (the earlier stage), anything else to ``detail``.
"""

import json
import unittest

from support import run

from data_designer_nemotron_voice_agent_sdg.config import StageConfig, StagedRepairColumnConfig


def plan_prompt(context):
    return f"PLAN for {context['topic']}"


def detail_prompt(context):
    return f"DETAIL for plan {json.dumps(context['outputs']['plan'])}"


def repair(context):
    if not context["errors"]:
        return context["prompt"]
    return f"{context['prompt']} | FIX {context['errors']} | PREVIOUS {json.dumps(context['previous'])}"


def plan_keys(candidate, row):
    return [] if "n" in candidate else ["plan needs n"]


def checks(outputs, row):
    candidate = {**outputs["plan"], **outputs["detail"]}
    errors = []
    if candidate["n"] % 2:
        errors.append(f"n={candidate['n']} is odd")
    if str(candidate["n"]) not in candidate["text"]:
        errors.append("text must mention n")
    return candidate, errors


def route(candidate, errors, previous_errors, row):
    if any("odd" in error for error in errors):
        return "plan", [error for error in errors if "odd" in error]
    return "detail", errors


def verdict(judgment, candidate, row):
    return {"passed": judgment["ok"], "critique": judgment.get("issues", []), "route": judgment.get("route")}


def column(**changes):
    stages = [
        StageConfig(
            name="plan",
            model_alias="generator",
            prompt=plan_prompt,
            repair_prompt=repair,
            validators=[plan_keys],
            max_attempts=changes.pop("plan_attempts", 2),
        ),
        StageConfig(
            name="detail",
            model_alias="generator",
            prompt=detail_prompt,
            repair_prompt=repair,
            max_attempts=changes.pop("detail_attempts", 2),
        ),
    ]
    return StagedRepairColumnConfig(
        **{
            "name": "case",
            "stages": stages,
            "checks": [checks],
            "route_fn": route,
            "max_iterations": 4,
            "depends_on": ["topic"],
            **changes,
        }
    )


def script(plans, details, judgments=()):
    plans, details, judgments = iter(plans), iter(details), iter(judgments)

    def respond(messages):
        text = messages[-1]["content"]
        if text.startswith("PLAN"):
            return json.dumps(next(plans))
        if text.startswith("DETAIL"):
            return json.dumps(next(details))
        return json.dumps(next(judgments))

    return respond


class StagedRepairTests(unittest.TestCase):
    def test_a_fault_routed_to_the_earlier_stage_redoes_it_and_the_later_ones(self):
        (row,), stub = run([column()], script([{"n": 3}, {"n": 4}], [{"text": "n is 3"}, {"text": "n is 4"}]))
        self.assertEqual(row["case"], {"n": 4, "text": "n is 4"})
        trace = row["case__staged_trace"]
        self.assertTrue(trace["valid"])
        self.assertEqual([sorted(it["stages"]) for it in trace["iterations"]], [["detail", "plan"], ["detail", "plan"]])
        self.assertEqual(trace["iterations"][0]["repair_stage"], "plan")
        prompts = stub.user_prompts()
        self.assertEqual(prompts[2], "PLAN for apples | FIX ['n=3 is odd'] | PREVIOUS {\"n\": 3}")
        # the later stage starts over: no feedback, no previous record
        self.assertEqual(prompts[3], 'DETAIL for plan {"n": 4}')

    def test_a_fault_owned_by_the_last_stage_keeps_the_earlier_output(self):
        (row,), stub = run([column()], script([{"n": 2}], [{"text": "no number"}, {"text": "n is 2"}]))
        self.assertTrue(row["case__staged_trace"]["valid"])
        self.assertEqual(len(stub.requests), 3)
        self.assertIn("FIX ['text must mention n']", stub.user_prompts()[2])

    def test_an_earlier_stage_without_budget_left_sends_the_fault_to_the_last_stage(self):
        (row,), stub = run([column(plan_attempts=1)], script([{"n": 3}], [{"text": "n is 3"}, {"text": "n is 3"}]))
        trace = row["case__staged_trace"]
        self.assertFalse(trace["valid"])
        self.assertEqual(trace["iterations"][0]["repair_stage"], "detail")
        self.assertEqual(row["case"], {"n": 3, "text": "n is 3"})  # the last candidate that reached the checks

    def test_a_judge_critique_can_route_to_an_earlier_stage(self):
        judge = dict(judge_model_alias="judge", judge_prompt=lambda context: "JUDGE", verdict_fn=verdict)
        (row,), stub = run(
            [column(**judge)],
            script(
                [{"n": 2}, {"n": 6}],
                [{"text": "n is 2"}, {"text": "n is 6"}],
                [{"ok": False, "issues": ["too small"], "route": "plan"}, {"ok": True}],
            ),
        )
        trace = row["case__staged_trace"]
        self.assertTrue(trace["valid"])
        self.assertEqual(trace["iterations"][0]["judge"]["critique"], ["too small"])
        self.assertEqual(trace["iterations"][0]["repair_stage"], "plan")
        self.assertIn("FIX ['too small']", stub.user_prompts()[3])

    def test_an_unknown_route_ends_the_row_marked(self):
        bad_route = lambda candidate, errors, previous, row: ("elsewhere", errors)
        (row,), _ = run([column(route_fn=bad_route)], script([{"n": 3}], [{"text": "n is 3"}]))
        trace = row["case__staged_trace"]
        self.assertFalse(trace["valid"])
        self.assertEqual(trace["iterations"][-1]["unsupported_route"], "elsewhere")


if __name__ == "__main__":
    unittest.main()
