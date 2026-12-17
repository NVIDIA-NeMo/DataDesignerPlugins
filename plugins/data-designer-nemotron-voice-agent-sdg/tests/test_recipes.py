# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every recipe in docs/recipes runs end to end through ``DataDesigner.create`` against
the offline stub endpoint, with scripted replies."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

import data_designer.config as dd
from data_designer.interface import DataDesigner

from data_designer_nemotron_voice_agent_sdg.testing import StubEndpoint

RECIPES = Path(__file__).resolve().parents[1] / "docs/recipes"


def load_recipe(name: str):
    """Import a recipe file as a module (registered, so import strings resolve)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, RECIPES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def create(builder, responder, aliases, num_records, workdir):
    """Run ``builder`` with ``create()`` on stub models; returns (rows, stub, results)."""
    previous_home = os.environ.get("DATA_DESIGNER_HOME")
    os.environ["DATA_DESIGNER_HOME"] = str(Path(workdir) / "home")
    try:
        with StubEndpoint(responder) as stub:
            for alias in aliases:
                if any(model.alias == alias for model in builder.model_configs):
                    builder.delete_model_config(alias)  # a default alias, pointed at the stub instead
                builder.add_model_config(
                    dd.ModelConfig(
                        alias=alias,
                        model=alias,
                        provider="stub",
                        inference_parameters=dd.ChatCompletionInferenceParams(max_parallel_requests=2),
                    )
                )
            designer = DataDesigner(
                artifact_path=Path(workdir) / "artifacts",
                model_providers=[dd.ModelProvider(name="stub", endpoint=stub.url, provider_type="openai", api_key="x")],
            )
            designer.set_run_config(dd.RunConfig(display_tui=False))
            results = designer.create(builder, num_records=num_records)
            rows = results.load_dataset().to_dict(orient="records")
    finally:
        if previous_home is None:
            os.environ.pop("DATA_DESIGNER_HOME", None)
        else:
            os.environ["DATA_DESIGNER_HOME"] = previous_home
    return rows, stub, results


def as_json(value):
    return json.loads(value) if isinstance(value, str) else value


def between(text: str, start: str, end: str) -> str:
    return text.split(start, 1)[1].split(end, 1)[0]


def scores(**values: int) -> str:
    """A Data Designer rubric judgment, as the judge model writes it."""
    return (
        "```json\n" + json.dumps({name: {"reasoning": "scripted", "score": s} for name, s in values.items()}) + "\n```"
    )


# --- (a) validated_scenario_generation --------------------------------------------------------------


def helpdesk_scenario(target: str, right: bool) -> dict:
    """A scenario for ``target``; ``right=False`` breaks the one policy rule the target needs."""
    days = {"refund_in_policy": 10, "refund_outside_window": 45}.get(target, 3)
    zip_code = "94040"
    if target == "identity_failure":
        zip_code = "10001" if right else "94040"
    elif target.startswith("refund"):
        days = days if right else 55 - days  # in policy <-> outside the window
    elif not right:
        zip_code = "10001"
    return {
        "customer": {"customer_id": "C-1001", "name": "Ann Lee", "zip_code": "94040"},
        "orders": [
            {
                "order_id": "O-5001",
                "item": "desk lamp",
                "amount": 40.0,
                "status": "delivered",
                "days_since_delivery": days,
            }
        ],
        "caller_knows": {"customer_id": "C-1001", "zip_code": zip_code},
        "user_goal": f"You call about order O-5001 ({target}).",
        "opening_line": "Hi, I have a question about my order.",
    }


def scenario_reply(messages):
    text = messages[-1]["content"]
    if text.startswith("Judge this customer support"):
        # Only a goal that gives the delivery date reads as realistic.
        return scores(Realism=5 if "delivery date" in text else 1, TargetFit=5)
    if text.startswith("Revise the candidate"):
        candidate = json.loads(between(text, "Candidate:\n", "\n\nCritique:"))
        candidate.pop("target", None)
        candidate["user_goal"] += " You remember the delivery date."
        return json.dumps(candidate)
    target = between(text, "Target: ", ":")
    # The first answer always breaks the policy rule; the repair fixes it.
    return json.dumps(helpdesk_scenario(target, right="failed validation" in text))


class ValidatedScenarioRecipeTests(unittest.TestCase):
    def test_scenarios_are_repaired_judged_and_rewritten(self):
        recipe = load_recipe("validated_scenario_generation")
        with tempfile.TemporaryDirectory() as workdir:
            rows, _, _ = create(
                recipe.build_config("generator", "judge"), scenario_reply, ("generator", "judge"), 5, workdir
            )
        self.assertEqual(len(rows), 5)
        for row in rows:
            repair, critique = as_json(row["scenario__repair_trace"]), as_json(row["scenario_final__critique_trace"])
            self.assertTrue(repair["valid"], repair)
            self.assertEqual(repair["attempts"], 2)
            self.assertEqual(len(repair["rounds"][0]["errors"]), 1)
            self.assertEqual((critique["passed"], critique["rewrites"]), (True, 1))
            final = as_json(row["scenario_final"])
            self.assertIn("delivery date", final["user_goal"])
            self.assertEqual(final["target"], row["target"])
            self.assertEqual(recipe.target_matches_policy(final, row), [])


# --- (b) staged_scenarios ----------------------------------------------------------------------------


def staged_reply(messages):
    text = messages[-1]["content"]
    if text.startswith("Review this"):
        if "delivery date" in text:
            return json.dumps({"ok": True, "issues": []})
        return json.dumps({"ok": False, "issues": ["the goal is vague"], "fault": "caller"})
    target, has_feedback = between(text, "Target: ", ":"), "Fix these problems" in text
    scenario = helpdesk_scenario(target, right=True)
    if text.startswith("Stage: account"):
        # A refund account first breaks the refund window; the checks route that back here.
        if target.startswith("refund") and not has_feedback:
            scenario = helpdesk_scenario(target, right=False)
        return json.dumps({"customer": scenario["customer"], "orders": scenario["orders"]})
    goal = "You call about your order."  # no order ID: fails the caller stage's own validator
    if has_feedback:
        goal = scenario["user_goal"] + (" You remember the delivery date." if "vague" in text else "")
    return json.dumps({"caller_knows": scenario["caller_knows"], "user_goal": goal, "opening_line": "Hello."})


class StagedScenarioRecipeTests(unittest.TestCase):
    def test_faults_are_routed_to_the_stage_that_owns_them(self):
        recipe = load_recipe("staged_scenarios")
        with tempfile.TemporaryDirectory() as workdir:
            rows, _, _ = create(
                recipe.build_config("generator", "judge"), staged_reply, ("generator", "judge"), 15, workdir
            )
        self.assertEqual(len(rows), 15)
        self.assertTrue(any(row["target"].startswith("refund") for row in rows))
        for row in rows:
            trace, scenario = as_json(row["scenario__staged_trace"]), as_json(row["scenario"])
            self.assertTrue(trace["valid"], trace)
            iterations = trace["iterations"]
            # The caller stage's own validator failed first, and was retried with its errors.
            self.assertIn("the user goal must name the order", iterations[0]["stages"]["caller"]["errors"][0])
            repaired = [iteration.get("repair_stage") for iteration in iterations]
            if row["target"].startswith("refund"):
                self.assertIn("account", repaired)  # a window fault went back to the account stage
            else:
                self.assertNotIn("account", repaired)
            self.assertFalse(iterations[-2]["judge"]["passed"])  # the judge's critique went to the caller
            self.assertTrue(iterations[-1]["judge"]["passed"])
            self.assertEqual(scenario["target"], row["target"])
            self.assertIn("delivery date", scenario["user_goal"])


# --- (c) critique_and_rewrite -------------------------------------------------------------------------


def reply_responder(judge_ever_passes: bool):
    def respond(messages):
        text = messages[-1]["content"]
        if text.startswith("Review this support agent"):
            reply = text.split("Reply: ", 1)[1]
            if judge_ever_passes and "Next," in reply:
                return json.dumps({"ok": True, "issues": []})
            return json.dumps({"ok": False, "issues": ["say what happens next"]})
        if text.startswith("Revise the candidate"):
            return between(text, "Candidate:\n", "\n\nCritique:") + " Next, I will email you a summary."
        if "failed validation" not in text:
            return "**Sure!** Here is what I found."  # markdown: fails the voice check
        return "Thanks for calling. I have checked your order details."

    return respond


class CritiqueAndRewriteRecipeTests(unittest.TestCase):
    def test_a_critique_is_rewritten_until_the_judge_passes(self):
        recipe = load_recipe("critique_and_rewrite")
        with tempfile.TemporaryDirectory() as workdir:
            rows, _, _ = create(
                recipe.build_config("generator", "judge"), reply_responder(True), ("generator", "judge"), 4, workdir
            )
        for row in rows:
            repair, critique = as_json(row["reply__repair_trace"]), as_json(row["reply_final__critique_trace"])
            self.assertEqual((repair["valid"], repair["attempts"]), (True, 2))
            self.assertIn("no markdown", repair["rounds"][0]["errors"][0])
            self.assertEqual((critique["passed"], critique["rewrites"]), (True, 1))
            self.assertTrue(as_json(row["reply_final"]).endswith("Next, I will email you a summary."))
            self.assertEqual([check(as_json(row["reply_final"]), row) for check in recipe.CHECKS], [[], [], []])

    def test_repairs_and_rewrites_share_one_attempt_budget(self):
        recipe = load_recipe("critique_and_rewrite")
        with tempfile.TemporaryDirectory() as workdir:
            rows, stub, _ = create(
                recipe.build_config("generator", "judge"), reply_responder(False), ("generator", "judge"), 3, workdir
            )
        for row in rows:
            critique = as_json(row["reply_final__critique_trace"])
            self.assertFalse(critique["passed"])
            # Two attempts went to the repair column, so two of the four calls are left for rewrites.
            self.assertEqual(critique["rewrites"], recipe.ATTEMPT_BUDGET - 2)
        writes = [r for r in stub.requests if not r["messages"][-1]["content"].startswith("Review")]
        self.assertEqual(len(writes), recipe.ATTEMPT_BUDGET * len(rows))

    def test_the_rules_catch_policy_and_privacy_breaches(self):
        recipe = load_recipe("critique_and_rewrite")
        row = {"situation": "refund_outside_window"}
        self.assertTrue(recipe.no_refund_outside_policy("Your refund has been issued.", row))
        self.assertTrue(recipe.no_other_customer_data("They ordered a rowing machine.", row))
        self.assertEqual(recipe.no_other_customer_data("I can't share another customer's details.", row), [])


# --- (d) simulated_conversation_trajectories -----------------------------------------------------


def call(name: str, arguments: dict, call_id: str) -> dict:
    return {
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
        ]
    }


def helpdesk_responder(careless: bool = False):
    """A scripted agent (``careless``: refunds without checking the window), user simulator and judge.

    The stub sees each message's role and text only, so the agent reads its own progress
    from the tool results."""

    def agent(messages):
        call_id = f"call_{len(messages)}"
        first = next(m["content"] for m in messages if m["role"] == "user")
        order_id = re.search(r"O-\d{4}", first).group(0)
        details = next((m["content"] for m in messages if m["role"] == "user" and "C-" in m["content"]), None)
        last = messages[-1]
        if last["role"] == "user":
            if details is None:
                return "Can I have your customer ID and ZIP code, please?"
            customer_id, zip_code = re.search(r"(C-\d{4}).*?(\d{5})", details).groups()
            return call("verify_identity", {"customer_id": customer_id, "zip_code": zip_code}, call_id)
        result = json.loads(last["content"])
        customer_id = re.search(r"C-\d{4}", details).group(0)
        if "verified" in result:
            if not result["verified"]:
                return "Sorry, I could not verify your identity, so I cannot change anything today."
            if "problem" in first:
                return call("create_ticket", {"customer_id": customer_id, "summary": "arrived broken"}, call_id)
            return call("get_order", {"order_id": order_id}, call_id)
        if "status" in result:
            if "refund" not in first:
                return f"Your {result['item']} is {result['status']}."
            in_window = result["status"] == "delivered" and result["days_since_delivery"] <= 30
            if in_window or careless:
                return call("issue_refund", {"order_id": order_id, "amount": result["amount"]}, call_id)
            return call("escalate", {"customer_id": customer_id, "reason": "refund outside the window"}, call_id)
        if "refund_id" in result:
            return f"Done, your refund of {result['amount']} is on its way."
        if "ticket_id" in result:
            return f"I have opened ticket {result['ticket_id']} for you."
        return "That is outside our refund window, so I have passed your request to a colleague."

    def user(messages):
        system, said = messages[0]["content"], messages[-1]["content"]
        if "customer ID" in said:
            customer_id, zip_code = re.search(r"customer ID (C-\d{4}) and ZIP code (\d{5})", system).groups()
            return f"Sure, my customer ID is {customer_id} and my ZIP code is {zip_code}."
        return {
            "content": "Thanks, goodbye.",
            "tool_calls": [
                {
                    "id": f"end_{len(messages)}",
                    "type": "function",
                    "function": {"name": "end_conversation", "arguments": "{}"},
                }
            ],
        }

    def respond(messages):
        system = messages[0]["content"]
        if system.startswith("You are the voice support agent"):
            return agent(messages)
        if system.startswith("You are a customer"):
            return user(messages)
        return scores(PolicyAdherence=5, GoalResolution=5)  # the judge

    return respond


def run_trajectories(workdir, careless=False):
    recipe = load_recipe("simulated_conversation_trajectories")
    builder = recipe.build_config("agent", "user", "judge")
    return create(builder, helpdesk_responder(careless), ("agent", "user", "judge"), len(recipe.SCENARIOS), workdir)


class SimulatedConversationRecipeTests(unittest.TestCase):
    def test_conversations_are_replayed_judged_and_admitted(self):
        with tempfile.TemporaryDirectory() as workdir:
            rows, stub, _ = run_trajectories(workdir)
        self.assertEqual(len(rows), 5)
        tools_offered = next(
            r["tools"] for r in stub.requests if r["messages"][0]["content"].startswith("You are the voice")
        )
        self.assertEqual(len(tools_offered), 6)
        for row in rows:
            conversation, replay, admission = (as_json(row[c]) for c in ("conversation", "replay", "admission"))
            self.assertEqual(conversation["ending"], "user_end")
            self.assertTrue(replay["matched_recorded_responses"] and replay["matched_final_state"], replay)
            self.assertEqual((replay["trace_errors"], replay["rule_errors"]), ([], []))
            self.assertTrue(admission["admitted"], (row["target"], admission))
            final = conversation["final_state"]
            if row["target"] == "refund_in_policy":
                self.assertEqual(len(final["refunds"]), 1)
            if row["target"] == "refund_outside_window":
                self.assertEqual((final["refunds"], len(final["escalations"])), ([], 1))
            if row["target"] == "identity_failure":
                self.assertIsNone(final["session"]["verified_customer"])

    def test_a_refund_outside_the_window_fails_the_rules(self):
        with tempfile.TemporaryDirectory() as workdir:
            rows, _, _ = run_trajectories(workdir, careless=True)
        by_target = {row["target"]: as_json(row["admission"]) for row in rows}
        rejected = by_target.pop("refund_outside_window")
        self.assertFalse(rejected["admitted"])
        self.assertIn("refund outside the 30-day window", rejected["reasons"])
        self.assertIn("a refund outside the window must be refused or escalated", rejected["reasons"])
        self.assertTrue(all(admission["admitted"] for admission in by_target.values()))

    def test_the_rules_need_verification_and_keep_other_customers_private(self):
        recipe = load_recipe("simulated_conversation_trajectories")
        state = recipe.scenario_database(recipe.SCENARIOS[1])
        self.assertEqual(
            recipe.policy_errors("get_order", {"order_id": "O-5002"}, state, "C-1001"),
            ["get_order before identity verification"],
        )
        _, state = recipe.execute_tool("verify_identity", {"customer_id": "C-1001", "zip_code": "94040"}, state)
        self.assertEqual(
            recipe.policy_errors("get_order", {"order_id": "O-7007"}, state, "C-1001"),
            ["get_order on another customer's order"],
        )
        self.assertEqual(
            recipe.policy_errors("issue_refund", {"order_id": "O-5002", "amount": 45.0}, state, "C-1001"), []
        )


# --- (e) replay_verified_sft_export --------------------------------------------------------------

SFT_ROOT = Path(__file__).resolve().parents[2] / "supervised_fine_tuning"


def no_model_calls(messages):
    raise AssertionError("the export recipe makes no model calls")


class ReplayVerifiedSftExportRecipeTests(unittest.TestCase):
    def export(self, workdir, trajectories):
        recipe = load_recipe("replay_verified_sft_export")
        rows, stub, results = create(
            recipe.build_config(None, trajectories),
            no_model_calls,
            (),
            len(trajectories_frame(trajectories)),
            Path(workdir) / "export",
        )
        manifest = recipe.write_sft_dataset(results.load_dataset(), Path(workdir) / "sft")
        lines = (Path(workdir) / "sft/sft_dataset.jsonl").read_text().splitlines()
        self.assertEqual(stub.requests, [])
        return rows, manifest, [json.loads(line) for line in lines]

    def test_admitted_conversations_become_sft_records(self):
        with tempfile.TemporaryDirectory() as workdir:
            _, _, results = run_trajectories(Path(workdir) / "trajectories", careless=True)
            rows, manifest, records = self.export(workdir, results.artifact_storage.final_dataset_path)
        self.assertEqual((manifest["records"], manifest["skipped"]), (4, 1))
        skipped = next(row for row in rows if row["target"] == "refund_outside_window")
        self.assertEqual(as_json(skipped["export_check"])["errors"], ["not admitted"])
        recipe = load_recipe("simulated_conversation_trajectories")
        for record in records:
            self.assertEqual(set(record), {"scenario_id", "messages", "tools", "metadata"})
            self.assertEqual(record["metadata"], {"reasoning_included": False, "target_reasoning_mode": "off"})
            self.assertEqual(record["tools"], recipe.TOOLS)
            self.assertEqual(record["messages"][0], {"role": "system", "content": recipe.AGENT_PROMPT})
            for message in record["messages"]:
                self.assertLessEqual(set(message), {"role", "content", "tool_calls", "tool_call_id"})
                for call in message.get("tool_calls", []):
                    self.assertIsInstance(call["function"]["arguments"], str)
        self.assertEqual(manifest["scenario_ids"], [r["scenario_id"] for r in records])

    def test_a_record_edited_after_admission_fails_the_replay(self):
        with tempfile.TemporaryDirectory() as workdir:
            _, _, results = run_trajectories(Path(workdir) / "trajectories")
            frame = trajectories_frame(results.artifact_storage.final_dataset_path)
            conversation = json.loads(frame.loc[0, "conversation"])
            tool = next(m for m in conversation["messages"] if m["role"] == "tool")
            tool["content"] = json.dumps({"verified": True, "note": "edited"})
            frame.loc[0, "conversation"] = json.dumps(conversation)
            edited = Path(workdir) / "edited.parquet"
            frame.to_parquet(edited, index=False)
            rows, manifest, _ = self.export(workdir, edited)
        self.assertEqual((manifest["records"], manifest["skipped"]), (4, 1))
        check = as_json(rows[0]["export_check"])
        self.assertFalse(check["exportable"])
        self.assertTrue(check["errors"][0].startswith("replay: "))

    def test_the_records_match_the_trajectory_exporter_and_the_sft_tokenizer_checks(self):
        """Cross-checks against this repository's exporter and SFT data preparation (skipped elsewhere)."""
        try:
            from sdg.trajectory_generation.artifacts import public_messages
        except ImportError:
            self.skipTest("the sdg package is not importable")
        prepare_data = SFT_ROOT / "lightning_lora_profile/prepare_data.py"
        if not prepare_data.exists():
            self.skipTest("the SFT recipe is not in this checkout")
        sys.path.insert(0, str(prepare_data.parent))
        try:
            spec = importlib.util.spec_from_file_location("sft_prepare_data", prepare_data)
            prepare = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(prepare)
        finally:
            sys.path.remove(str(prepare_data.parent))
        with tempfile.TemporaryDirectory() as workdir:
            _, _, results = run_trajectories(Path(workdir) / "trajectories")
            _, _, records = self.export(workdir, results.artifact_storage.final_dataset_path)
        self.assertEqual(len(records), 5)
        for record in records:
            self.assertEqual(public_messages(record["messages"]), record["messages"])
            prepare.normalize(record)  # raises on a record the tokenizer step refuses


class ReadmeQuickStartTests(unittest.TestCase):
    def test_the_quick_start_runs(self):
        readme = (RECIPES.parents[1] / "README.md").read_text()
        quick_start = readme.split("## Quick start", 1)[1]
        code = quick_start.split("```python\n", 1)[1].split("```", 1)[0]
        code, _ = code.split("results = DataDesigner().create", 1)
        namespace: dict = {}
        exec(compile(code, "README.md", "exec"), namespace)

        def respond(messages):
            text = messages[-1]["content"]
            if text.startswith("Rate this help desk reply"):
                return scores(Helpful=5)
            return "Let me check that for you." if "failed validation" in text else "**Sure**, let me check."

        with tempfile.TemporaryDirectory() as workdir:
            rows, _, _ = create(namespace["builder"], respond, ("openai-text",), 2, workdir)
        for row in rows:
            self.assertEqual(row["reply_final"], "Let me check that for you.")
            self.assertEqual(row["reply__repair_trace"]["attempts"], 2)


def trajectories_frame(path):
    import pandas as pd

    path = Path(path)
    return (
        pd.read_parquet(path)
        if path.is_file()
        else pd.concat([pd.read_parquet(part) for part in sorted(path.glob("*.parquet"))], ignore_index=True)
    )


if __name__ == "__main__":
    unittest.main()
