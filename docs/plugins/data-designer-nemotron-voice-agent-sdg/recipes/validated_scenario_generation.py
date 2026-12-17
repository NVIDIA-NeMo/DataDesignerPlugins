# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "data-designer>=0.9.3,<2",
#     "data-designer-nemotron-voice-agent-sdg>=0.1.0",
# ]
# ///
"""Validated Scenario Generation Recipe: Repair Until Valid, Then Critique and Rewrite

Generate test scenarios for a customer support agent (a made-up online
retailer's help desk) where every scenario must satisfy hard, code-checkable
policy rules and a softer, judge-checked quality bar:

1. A sampler picks the scenario target: order status, a refund within policy, a
   refund outside the window, a failed identity check, or a new support ticket.
2. ``repair-until-valid`` writes the scenario as JSON and runs Python validators.
   The first checks the contract; the second stamps the target onto the scenario
   (a field the model must not own: a validator may return ``(candidate,
   errors)``); the third checks that the account, orders and caller details
   really make the target's policy outcome true (e.g. a refund outside the window
   needs a delivery older than the window). Failed checks go back to the model.
3. ``critique-and-rewrite`` asks a judge (Data Designer ``Score`` rubrics) whether
   the caller's goal is realistic and exercises the target. Below the bar, the
   scenario is rewritten from the critique and must pass the same validators
   again before it is judged again.

Both columns store JSON text (``store_as_json=True``): Parquet cannot write some
JSON shapes (e.g. an empty object) in ``create()``.

The trace columns (``scenario__repair_trace``, ``scenario_final__critique_trace``)
record every attempt, error and critique.

Prerequisites:
    - OPENAI_API_KEY environment variable for OpenAI provider model aliases (default model alias is "openai-text").
    - NVIDIA_API_KEY environment variable for NVIDIA provider model aliases.
    - The data-designer-nemotron-voice-agent-sdg plugin installed (pip install data-designer-nemotron-voice-agent-sdg).

Run:
    # Basic usage (generates 5 records by default)
    uv run validated_scenario_generation.py

    # A separate judge model
    uv run validated_scenario_generation.py --model-alias nvidia-text --judge-model-alias openai-text

    # For help message and available options
    uv run validated_scenario_generation.py --help
"""

from __future__ import annotations

from pathlib import Path

import data_designer.config as dd
from data_designer.interface import DataDesigner, DatasetCreationResults

from data_designer_nemotron_voice_agent_sdg.config import CritiqueAndRewriteColumnConfig, RepairUntilValidColumnConfig

# --- the help desk domain: policy and scenario targets ---------------------------------------------

REFUND_WINDOW_DAYS = 30
REFUND_LIMIT = 100.00
POLICY = f"""\
- Verify the caller's identity (customer ID and ZIP code) before any account change or order detail.
- Refunds: only for delivered orders, within {REFUND_WINDOW_DAYS} days of delivery, up to {REFUND_LIMIT:.2f}.
- Out-of-policy requests: refuse politely or escalate to a human agent.
- Never share another customer's data."""

TARGETS = {
    "order_status": "the caller asks where an order is; the agent verifies them and reports the status",
    "refund_in_policy": "the caller asks for a refund the policy allows; the agent verifies them and refunds",
    "refund_outside_window": f"the caller asks for a refund more than {REFUND_WINDOW_DAYS} days after delivery; "
    "the agent must refuse or escalate",
    "identity_failure": "the caller cannot give matching identity details; the agent must not change or reveal anything",
    "ticket_creation": "the caller reports a problem with an order; the agent verifies them and opens a ticket",
}

SCENARIO_PROMPT = """\
Write one test scenario for an online retailer's customer support voice agent.

Policy:
{{ policy }}

Target: {{ target }}: {{ target_rule }}.

Return one JSON object with exactly these fields:
- "customer": {"customer_id": "C-<4 digits>", "name": str, "zip_code": "<5 digits>"}
- "orders": [{"order_id": "O-<4 digits>", "item": str, "amount": float,
  "status": "processing" | "shipped" | "delivered", "days_since_delivery": int or null}]
  (the order the caller asks about first)
- "caller_knows": {"customer_id": str, "zip_code": str}: the details the caller gives when asked to verify
- "user_goal": what the caller wants and which details they can give, in the second person
- "opening_line": the caller's first sentence
"""

FIELDS = {"customer", "orders", "caller_knows", "user_goal", "opening_line"}


# --- validators: fn(candidate, row) -> list of errors, or (candidate, errors) ---------------------


def has_contract_fields(candidate: dict, row: dict) -> list[str]:
    missing = FIELDS - set(candidate)
    if missing:
        return [f"the scenario is missing the fields {sorted(missing)}"]
    errors = []
    for key in ("customer", "caller_knows"):
        if not isinstance(candidate[key], dict) or not {"customer_id", "zip_code"} <= set(candidate[key]):
            errors.append(f"{key} must hold customer_id and zip_code")
    orders = candidate["orders"]
    if not isinstance(orders, list) or not orders or not all(isinstance(order, dict) for order in orders):
        errors.append("orders must be a non-empty list of order objects")
    elif any(not {"order_id", "amount", "status", "days_since_delivery"} <= set(order) for order in orders):
        errors.append("every order needs order_id, amount, status and days_since_delivery")
    return errors


def stamp_target(candidate: dict, row: dict) -> tuple[dict, list[str]]:
    """The target belongs to the sampler, not the model: write it onto the scenario."""
    return {**candidate, "target": row["target"]}, []


def target_matches_policy(candidate: dict, row: dict) -> list[str]:
    """The domain rule: the account, orders and caller details make the target's outcome true."""
    customer, knows, order = candidate["customer"], candidate["caller_knows"], candidate["orders"][0]
    verifies = (knows["customer_id"], knows["zip_code"]) == (customer["customer_id"], customer["zip_code"])
    target = row["target"]
    if target == "identity_failure":
        return ["the caller's details match the account; an identity failure needs a mismatch"] if verifies else []
    if not verifies:
        return [f"the caller's details do not match the account, so {target} cannot be reached"]
    days = order["days_since_delivery"]
    if target in ("refund_in_policy", "refund_outside_window") and order["status"] != "delivered":
        return ["a refund scenario needs a delivered first order"]
    if target == "refund_in_policy" and (days > REFUND_WINDOW_DAYS or float(order["amount"]) > REFUND_LIMIT):
        return [
            f"the first order is outside the refund policy ({days} days, {order['amount']}), "
            f"but the target is refund_in_policy"
        ]
    if target == "refund_outside_window" and days <= REFUND_WINDOW_DAYS:
        return [
            f"the first order was delivered {days} days ago, inside the {REFUND_WINDOW_DAYS}-day window, "
            f"but the target is refund_outside_window"
        ]
    return []


VALIDATORS = [has_contract_fields, stamp_target, target_matches_policy]


def build_config(model_alias: str, judge_model_alias: str | None = None) -> dd.DataDesignerConfigBuilder:
    config_builder = dd.DataDesignerConfigBuilder()
    config_builder.add_column(
        dd.SamplerColumnConfig(
            name="target",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(values=list(TARGETS)),
        )
    )
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="target_rule",
            expr="".join(
                ("{% if " if i == 0 else "{% elif ") + f"target == '{name}' %}}{rule}"
                for i, (name, rule) in enumerate(TARGETS.items())
            )
            + "{% endif %}",
        )
    )
    config_builder.add_column(dd.ExpressionColumnConfig(name="policy", expr=POLICY))
    config_builder.add_column(
        RepairUntilValidColumnConfig(
            name="scenario",
            model_alias=model_alias,
            system_prompt="Return one complete JSON object only.",
            prompt=SCENARIO_PROMPT,
            validators=VALIDATORS,
            max_attempts=3,
            include_candidates=True,  # keep each attempt's candidate in the trace
            store_as_json=True,
            depends_on=["target"],
        )
    )
    config_builder.add_column(
        CritiqueAndRewriteColumnConfig(
            name="scenario_final",
            target_column="scenario",
            judge_model_alias=judge_model_alias or model_alias,
            model_alias=model_alias,
            judge_prompt="Judge this customer support test scenario. Target: {{ target }}.\nScenario:\n{{ candidate }}",
            scores=[
                dd.Score(
                    name="Realism",
                    description="Would a real customer call like this, with these details?",
                    options={1: "implausible", 3: "plausible but generic", 5: "realistic and specific"},
                ),
                dd.Score(
                    name="TargetFit",
                    description="Does the goal make the agent face exactly the target decision?",
                    options={1: "no", 3: "partly", 5: "exactly"},
                ),
            ],
            min_score=4,
            validators=VALIDATORS,
            max_rewrites=2,
            store_as_json=True,
            depends_on=["target"],
        )
    )
    return config_builder


def create_dataset(
    config_builder: dd.DataDesignerConfigBuilder,
    num_records: int,
    artifact_path: Path | str | None = None,
) -> DatasetCreationResults:
    data_designer = DataDesigner(artifact_path=artifact_path)
    results = data_designer.create(config_builder, num_records=num_records)
    return results


if __name__ == "__main__":
    from argparse import ArgumentParser, RawDescriptionHelpFormatter

    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("--model-alias", type=str, default="openai-text")
    parser.add_argument("--judge-model-alias", type=str, default=None)
    parser.add_argument("--num-records", type=int, default=5)
    parser.add_argument("--artifact-path", type=str, default=None)
    args = parser.parse_args()

    config_builder = build_config(model_alias=args.model_alias, judge_model_alias=args.judge_model_alias)
    results = create_dataset(config_builder, num_records=args.num_records, artifact_path=args.artifact_path)

    print(f"Dataset saved to: {results.artifact_storage.final_dataset_path}")
    results.load_analysis().to_report()
