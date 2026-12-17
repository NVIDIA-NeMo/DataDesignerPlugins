# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "data-designer>=0.9.3,<2",
#     "data-designer-nemotron-voice-agent-sdg>=0.1.0",
# ]
# ///
"""Staged Scenario Generation Recipe: Repair the Stage That Owns the Fault

Generate customer support test scenarios (a made-up online retailer's help desk)
in two stages, inside one ``staged-repair`` column:

1. ``account``: the customer's account and orders, the database the agent's
   tools will read.
2. ``caller``: the caller's goal, opening line and the identity details they
   give, written against the frozen account from stage 1.

Each stage has its own validators; a stage that fails them is retried with its
errors. With both stages accepted, the final ``checks`` apply the domain's policy
rules (e.g. a refund outside the window needs a delivery older than the window),
then a judge reviews the scenario. A failed check or a critique is *routed back
to the stage that owns it*: ``route_fn`` reads the owner tag each check writes
(``[account]`` or ``[caller]``), and the judge names the stage in its verdict.
Redoing the account discards the caller stage built on it and restarts it. Each
stage has its own call budget, and the loop has an iteration cap.

A DAG of one column per stage cannot do this: a downstream check cannot send work
back to an upstream column.

The trace column ``scenario__staged_trace`` records every iteration: each stage's
errors, the check errors, the judge verdict and the stage that was repaired.

Prerequisites:
    - OPENAI_API_KEY environment variable for OpenAI provider model aliases (default model alias is "openai-text").
    - NVIDIA_API_KEY environment variable for NVIDIA provider model aliases.
    - The data-designer-nemotron-voice-agent-sdg plugin installed (pip install data-designer-nemotron-voice-agent-sdg).

Run:
    # Basic usage (generates 5 records by default)
    uv run staged_scenarios.py

    # For help message and available options
    uv run staged_scenarios.py --help
"""

from __future__ import annotations

import json
from pathlib import Path

import data_designer.config as dd
from data_designer.interface import DataDesigner, DatasetCreationResults

from data_designer_nemotron_voice_agent_sdg.config import StageConfig, StagedRepairColumnConfig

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
STAGE_SYSTEM_PROMPT = "Return one complete JSON object only."


# --- stage prompts: callable(context) -> str; context = the row plus outputs (earlier stages) -------


def account_prompt(context: dict) -> str:
    target = context["target"]
    return f"""\
Stage: account. Write the account for a customer support test scenario.

Policy:
{POLICY}

Target: {target}: {TARGETS[target]}.
The account and its first order must make this target reachable.

Return one JSON object:
- "customer": {{"customer_id": "C-<4 digits>", "name": str, "zip_code": "<5 digits>"}}
- "orders": [{{"order_id": "O-<4 digits>", "item": str, "amount": float,
  "status": "processing" | "shipped" | "delivered", "days_since_delivery": int or null}}]"""


def caller_prompt(context: dict) -> str:
    target = context["target"]
    account = json.dumps(context["outputs"]["account"], indent=2)
    return f"""\
Stage: caller. Write the caller for a customer support test scenario.

Target: {target}: {TARGETS[target]}.
The account (fixed; do not change it):
{account}

Return one JSON object:
- "caller_knows": {{"customer_id": str, "zip_code": str}}: the details the caller gives when asked to verify
- "user_goal": what the caller wants, naming the order ID, in the second person
- "opening_line": the caller's first sentence"""


def repair_prompt(context: dict) -> str:
    """Every call of a stage: the base prompt, plus its feedback and last answer when there is feedback."""
    if not context["errors"]:
        return context["prompt"]
    errors = "\n".join(f"- {error}" for error in context["errors"])
    previous = f"\n\nYour previous answer:\n{context['raw']}" if context["has_previous"] else ""
    return f"{context['prompt']}\n\nFix these problems:\n{errors}{previous}\n\nReturn the entire corrected JSON object."


# --- stage validators: fn(candidate, row) -> list of errors -----------------------------------------


def account_contract(account: dict, row: dict) -> list[str]:
    customer, orders = account.get("customer"), account.get("orders")
    errors = []
    if not isinstance(customer, dict) or not {"customer_id", "name", "zip_code"} <= set(customer):
        errors.append("customer must hold customer_id, name and zip_code")
    if not isinstance(orders, list) or not orders:
        errors.append("orders must be a non-empty list")
    elif any(not {"order_id", "amount", "status", "days_since_delivery"} <= set(order) for order in orders):
        errors.append("every order needs order_id, amount, status and days_since_delivery")
    return errors


def caller_contract(caller: dict, row: dict) -> list[str]:
    errors = []
    knows = caller.get("caller_knows")
    if not isinstance(knows, dict) or not {"customer_id", "zip_code"} <= set(knows):
        errors.append("caller_knows must hold customer_id and zip_code")
    order_id = row["outputs"]["account"]["orders"][0]["order_id"]
    if order_id not in str(caller.get("user_goal", "")):
        errors.append(f"the user goal must name the order {order_id}")
    if not caller.get("opening_line"):
        errors.append("opening_line must be a sentence")
    return errors


# --- final checks: fn(outputs, row) -> (candidate, errors); errors carry their owner ---------------


def policy_checks(outputs: dict, row: dict) -> tuple[dict, list[str]]:
    """The domain rule: the account and the caller make the target's policy outcome true.
    Each error starts with the stage that owns it, which ``route_to_owner`` reads."""
    account, caller, target = outputs["account"], outputs["caller"], row["target"]
    candidate = {**account, **caller, "target": target}
    customer, knows, order = account["customer"], caller["caller_knows"], account["orders"][0]
    verifies = (knows["customer_id"], knows["zip_code"]) == (customer["customer_id"], customer["zip_code"])
    if target == "identity_failure":
        return candidate, [
            "[caller] the caller's details match the account; an identity failure needs a mismatch"
        ] if verifies else []
    if not verifies:
        return candidate, [f"[caller] the caller's details must match the account for {target}"]
    days = order["days_since_delivery"]
    if target.startswith("refund") and order["status"] != "delivered":
        return candidate, ["[account] a refund scenario needs a delivered first order"]
    if target == "refund_in_policy" and (days > REFUND_WINDOW_DAYS or float(order["amount"]) > REFUND_LIMIT):
        return candidate, [f"[account] the first order is outside the refund policy ({days} days, {order['amount']})"]
    if target == "refund_outside_window" and days <= REFUND_WINDOW_DAYS:
        return candidate, [
            f"[account] the first order was delivered {days} days ago, inside the {REFUND_WINDOW_DAYS}-day window"
        ]
    return candidate, []


def route_to_owner(candidate: dict, errors: list[str], previous_errors: list[str], row: dict) -> tuple[str, list[str]]:
    """Send failed checks to the stage that owns them (the account first: redoing it redoes the caller)."""
    owner = "account" if any(error.startswith("[account]") for error in errors) else "caller"
    return owner, [error.split("] ", 1)[-1] for error in errors]


# --- the judge: a JSON verdict that names the stage at fault ----------------------------------------


def judge_prompt(context: dict) -> str:
    return f"""\
Review this customer support test scenario. Target: {context["target"]}.

Scenario:
{json.dumps(context["candidate"], indent=2)}

Is it realistic, and does it make the agent face exactly the target decision?
Return JSON: {{"ok": bool, "issues": [str], "fault": "account" | "caller"}}
(fault: the part to rewrite when ok is false)."""


def verdict(judgment: dict, candidate: dict, row: dict) -> dict:
    if not isinstance(judgment.get("ok"), bool):
        raise ValueError("the judgment needs a boolean ok")
    route = judgment.get("fault") if judgment.get("fault") in ("account", "caller") else None
    return {"passed": judgment["ok"], "critique": judgment.get("issues") or [], "route": route}


def build_config(model_alias: str, judge_model_alias: str | None = None) -> dd.DataDesignerConfigBuilder:
    config_builder = dd.DataDesignerConfigBuilder()
    config_builder.add_column(
        dd.SamplerColumnConfig(
            name="target",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(values=list(TARGETS)),
        )
    )
    stage = dict(
        model_alias=model_alias, system_prompt=STAGE_SYSTEM_PROMPT, repair_prompt=repair_prompt, max_attempts=3
    )
    config_builder.add_column(
        StagedRepairColumnConfig(
            name="scenario",
            stages=[
                StageConfig(name="account", prompt=account_prompt, validators=[account_contract], **stage),
                StageConfig(name="caller", prompt=caller_prompt, validators=[caller_contract], **stage),
            ],
            checks=[policy_checks],
            route_fn=route_to_owner,
            judge_model_alias=judge_model_alias or model_alias,
            judge_prompt=judge_prompt,
            judge_system_prompt=STAGE_SYSTEM_PROMPT,
            verdict_fn=verdict,
            max_iterations=6,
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
