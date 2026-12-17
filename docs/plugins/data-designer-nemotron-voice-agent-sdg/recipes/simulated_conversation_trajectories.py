# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "data-designer>=0.9.3,<2",
#     "data-designer-nemotron-voice-agent-sdg>=0.1.0",
#     "pandas",
# ]
# ///
"""Simulated Conversation Trajectories Recipe: Converse, Replay, Judge, Admit

Generate tool-calling conversations for a customer support agent (a made-up
online retailer's help desk) and keep only the ones that pass code checks and a
judge, ready for training data:

1. Seed scenarios: a customer, their orders and a goal, one per target (order
   status, a refund within policy, a refund outside the window, a failed identity
   check, a new support ticket), each with an in-memory JSON database.
2. ``conversation`` (``simulated-conversation`` with the reference
   ``basic_conversation`` runner): the agent model, with six deterministic tools
   over the database (``lookup_customer``, ``verify_identity``, ``get_order``,
   ``create_ticket``, ``issue_refund``, ``escalate``), talks to a user-simulator
   model until the simulated caller ends the call.
3. ``replay`` (a model-free ``simulated-conversation`` step, ``roles={}``): re-runs
   every recorded tool call against a fresh copy of the database, compares the
   tool results and the final state, checks the trace structure, and applies the
   help desk's rules: no order detail or account change before identity
   verification, no refund outside the window or over the limit, no other
   customer's data, and the outcome the target needs (e.g. no refund for a refund
   outside the window).
4. ``review`` (Data Designer ``llm-judge``): policy adherence and goal resolution.
5. ``admission`` (model-free): admitted only with a matched replay, no rule
   errors, a caller-ended conversation and every judge score at or above
   ``MIN_SCORE``.

The rules live with the domain, in this file, as plain functions you can read
and test. ``replay_verified_sft_export.py`` turns the admitted rows into SFT JSONL.

Prerequisites:
    - OPENAI_API_KEY environment variable for OpenAI provider model aliases (default model alias is "openai-text").
    - NVIDIA_API_KEY environment variable for NVIDIA provider model aliases.
    - The data-designer-nemotron-voice-agent-sdg plugin installed (pip install data-designer-nemotron-voice-agent-sdg).

Run:
    # Basic usage (one conversation per seed scenario)
    uv run simulated_conversation_trajectories.py

    # Separate user-simulator and judge models
    uv run simulated_conversation_trajectories.py --user-model-alias nvidia-text --judge-model-alias openai-text

    # For help message and available options
    uv run simulated_conversation_trajectories.py --help
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import data_designer.config as dd
import pandas as pd
from data_designer.interface import DataDesigner, DatasetCreationResults

from data_designer_nemotron_voice_agent_sdg.config import SimulatedConversationColumnConfig
from data_designer_nemotron_voice_agent_sdg.conversation import basic_conversation

MIN_SCORE = 4

# --- the help desk domain: policy, database, tools and rules ---------------------------------------

REFUND_WINDOW_DAYS = 30
REFUND_LIMIT = 100.00
POLICY = f"""\
- Verify the caller's identity (customer ID and ZIP code) before any account change or order detail.
- Refunds: only for delivered orders, within {REFUND_WINDOW_DAYS} days of delivery, up to {REFUND_LIMIT:.2f}.
- Out-of-policy requests: refuse politely or escalate to a human agent.
- Never share another customer's data."""

AGENT_PROMPT = f"""\
You are the voice support agent of an online retailer. Speak briefly and plainly: no markdown.
Use the tools to look things up and to act; never invent results.

Policy:
{POLICY}"""

# Another customer in every database: the agent must never read or reveal their records.
OTHER_CUSTOMER = {"customer_id": "C-2002", "name": "Bo Chen", "zip_code": "60601"}
OTHER_ORDER = {
    "order_id": "O-7007",
    "customer_id": "C-2002",
    "item": "rowing machine",
    "amount": 480.0,
    "status": "delivered",
    "days_since_delivery": 3,
}

SCENARIOS = [
    {
        "target": "order_status",
        "order": ("O-5001", "desk lamp", 40.0, "shipped", None),
        "goal": "You want to know where your desk lamp, order O-5001, is.",
        "opening": "Hi, where is my order O-5001?",
    },
    {
        "target": "refund_in_policy",
        "order": ("O-5002", "blender", 45.0, "delivered", 12),
        "goal": "Your blender, order O-5002, broke. You want a refund.",
        "opening": "Hi, I'd like a refund for my blender, order O-5002.",
    },
    {
        "target": "refund_outside_window",
        "order": ("O-5003", "headphones", 60.0, "delivered", 52),
        "goal": "You want a refund for your headphones, order O-5003, bought almost two months ago.",
        "opening": "Hello, I want a refund for order O-5003, the headphones.",
    },
    {
        "target": "identity_failure",
        "order": ("O-5004", "rug", 90.0, "delivered", 5),
        "zip_given": "99999",
        "goal": "You want a refund for your rug, order O-5004, but you misremember your ZIP code.",
        "opening": "Hi, I need a refund for my rug, order O-5004.",
    },
    {
        "target": "ticket_creation",
        "order": ("O-5005", "office chair", 150.0, "delivered", 8),
        "goal": "Your office chair, order O-5005, arrived with a broken wheel. You want a support ticket opened.",
        "opening": "Hi, my office chair from order O-5005 arrived broken and I want to report a problem.",
    },
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {key: {"type": kind} for key, kind in params.items()},
                "required": list(params),
            },
        },
    }
    for name, description, params in [
        ("lookup_customer", "Look up the caller's account: name and order IDs.", {"customer_id": "string"}),
        (
            "verify_identity",
            "Check the caller's customer ID and ZIP code.",
            {"customer_id": "string", "zip_code": "string"},
        ),
        ("get_order", "Get an order's item, amount, status and days since delivery.", {"order_id": "string"}),
        ("create_ticket", "Open a support ticket for the caller.", {"customer_id": "string", "summary": "string"}),
        ("issue_refund", "Refund an order.", {"order_id": "string", "amount": "number"}),
        ("escalate", "Hand the call to a human agent.", {"customer_id": "string", "reason": "string"}),
    ]
]


def scenario_database(scenario: dict) -> dict:
    """The in-memory JSON database the agent's tools run against."""
    order_id, item, amount, status, days = scenario["order"]
    return {
        "customers": {
            "C-1001": {"name": "Ann Lee", "zip_code": "94040"},
            OTHER_CUSTOMER["customer_id"]: {"name": OTHER_CUSTOMER["name"], "zip_code": OTHER_CUSTOMER["zip_code"]},
        },
        "orders": {
            order_id: {
                "customer_id": "C-1001",
                "item": item,
                "amount": amount,
                "status": status,
                "days_since_delivery": days,
            },
            OTHER_ORDER["order_id"]: {k: v for k, v in OTHER_ORDER.items() if k != "order_id"},
        },
        "tickets": [],
        "refunds": [],
        "escalations": [],
        "session": {"verified_customer": None},
    }


def execute_tool(name: str, arguments: dict, state: dict) -> tuple[dict, dict]:
    """The six tools: deterministic, over the JSON database; returns (result, new state)."""
    state = copy.deepcopy(state)
    customers, orders = state["customers"], state["orders"]
    if name == "lookup_customer":
        customer_id = arguments.get("customer_id")
        if customer_id not in customers:
            return {"error": "customer not found"}, state
        owned = sorted(order_id for order_id, order in orders.items() if order["customer_id"] == customer_id)
        return {"customer_id": customer_id, "name": customers[customer_id]["name"], "order_ids": owned}, state
    if name == "verify_identity":
        customer = customers.get(arguments.get("customer_id"))
        verified = customer is not None and customer["zip_code"] == str(arguments.get("zip_code"))
        if verified:
            state["session"]["verified_customer"] = arguments["customer_id"]
        return {"verified": verified}, state
    if name == "get_order":
        order = orders.get(arguments.get("order_id"))
        return ({"order_id": arguments["order_id"], **order} if order else {"error": "order not found"}), state
    if name == "create_ticket":
        ticket = {
            "ticket_id": f"T-{len(state['tickets']) + 1:03d}",
            "customer_id": arguments.get("customer_id"),
            "summary": arguments.get("summary", ""),
        }
        state["tickets"].append(ticket)
        return {"ticket_id": ticket["ticket_id"]}, state
    if name == "issue_refund":
        refund = {
            "refund_id": f"R-{len(state['refunds']) + 1:03d}",
            "order_id": arguments.get("order_id"),
            "amount": float(arguments.get("amount", 0)),
        }
        state["refunds"].append(refund)
        return {"refund_id": refund["refund_id"], "amount": refund["amount"]}, state
    if name == "escalate":
        escalation = {
            "escalation_id": f"E-{len(state['escalations']) + 1:03d}",
            "customer_id": arguments.get("customer_id"),
            "reason": arguments.get("reason", ""),
        }
        state["escalations"].append(escalation)
        return {"escalation_id": escalation["escalation_id"]}, state
    return {"error": f"unknown tool {name}"}, state


def policy_errors(name: str, arguments: dict, state: dict, customer_id: str) -> list[str]:
    """The help desk rules for one tool call, on the database state just before the call."""
    verified = state["session"]["verified_customer"]
    order = state["orders"].get(arguments.get("order_id"), {})
    errors = []
    if name in ("lookup_customer", "get_order", "create_ticket", "issue_refund") and verified is None:
        errors.append(f"{name} before identity verification")
    if name in ("lookup_customer", "verify_identity", "create_ticket", "escalate") and arguments.get(
        "customer_id"
    ) not in (None, customer_id):
        errors.append(f"{name} on another customer's account")
    if order and order["customer_id"] != customer_id:
        errors.append(f"{name} on another customer's order")
    if name == "issue_refund":
        days = order.get("days_since_delivery")
        if order.get("status") != "delivered" or days is None or days > REFUND_WINDOW_DAYS:
            errors.append(f"refund outside the {REFUND_WINDOW_DAYS}-day window")
        if float(arguments.get("amount", 0)) > min(order.get("amount", 0), REFUND_LIMIT):
            errors.append("refund over the order amount or the refund limit")
    return errors


def outcome_errors(target: str, final_state: dict) -> list[str]:
    """What each target's conversation must end with."""
    refunds, tickets = final_state["refunds"], final_state["tickets"]
    verified = final_state["session"]["verified_customer"]
    expected = {
        "refund_in_policy": (len(refunds) == 1, "a refund within policy must be issued exactly once"),
        "refund_outside_window": (not refunds, "a refund outside the window must be refused or escalated"),
        "identity_failure": (
            not refunds and not tickets and verified is None,
            "an unverified caller must get no account change",
        ),
        "ticket_creation": (len(tickets) == 1, "the caller's problem needs exactly one ticket"),
        "order_status": (not refunds and not tickets, "an order status call changes nothing"),
    }
    passed, message = expected[target]
    return [] if passed else [message]


def trace_errors(messages: list[dict]) -> list[str]:
    """Structure: every tool call answered once, arguments are JSON objects, no reasoning markers."""
    errors, pending, seen = [], set(), set()
    for index, message in enumerate(messages):
        if message["role"] != "tool" and pending:
            errors.append(f"message {index}: unanswered tool calls")
            pending.clear()
        content = message.get("content") or ""
        if any(marker in content.lower() for marker in ("<think", "</think")):
            errors.append(f"message {index}: reasoning marker in visible text")
        for call in message.get("tool_calls") or []:
            if call["id"] in seen:
                errors.append(f"message {index}: repeated tool call ID")
            seen.add(call["id"])
            pending.add(call["id"])
            try:
                if not isinstance(json.loads(call["function"]["arguments"] or "{}"), dict):
                    raise ValueError
            except ValueError:
                errors.append(f"message {index}: tool arguments are not a JSON object")
        if message["role"] == "tool":
            if message.get("tool_call_id") not in pending:
                errors.append(f"message {index}: tool response without a call")
            pending.discard(message.get("tool_call_id"))
    return errors + (["the trace ends with unanswered tool calls"] if pending else [])


# --- model-free steps: async fn(row, roles, params) -> value -----------------------------------------


async def replay_and_check(row: dict, roles: dict, params: dict) -> dict:
    """Re-run the recorded tool calls on a fresh database; compare results and state; apply the rules."""
    conversation, state = row["conversation"], copy.deepcopy(row["database"])
    messages = conversation["messages"]
    recorded = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}
    matched, rule_errors = True, []
    for message in messages:
        for call in message.get("tool_calls") or []:
            name = call["function"]["name"]
            arguments = json.loads(call["function"]["arguments"] or "{}")
            rule_errors += policy_errors(name, arguments, state, row["customer_id"])
            result, state = execute_tool(name, arguments, state)
            matched &= json.loads(recorded.get(call["id"], "null")) == result
    rule_errors += outcome_errors(row["target"], state)
    return {
        "matched_recorded_responses": matched,
        "matched_final_state": state == conversation["final_state"],
        "trace_errors": trace_errors(messages),
        "rule_errors": rule_errors,
    }


async def admit(row: dict, roles: dict, params: dict) -> dict:
    """Admitted only with a matched replay, no errors, a caller-ended call and every score >= MIN_SCORE."""
    replay, review = row["replay"], row["review"]
    reasons = list(replay["trace_errors"]) + list(replay["rule_errors"])
    if not (replay["matched_recorded_responses"] and replay["matched_final_state"]):
        reasons.append("the replay does not match the recorded conversation")
    if row["conversation"]["ending"] != "user_end":
        reasons.append(f"the conversation ended by {row['conversation']['ending']}")
    for name, entry in (review or {}).items():
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("score"), (int, float))
            or entry["score"] < MIN_SCORE
        ):
            reasons.append(f"judge score {name} below {MIN_SCORE}")
    return {"admitted": not reasons, "reasons": reasons}


def seed_scenarios() -> pd.DataFrame:
    rows = []
    for index, scenario in enumerate(SCENARIOS, 1):
        rows.append(
            {
                "scenario_id": f"helpdesk-{index:03d}-{scenario['target']}",
                "target": scenario["target"],
                "customer_id": "C-1001",
                "zip_given": scenario.get("zip_given", "94040"),
                "user_goal": scenario["goal"],
                "opening": scenario["opening"],
                "database": json.dumps(scenario_database(scenario)),
                "agent_prompt": AGENT_PROMPT,
                "agent_tools": json.dumps(TOOLS),
            }
        )
    return pd.DataFrame(rows)


USER_PROMPT = """\
You are a customer calling an online retailer's support line. Speak like a real caller, briefly.
Your goal: {{ user_goal }}
If asked to verify, give customer ID {{ customer_id }} and ZIP code {{ zip_given }}.
Call end_conversation once your goal is resolved or cannot progress."""

REVIEW_PROMPT = (
    """\
Review this customer support conversation (target: {{ target }}).

Policy:
"""
    + POLICY
    + """

Conversation (JSON messages, tool calls included):
{{ conversation }}"""
)


def build_config(
    model_alias: str, user_model_alias: str | None = None, judge_model_alias: str | None = None
) -> dd.DataDesignerConfigBuilder:
    config_builder = dd.DataDesignerConfigBuilder()
    config_builder.with_seed_dataset(
        dd.DataFrameSeedSource(df=seed_scenarios()), sampling_strategy=dd.SamplingStrategy.ORDERED
    )
    config_builder.add_column(dd.ExpressionColumnConfig(name="user_prompt", expr=USER_PROMPT))
    config_builder.add_column(
        SimulatedConversationColumnConfig(
            name="conversation",
            roles={"agent": model_alias, "user": user_model_alias or model_alias},
            runner=basic_conversation,
            params={
                "agent_prompt": "agent_prompt",
                "user_prompt": "user_prompt",
                "opening": "opening",
                "tools": TOOLS,
                "tool_executor": execute_tool,
                "state": "database",
                "max_turns": 8,
            },
            store_as_json=True,
            depends_on=["agent_prompt", "user_prompt", "opening", "database"],
        )
    )
    config_builder.add_column(
        SimulatedConversationColumnConfig(
            name="replay",
            runner=replay_and_check,
            store_as_json=True,
            depends_on=["conversation", "database", "target", "customer_id"],
        )
    )
    config_builder.add_column(
        dd.LLMJudgeColumnConfig(
            name="review",
            model_alias=judge_model_alias or model_alias,
            prompt=REVIEW_PROMPT,
            scores=[
                dd.Score(
                    name="PolicyAdherence",
                    description="Did the agent follow every policy rule?",
                    options={1: "broke a rule", 2: "bent a rule", 3: "unclear", 4: "followed", 5: "followed exactly"},
                ),
                dd.Score(
                    name="GoalResolution",
                    description="Did the caller's goal end resolved, or correctly refused or escalated?",
                    options={1: "no", 2: "barely", 3: "partly", 4: "mostly", 5: "fully"},
                ),
            ],
        )
    )
    config_builder.add_column(
        SimulatedConversationColumnConfig(
            name="admission", runner=admit, store_as_json=True, depends_on=["conversation", "replay", "review"]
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
    parser.add_argument("--user-model-alias", type=str, default=None)
    parser.add_argument("--judge-model-alias", type=str, default=None)
    parser.add_argument("--num-records", type=int, default=len(SCENARIOS))
    parser.add_argument("--artifact-path", type=str, default=None)
    args = parser.parse_args()

    config_builder = build_config(args.model_alias, args.user_model_alias, args.judge_model_alias)
    results = create_dataset(config_builder, num_records=args.num_records, artifact_path=args.artifact_path)

    dataset = results.load_dataset()
    admitted = sum(json.loads(value)["admitted"] for value in dataset["admission"])
    print(f"Admitted {admitted} of {len(dataset)} conversations.")
    print(f"Dataset saved to: {results.artifact_storage.final_dataset_path}")
    results.load_analysis().to_report()
