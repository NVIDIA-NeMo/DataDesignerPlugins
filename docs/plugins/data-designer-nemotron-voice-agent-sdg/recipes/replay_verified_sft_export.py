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
"""Replay-Verified SFT Export Recipe: Admitted Conversations to SFT JSONL

Turn the admitted conversations of ``simulated_conversation_trajectories.py``
(a made-up online retailer's help desk) into supervised fine-tuning data. Nothing
is exported on trust:

1. Seed: that recipe's dataset (its Parquet files).
2. ``export_check`` (a model-free ``simulated-conversation`` step): the row must be
   admitted, and a fresh replay must reproduce every recorded tool result and the
   final database from the initial one with this file's own copy of the tools. A
   record edited after admission fails here.
3. ``sft_record`` (model-free): the public conversation as an SFT record; private
   fields and reasoning are left out (an allowlist, not a blocklist), and a
   reasoning marker in visible text refuses the record.

``write_sft_dataset`` then writes ``sft_dataset.jsonl`` (one record per line) and
``manifest.json``. Each record has the trajectory exporter's SFT schema:

    {"scenario_id": str,
     "messages": [{"role": "system" | "user" | "assistant" | "tool", "content": str,
                   "tool_calls": [{"id", "type": "function", "function": {"name", "arguments": JSON text}}],  # assistant
                   "tool_call_id": str}],                                                                  # tool
     "tools": [OpenAI tool schemas offered to the agent],
     "metadata": {"reasoning_included": false, "target_reasoning_mode": "off"}}

The first message is the agent's system prompt.

Hand-off to SFT training. Each line is one OpenAI chat-format conversation, so any
chat SFT trainer that accepts messages plus tool schemas can read it. A typical
hand-off tokenizes with assistant-only target masks (checking roles, tool-call
pairing and the absence of reasoning), splits by ``scenario_id`` so held-out
scenarios never leak into training, then trains and evaluates on the held-out split.

``scenario_id`` is the key to group and split by, so keep it unique per scenario.

Prerequisites:
    - A dataset from simulated_conversation_trajectories.py.
    - The data-designer-nemotron-voice-agent-sdg plugin installed (pip install data-designer-nemotron-voice-agent-sdg).
    - No model or API key: every step is model-free.

Run:
    uv run replay_verified_sft_export.py --trajectories ARTIFACTS/.../parquet-files --output-dir sft_out

    # For help message and available options
    uv run replay_verified_sft_export.py --help
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import data_designer.config as dd
import pandas as pd
from data_designer.interface import DataDesigner, DatasetCreationResults

from data_designer_nemotron_voice_agent_sdg.config import SimulatedConversationColumnConfig

METADATA = {"reasoning_included": False, "target_reasoning_mode": "off"}
REASONING_MARKERS = ("<think", "</think", "<analysis", "<|channel|>analysis")


# --- the help desk tools: the same deterministic functions the conversations ran -------------------


def execute_tool(name: str, arguments: dict, state: dict) -> tuple[dict, dict]:
    """The six tools over the JSON database; returns (result, new state)."""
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


def public_messages(messages: list[dict]) -> list[dict]:
    """Allowlist the training fields of each message; refuse reasoning in visible text."""
    result = []
    for message in messages:
        role = message.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"invalid conversation role {role!r}")
        content = message.get("content") or ""
        if not isinstance(content, str):
            raise ValueError("text conversations only")
        if any(marker in content.lower() for marker in REASONING_MARKERS):
            raise ValueError("reasoning marker in visible conversation")
        item = {"role": role, "content": content}
        if role == "assistant" and message.get("tool_calls"):
            item["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["function"]["name"], "arguments": call["function"]["arguments"]},
                }
                for call in message["tool_calls"]
            ]
        if role == "tool":
            item["tool_call_id"] = message["tool_call_id"]
        result.append(item)
    return result


# --- model-free steps: async fn(row, roles, params) -> value -----------------------------------------


async def check_for_export(row: dict, roles: dict, params: dict) -> dict:
    """Admitted, and a fresh replay reproduces every recorded tool result and the final database."""
    errors = []
    if not (row.get("admission") or {}).get("admitted"):
        errors.append("not admitted")
    conversation, state = row["conversation"], copy.deepcopy(row["database"])
    recorded = {m["tool_call_id"]: m["content"] for m in conversation["messages"] if m["role"] == "tool"}
    for message in conversation["messages"]:
        for call in message.get("tool_calls") or []:
            result, state = execute_tool(
                call["function"]["name"], json.loads(call["function"]["arguments"] or "{}"), state
            )
            if json.loads(recorded.get(call["id"], "null")) != result:
                errors.append(f"replay: {call['function']['name']} ({call['id']}) returned a different result")
    if state != conversation["final_state"]:
        errors.append("replay: the final database differs")
    return {"exportable": not errors, "errors": errors}


async def build_sft_record(row: dict, roles: dict, params: dict) -> dict | None:
    if not row["export_check"]["exportable"]:
        return None
    messages = row["conversation"]["messages"]
    if not messages or messages[0]["role"] != "system":
        raise ValueError("the conversation must start with the agent's system prompt")
    return {
        "scenario_id": row["scenario_id"],
        "messages": public_messages(messages),
        "tools": row["agent_tools"],
        "metadata": dict(METADATA),
    }


def trajectories_path(path: str | Path) -> str:
    """A Parquet file, or a directory of them (a Data Designer dataset folder)."""
    path = Path(path)
    return str(path / "*.parquet") if path.is_dir() else str(path)


def build_config(
    model_alias: str | None = None, trajectories: str | Path = "trajectories"
) -> dd.DataDesignerConfigBuilder:
    """``model_alias`` keeps the recipe signature; every step here is model-free."""
    config_builder = dd.DataDesignerConfigBuilder()
    config_builder.with_seed_dataset(
        dd.LocalFileSeedSource(path=trajectories_path(trajectories)), sampling_strategy=dd.SamplingStrategy.ORDERED
    )
    config_builder.add_column(
        SimulatedConversationColumnConfig(
            name="export_check",
            runner=check_for_export,
            store_as_json=True,
            depends_on=["admission", "conversation", "database"],
        )
    )
    config_builder.add_column(
        SimulatedConversationColumnConfig(
            name="sft_record",
            runner=build_sft_record,
            store_as_json=True,
            depends_on=["export_check", "conversation", "scenario_id", "agent_tools"],
        )
    )
    return config_builder


def write_sft_dataset(dataset: pd.DataFrame, output_dir: Path | str) -> dict:
    """Write ``sft_dataset.jsonl`` and ``manifest.json`` from the exportable rows; returns the manifest."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # A row that is not exportable holds no record (null).
    records = [json.loads(value) if isinstance(value, str) else value for value in dataset["sft_record"]]
    records = [record for record in records if isinstance(record, dict)]
    path = output_dir / "sft_dataset.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest = {
        "records": len(records),
        "skipped": len(dataset) - len(records),
        "reasoning_in_sft": False,
        "sft_dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "scenario_ids": [record["scenario_id"] for record in records],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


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
    parser.add_argument(
        "--trajectories", type=str, required=True, help="the trajectories dataset: a Parquet file or a folder of them"
    )
    parser.add_argument("--output-dir", type=str, default="sft_export")
    parser.add_argument("--model-alias", type=str, default=None, help="unused: this recipe makes no model calls")
    parser.add_argument("--num-records", type=int, default=None, help="default: every trajectory")
    parser.add_argument("--artifact-path", type=str, default=None)
    args = parser.parse_args()

    num_records = args.num_records or len(pd.read_parquet(Path(args.trajectories)))
    config_builder = build_config(model_alias=args.model_alias, trajectories=args.trajectories)
    results = create_dataset(config_builder, num_records=num_records, artifact_path=args.artifact_path)

    manifest = write_sft_dataset(results.load_dataset(), args.output_dir)
    print(
        f"Wrote {manifest['records']} SFT records ({manifest['skipped']} skipped) to {args.output_dir}/sft_dataset.jsonl"
    )
