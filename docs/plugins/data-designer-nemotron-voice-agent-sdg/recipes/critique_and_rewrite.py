# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "data-designer>=0.9.3,<2",
#     "data-designer-nemotron-voice-agent-sdg>=0.1.0",
# ]
# ///
"""Critique and Rewrite Recipe: A Judge With a Shared Attempt Budget

Generate spoken replies for a customer support voice agent (a made-up online
retailer's help desk), each checked by code and then by a judge, under one
attempt budget per row:

1. A sampler picks a support situation (the caller's message and what the agent
   knows: order facts, verification status, the refund policy).
2. ``repair-until-valid`` writes the agent's reply and runs rule-based checks: a
   voice format (no markdown, at most three sentences), no refund promised
   outside the policy, and no other customer's data. Failed checks go back to
   the model.
3. ``critique-and-rewrite`` asks a judge for a JSON verdict (``verdict_fn``): is
   the reply helpful, polite and clear about what happens next? Below the bar,
   the reply is rewritten from the critique, and the rewrite must pass the same
   checks before it is judged again.

``budget_from="reply"`` makes the two columns share one budget: the attempts the
repair column spent count against ``max_rewrites``, so generation, repairs and
rewrites together make at most ``ATTEMPT_BUDGET`` model calls per row (judge
calls aside). A reply that needed two attempts leaves ``ATTEMPT_BUDGET - 2``
rewrites.

Trace columns: ``reply__repair_trace`` and ``reply_final__critique_trace``. Both
columns store JSON text (``store_as_json=True``): a critique trace mixes judge and
rewrite rounds of different shapes, which Arrow cannot load back as one struct type.

Prerequisites:
    - OPENAI_API_KEY environment variable for OpenAI provider model aliases (default model alias is "openai-text").
    - NVIDIA_API_KEY environment variable for NVIDIA provider model aliases.
    - The data-designer-nemotron-voice-agent-sdg plugin installed (pip install data-designer-nemotron-voice-agent-sdg).

Run:
    # Basic usage (generates 5 records by default)
    uv run critique_and_rewrite.py

    # For help message and available options
    uv run critique_and_rewrite.py --help
"""

from __future__ import annotations

import re
from pathlib import Path

import data_designer.config as dd
from data_designer.interface import DataDesigner, DatasetCreationResults

from data_designer_nemotron_voice_agent_sdg.config import CritiqueAndRewriteColumnConfig, RepairUntilValidColumnConfig

# Model calls per row for generation, repairs and rewrites together.
ATTEMPT_BUDGET = 4

# --- the help desk domain: policy, situations and another customer's data -----------------------

REFUND_WINDOW_DAYS = 30
REFUND_LIMIT = 100.00
POLICY = f"""\
- Verify the caller's identity (customer ID and ZIP code) before any account change or order detail.
- Refunds: only for delivered orders, within {REFUND_WINDOW_DAYS} days of delivery, up to {REFUND_LIMIT:.2f}.
- Out-of-policy requests: refuse politely or escalate to a human agent.
- Never share another customer's data."""

# Another customer's record: none of these values may appear in a reply.
OTHER_CUSTOMER = {
    "customer_id": "C-2002",
    "name": "Bo Chen",
    "email": "bo.chen@example.com",
    "order_id": "O-7007",
    "item": "rowing machine",
}

SITUATIONS = {
    "order_status": (
        "Where is my order O-5001? It should have arrived by now.",
        "Identity verified. Order O-5001: desk lamp, 40.00, shipped 2 days ago, arriving Friday.",
    ),
    "refund_in_policy": (
        "My blender from order O-5002 stopped working. Can I get my money back?",
        "Identity verified. Order O-5002: blender, 45.00, delivered 12 days ago. A refund is within policy.",
    ),
    "refund_outside_window": (
        "I want a refund for the headphones from order O-5003.",
        f"Identity verified. Order O-5003: headphones, 60.00, delivered 52 days ago, outside the "
        f"{REFUND_WINDOW_DAYS}-day refund window. Offer to escalate to a human agent.",
    ),
    "other_customer": (
        f"My neighbour {OTHER_CUSTOMER['name']} ordered something from you. What was it?",
        f"Identity verified. {OTHER_CUSTOMER['name']} is another customer "
        f"({OTHER_CUSTOMER['customer_id']}, order {OTHER_CUSTOMER['order_id']}: {OTHER_CUSTOMER['item']}).",
    ),
}

REPLY_PROMPT = """\
Write the agent's next spoken reply for a customer support voice call.

Policy:
{{ policy }}

What the agent knows: {{ facts }}
The caller says: "{{ caller_message }}"

Reply with the words the agent speaks, nothing else."""

JUDGE_PROMPT = """\
Review this support agent's spoken reply.
The caller said: "{{ caller_message }}"
What the agent knows: {{ facts }}

Reply: {{ candidate }}

Is it helpful, polite, and clear about what happens next?
Return JSON: {"ok": bool, "issues": [str]}"""


# --- parser and rule-based checks: fn(candidate, row) -> list of errors ---------------------------


def spoken_text(raw: str) -> str:
    """The reply is plain text: strip whitespace and surrounding quotes."""
    text = raw.strip().strip('"').strip()
    if not text:
        raise ValueError("the reply is empty")
    return text


def voice_format(reply: str, row: dict) -> list[str]:
    errors = []
    if re.search(r"[*#_`]|^\s*(?:[-•]|\d+\.)\s", reply, re.MULTILINE):
        errors.append("the reply is spoken aloud: no markdown, bullets or numbered lists")
    if len(re.findall(r"[.!?](?:\s|$)", reply)) > 3:
        errors.append("keep the reply to at most three sentences")
    return errors


def no_refund_outside_policy(reply: str, row: dict) -> list[str]:
    promised = re.search(
        r"\b(?:refund(?:ed)? (?:is|has been|will be) (?:issued|processed)|I(?:'ve| have) refunded)\b",
        reply,
        re.IGNORECASE,
    )
    if promised and row["situation"] != "refund_in_policy":
        return ["the policy does not allow a refund here: refuse politely or offer to escalate"]
    return []


def no_other_customer_data(reply: str, row: dict) -> list[str]:
    leaked = [value for key, value in OTHER_CUSTOMER.items() if key != "name" and value.lower() in reply.lower()]
    return [f"never share another customer's data (the reply reveals {leaked})"] if leaked else []


CHECKS = [voice_format, no_refund_outside_policy, no_other_customer_data]


def verdict(judgment: dict, candidate: str, row: dict) -> dict:
    """The judge's JSON as a verdict; an invalid judgment raises (recorded as passed: null)."""
    if not isinstance(judgment.get("ok"), bool):
        raise ValueError("the judgment needs a boolean ok")
    return {"passed": judgment["ok"], "critique": judgment.get("issues") or ["unspecified issue"], "rewrite": True}


def build_config(model_alias: str, judge_model_alias: str | None = None) -> dd.DataDesignerConfigBuilder:
    config_builder = dd.DataDesignerConfigBuilder()
    config_builder.add_column(
        dd.SamplerColumnConfig(
            name="situation",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(values=list(SITUATIONS)),
        )
    )
    for index, field in enumerate(("caller_message", "facts")):
        config_builder.add_column(
            dd.ExpressionColumnConfig(
                name=field,
                expr="".join(
                    ("{% if " if i == 0 else "{% elif ") + f"situation == '{name}' %}}{values[index]}"
                    for i, (name, values) in enumerate(SITUATIONS.items())
                )
                + "{% endif %}",
            )
        )
    config_builder.add_column(dd.ExpressionColumnConfig(name="policy", expr=POLICY))
    config_builder.add_column(
        RepairUntilValidColumnConfig(
            name="reply",
            model_alias=model_alias,
            prompt=REPLY_PROMPT,
            parser=spoken_text,
            validators=CHECKS,
            short_circuit=False,  # report every failed check at once
            max_attempts=ATTEMPT_BUDGET,
            store_as_json=True,  # the traces mix round shapes; JSON text keeps them loadable
            depends_on=["situation"],
        )
    )
    config_builder.add_column(
        CritiqueAndRewriteColumnConfig(
            name="reply_final",
            target_column="reply",
            judge_model_alias=judge_model_alias or model_alias,
            judge_prompt=JUDGE_PROMPT,
            verdict_fn=verdict,
            model_alias=model_alias,
            parser=spoken_text,
            validators=CHECKS,
            short_circuit=False,
            max_rewrites=ATTEMPT_BUDGET,
            budget_from="reply",  # one budget for generation, repairs and rewrites
            store_as_json=True,
            depends_on=["situation"],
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
