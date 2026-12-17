# Recipes

Runnable Data Designer recipes for the `data-designer-nemotron-voice-agent-sdg` columns. Each recipe
is one self-contained Python file in Data Designer's recipe format: a PEP 723
header (`uv run` installs its dependencies), a `build_config(model_alias, ...)`
that returns the `DataDesignerConfigBuilder`, a `create_dataset(...)`, and a
command line for the model alias, the number of records and the output path.

All recipes use the same made-up domain: the customer support desk of a
fictional online retailer, with customers and accounts, orders, support tickets
and a short policy (verify identity before account changes or order details;
refunds only within a 30-day window and up to a limit; escalate out-of-policy
requests to a human; never share another customer's data). The domain's policy,
tools, seed data and checks are written inline in each recipe, as plain Python
functions, so each file runs on its own and each rule can be read and tested.

```bash
uv run validated_scenario_generation.py --model-alias openai-text --num-records 5
uv run validated_scenario_generation.py --help
```

Every recipe runs end to end offline in the plugin's tests
(`tests/test_recipes.py`): `DataDesigner.create` against the in-process
`StubEndpoint` with scripted model replies.

## Scenario generation

| Recipe | What it shows | Columns |
| --- | --- | --- |
| [Validated scenario generation](validated_scenario_generation.py) | Test scenarios that must satisfy code-checked policy rules: validators feed errors back to the model, a validator stamps fields the model must not own, then a rubric judge critiques and a rewrite must pass the same validators | `repair-until-valid`, `critique-and-rewrite` (`Score` rubrics) |
| [Staged scenarios](staged_scenarios.py) | Multi-step generation (account, then caller): each stage retries on its own errors, and a failed policy check or a judge critique is routed back to the stage that owns the fault; redoing the account restarts the caller | `staged-repair` (`route_fn`, judge `route`) |

## Quality loops

| Recipe | What it shows | Columns |
| --- | --- | --- |
| [Critique and rewrite](critique_and_rewrite.py) | Spoken agent replies checked by rules (voice format, no refund outside policy, no other customer's data), then a JSON-verdict judge; repairs and rewrites share one attempt budget per row | `repair-until-valid`, `critique-and-rewrite` (`verdict_fn`, `budget_from`) |

## Conversations and training data

| Recipe | What it shows | Columns |
| --- | --- | --- |
| [Simulated conversation trajectories](simulated_conversation_trajectories.py) | An agent with six deterministic tools over an in-memory JSON database talks to a user simulator; a model-free replay re-runs every tool call and applies the help desk rules; a judge reviews; a model-free admission step keeps the clean conversations | `simulated-conversation` (`basic_conversation` runner, model-free steps), `llm-judge` |
| [Replay-verified SFT export](replay_verified_sft_export.py) | Takes the admitted conversations, replays them again, and writes SFT JSONL (`scenario_id`, `messages`, `tools`, `metadata`) plus a manifest; documents the hand-off to an SFT training recipe | `simulated-conversation` (model-free), local Parquet seed |

The last two chain: the trajectories recipe's dataset folder is the export
recipe's `--trajectories` input.

```bash
uv run simulated_conversation_trajectories.py --artifact-path artifacts
uv run replay_verified_sft_export.py --trajectories artifacts/<dataset>/parquet-files --output-dir sft_out
```

## Prerequisites

- `OPENAI_API_KEY` for OpenAI provider model aliases (the default alias is
  `openai-text`), or `NVIDIA_API_KEY` for NVIDIA provider aliases.
- The replay-verified SFT export makes no model calls and needs no key.
