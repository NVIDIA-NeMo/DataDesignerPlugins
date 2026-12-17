# data-designer-nemotron-voice-agent-sdg

Column generators for validated generation in Data Designer, and a processor
that flags or drops duplicates and held-out leakage. See the
[README](../README.md) for a quick example and the runnable recipes.

## Installation

```bash
uv add data-designer data-designer-nemotron-voice-agent-sdg
```

Requires Python 3.10+ and `data-designer>=0.9.3,<2`. Installing registers four
column types and one processor under the `data_designer.plugins` entry point.

## `repair-until-valid`

`RepairUntilValidColumnConfig` generates one candidate per row and loops until the
candidate passes your validators or `max_attempts` is spent.

| field | meaning |
| --- | --- |
| `model_alias`, `repair_model_alias` | the generating model; optionally another model for repair attempts (reprompt mode) |
| `prompt`, `system_prompt` | Jinja2 templates over the row, rendered by Data Designer's secure renderer |
| `output_format` | optional JSON schema / Pydantic model: adds Data Designer's structured-output instructions and schema check |
| `parser` | callable / import string `str -> candidate` (default: a JSON object, bare or fenced) |
| `validators` | callables / import strings `fn(candidate, row)`, run in order (see below) |
| `short_circuit` | stop at the first failing validator (default) |
| `serialize_validators` | run this column's validators one at a time (validators that are not thread-safe) |
| `max_attempts` | attempts in all, first plus repairs |
| `feedback` | `reprompt` (default): a fresh single-turn request built by `repair_prompt`; `dd_correction`: Data Designer's correction loop (`ModelFacade.generate(max_correction_steps=...)`), errors returned as a user turn |
| `repair_prompt` | Jinja2 template or `callable(context) -> str`; context: row columns plus `prompt`, `errors`, `previous` (last attempt parsed, or None), `candidate` (that attempt after the validators that ran), `last_parsed`, `raw`, `attempt`, `history` |
| `on_failure` | `keep` the last candidate (default) or `null` |
| `store_as_json` | store value and trace as JSON text (Parquet cannot store some JSON shapes, e.g. `{}`) |
| `include_raw`, `include_candidates` | keep each attempt's raw response / candidate in the trace |
| `max_feedback_errors`, `depends_on` | errors passed to the repair prompt; extra required columns for callables |

**Validators.** `fn(candidate, row) -> list[str]` (empty: pass). A validator may
return `(new_candidate, errors)` to complete or normalize the candidate: the new
candidate goes to the next validator and becomes the column value. A validator that
raises fails the attempt with the exception text. Unparsable responses fail with
`unparsable response: ...` (validator `parser`). A validator raises
`StopRepair(errors[, candidate])` for errors this column cannot repair (they belong
to an upstream column): the loop ends, the trace records `stopped`, and no further
attempt is paid for.

**Trace** (`{name}__repair_trace`): `{"valid", "attempts", "rounds": [{"attempt",
"errors", "validator", "raw"}]}`.

**Modes.** `dd_correction` delegates the loop to Data Designer:
`ModelFacade.agenerate(parser=..., max_correction_steps=max_attempts - 1)` with a
parser that runs the validators and raises `ParserException` carrying the rendered
`repair_prompt`. Validators, error text, repair text and trace stay ours, and when
the steps are spent, the exception is caught and the last candidate kept. It is not
the default because:

- the correction is appended to the conversation (`assistant` answer + `user`
  repair turn), so requests cannot equal a single-turn repair prompt;
- the parser is synchronous and runs on the engine's event loop, so slow
  validators stall every other row;
- the model cannot change between attempts.

## `critique-and-rewrite`

`CritiqueAndRewriteColumnConfig` judges the candidate in `target_column`; on a fail,
a rewrite model revises it from the critique; a rewrite must parse and pass
`validators` before it is judged again; at most `max_rewrites` rewrites.

| field | meaning |
| --- | --- |
| `judge_model_alias`, `judge_prompt`, `judge_system_prompt` | the judge; the prompt sees `candidate` (JSON text in templates) and `round` |
| `scores` + `min_score` | Data Designer `Score` rubrics (its judge response models); pass when every score >= `min_score`; critique = failing scores' reasoning |
| `verdict_fn` | instead of rubrics: `fn(judgment, candidate, row) -> {"passed", "critique", "rewrite"}` over a JSON judgment; `rewrite: False` stops without rewriting |
| `model_alias`, `rewrite_prompt`, `rewrite_system_prompt` | the rewrite; context: `candidate`, `critique`, `errors` (the last rewrite's validation errors), `judgment`, `previous`/`raw` (the last rewrite) |
| `parser`, `validators`, `max_rewrites` | as above |
| `budget_from` | an upstream repair-until-valid column whose spent attempts count against `max_rewrites` (one budget for generation, repairs and rewrites) |

A judgment the judge cannot produce validly is recorded (`passed: null`) and the
candidate kept. An invalid rewrite is retried (counting against `max_rewrites`) with
its errors, without re-judging the unchanged candidate.

**Trace** (`{name}__critique_trace`): `{"passed", "rewrites", "rounds": [{"type":
"judge", "passed", "critique", "judgment"} | {"type": "rewrite", "errors",
"validator", "raw"}]}`.

## `staged-repair`

`StagedRepairColumnConfig` generates a candidate in ordered stages within one row,
and can repair *any* stage, including an earlier one, which a DAG of one column
per stage cannot do.

| field | meaning |
| --- | --- |
| `stages` | `StageConfig(name, model_alias, repair_model_alias, prompt, system_prompt, parser, validators, repair_prompt, repair_shows, max_attempts)`; `prompt(context)` sees the row plus `outputs` (earlier stages) |
| `checks` | validators on `{stage: output}`; a `(candidate, errors)` result sets the candidate |
| `judge_model_alias`, `judge_prompt`, `verdict_fn` | optional judge of a checked candidate: `verdict_fn(judgment, candidate, row) -> {"passed", "critique", "route"}` (`route`: the stage the critique goes to; None: the last) |
| `route_fn` | `(candidate, errors, previous_errors, row) -> (stage, feedback)` after failed checks or a critique sent to the last stage |
| `max_iterations` | iterations in all; one iteration calls every stage without an accepted output |

**Loop.**

- Each iteration calls, in order, every stage that has no accepted output.
  - If a stage's call fails its own validators, the iteration ends and that stage
    retries next time with its errors.
  - If every stage is accepted, the `checks` run, then the judge.
- A fault is sent to an earlier stage only while that stage has calls left;
  otherwise it goes to the last stage. The fault comes from `route_fn`, or from
  the judge's `route`.
- Redoing a stage discards its output and the outputs of every later stage. The
  later stages' feedback, previous record and call count are reset.
- `repair_prompt(context)` builds every call of a stage. Its context holds:
  - `prompt` and `errors` (possibly empty);
  - `previous` and `raw`: the stage's last record, which `repair_shows`
    makes the parsed answer or the answer as the validators left it;
  - `has_previous`.
- A route to an unknown stage ends the row with `unsupported_route` in the trace.

**Trace** (`{name}__staged_trace`): `{"valid", "iterations": [{"stages": {stage:
{"errors", "validator", "raw"}}, "errors", "judge", "repair_stage", "status"}]}`.
The column holds the last candidate that reached the checks.

## `simulated-conversation`

`SimulatedConversationColumnConfig(name, roles, runner, params, serialize, store_as_json,
depends_on)` runs one conversation (or any multi-call step) per row.

- **`roles`**: `{role: model_alias}`. The runner gets a
  `data_designer_nemotron_voice_agent_sdg.chat.RoleModel` per role. `await complete(messages, tools,
  **params) -> ChatResult(content, reasoning, tool_calls, finish_reason, usage,
  raw, model)` sends OpenAI-style message dicts (system, user, assistant with
  `tool_calls`, tool) through `ModelFacade.acompletion`, so Data Designer's
  retries, throttling and usage tracking apply.
  - Pass `extra_body` for non-standard fields (`tool_choice`,
    `chat_template_kwargs`).
  - `roles={}` makes a model-free step.
- **`runner`**: `async fn(row, roles, params) -> value`. It owns turn logic,
  stopping rules and tool execution.
  `data_designer_nemotron_voice_agent_sdg.conversation:basic_conversation` is a reference runner:
  - an agent with `tools` and a `tool_executor(name, arguments, state) ->
    (result, state)`;
  - a user simulator with an `end_conversation` tool;
  - `max_turns`.
- **`serialize`**: one row at a time, for runners that are not concurrency-safe.

## `dedup-filter` (processor)

`DedupFilterProcessorConfig` is a `PluginType.PROCESSOR`. It runs at
`process_after_generation`, so it sees the whole dataset across batches. A
post-batch processor sees one batch only, and the async engine refuses a
post-batch row-count change. It flags or drops:

- **exact duplicates**: the normalized values of `fields` repeat;
- **near-duplicates**: one similarity per field, a match when any field reaches
  its threshold;
- **held-out leakage**: the same two checks against a held-out record set;
- **domain checks**: your callables return reasons.

```python
from data_designer_nemotron_voice_agent_sdg.config import DedupFilterProcessorConfig

builder.add_processor(
    DedupFilterProcessorConfig(
        name="dedup",
        fields=["question"],                       # or "column.key.path" into a JSON object column
        near={"threshold": 0.8},                   # token Jaccard; no model needed
        heldout={"path": "heldout.jsonl", "field_map": {"question": "text"}, "id_field": "id"},
        checks=["my_pkg.checks:same_entity_twice"],  # fn(row, context) -> list[str]
        action="flag",                             # or "drop"
        id_column="seed_id",
    )
)
```

| field | meaning |
| --- | --- |
| `fields` | columns, or dotted paths into JSON object columns (JSON text is parsed), that identify a record |
| `normalize` | steps in order, from `nfkc`, `casefold`, `strip_punctuation`, `collapse_whitespace` and `strip` (default: all but `strip_punctuation`) |
| `parse_json` | read JSON object or array text as JSON, so key order does not matter (default on) |
| `exact`, `exact_key` | exact matching (default on). `combined`: all fields together are one identity, like pandas `drop_duplicates(subset=...)`. `per_field`: each field is its own identity, and a repeat of any one matches |
| `near.method` | `token_jaccard` (default; `[a-z0-9]+` word sets), `sequence_ratio` (`difflib`), or `embedding` (cosine over a Data Designer embedding alias, `near.model_alias`) |
| `near.threshold` | in (0, 1]; one number, or a map from each near field to its own threshold. Two values match at or above it (`>=`) |
| `near.fields`, `near.embedding_batch_size` | near fields (default: `fields`); texts per embedding request |
| `heldout.path` / `heldout.loader` | exactly one: a `.jsonl`, `.json` (a list of objects), `.csv` or `.parquet` file, or a callable / `module:attr` called with no arguments that returns records (dicts or a DataFrame) |
| `heldout.field_map`, `heldout.id_field`, `heldout.allow_empty` | processor field to held-out field; the held-out field the trace names; whether an empty set is accepted (by default it fails) |
| `scope` | `dataset`, `heldout` or `both` (default: `both` with `heldout`, else `dataset`) |
| `checks` | callables / import strings `fn(row, context) -> list[str]`; each message flags the row. `context` is `DedupContext(index, kept, heldout)`: the row's position, the rows kept so far, and the held-out records |
| `action` | `flag` (default) keeps every row; `drop` removes flagged rows |
| `id_column` | a column the trace names for a matched row (e.g. a seed id) |
| `on_missing` | `error` (default): a row or held-out record without a field fails the run; `null`: compare the field as null |

**Order.** Rows are visited in order. A row that no check flags joins the kept
pool, and later rows are compared with that pool only. So the first of a group of
duplicates survives, and a flagged row never makes a later row a duplicate. The
held-out checks and the dataset checks all run, so the trace lists every reason.

**Outputs.** Every row gets two columns:

- `{name}__dedup_flagged` (bool);
- `{name}__dedup_trace` (JSON text): `{"flagged", "action": "keep" | "flag" |
  "drop", "checks": [the checks every row went through], "reasons": [{"check":
  "exact" | "near" | "heldout_exact" | "heldout_near" | "custom", "field",
  "match": {"row", "id"} | {"heldout_index", "heldout_id"}, "similarity",
  "threshold", "message"}]}`.

`processors-files/{name}.parquet` holds every decision (`row`, `flagged`,
`dropped`, `trace`) and, for a dropped row, the row itself (`record`, JSON). A run
logs how many rows each check flagged.

**Failing loudly.** The config refuses these:

- an empty or repeated `fields`;
- a threshold outside (0, 1], or per-field thresholds that do not cover the near
  fields;
- `embedding` without `model_alias`, or `model_alias` with another method;
- both `heldout` sources, or neither;
- a `scope` that contradicts `heldout`;
- no check enabled;
- a non-callable hook.

Building the processor fails on these:

- an embedding alias that is not an embedding model (as `embedding-dedup` checks);
- a held-out file that is missing or unreadable;
- an empty held-out set (unless `allow_empty`);
- a held-out record without a field.

Running fails on these:

- a field missing from the dataset;
- a hook that raises or does not return a list of strings.

**Domain rules stay in the domain.** The plugin knows no benchmark. A domain's own
leakage identities, such as hashes of a record's database or goal, or reserved
identifiers, belong in `checks` that the domain's package provides. Those checks
close over the domain's held-out signatures.

**Cost.** Matching is pairwise against the kept pool and the held-out set, so
`O(rows × (kept + held-out))` per near field. The embedding method makes one
request per `embedding_batch_size` texts per near field, for the rows and the
held-out records.

## Message content on the wire

Every column sends text content as a plain string (`"content": "..."`), as an
OpenAI-compatible client does. Data Designer's own `ChatMessage` sends a list of
text parts, which some servers render differently; the plugin wraps its model
calls (`data_designer_nemotron_voice_agent_sdg.chat.plain_text`, `PlainTextMessage`) so a prompt
reaches the model as it would from any OpenAI client. A list of content parts
(e.g. multimodal) is sent unchanged.

## Testing without a model

`data_designer_nemotron_voice_agent_sdg.testing.StubEndpoint(responder, embedder=None)` is an
in-process OpenAI-compatible endpoint. `responder(messages) -> str` answers chat
requests (with `full_request=True` it gets the whole request body: model, messages,
tools, parameters), and the optional `embedder(texts) -> vectors` answers
`/embeddings`.
The stub records the requests (`requests` with content as text, `raw_requests` as
sent, `embedding_requests`), leaving out Data Designer's start-up health check. The package's tests use it through
`DataDesigner.preview`, and run every recipe through `DataDesigner.create`.

## Recipes

Self-contained, runnable recipes on a made-up customer support desk (see the
[catalog](recipes/README.md)):

- [`recipes/validated_scenario_generation.py`](recipes/validated_scenario_generation.py):
  test scenarios with code-checked policy outcomes, then a rubric judge.
- [`recipes/staged_scenarios.py`](recipes/staged_scenarios.py): account, then
  caller, with faults routed back to the stage that owns them.
- [`recipes/critique_and_rewrite.py`](recipes/critique_and_rewrite.py): spoken
  replies checked by rules and a JSON-verdict judge under one attempt budget.
- [`recipes/simulated_conversation_trajectories.py`](recipes/simulated_conversation_trajectories.py):
  an agent with tools and a user simulator, then replay, judge and admission.
- [`recipes/replay_verified_sft_export.py`](recipes/replay_verified_sft_export.py):
  admitted conversations, replayed again, to SFT JSONL.

For the full plugin authoring guide, see the
[main repository docs](https://nvidia-nemo.github.io/DataDesignerPlugins/authoring/).
