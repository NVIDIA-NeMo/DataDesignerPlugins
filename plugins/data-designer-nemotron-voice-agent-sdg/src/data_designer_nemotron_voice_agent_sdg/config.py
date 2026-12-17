# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Column configs (``repair-until-valid``, ``critique-and-rewrite``, ``staged-repair``,
``simulated-conversation``) and the ``dedup-filter`` processor config."""

from __future__ import annotations

from typing import Any, Literal

from data_designer.config.base import ConfigBase, ProcessorConfig, SingleColumnConfig
from data_designer.config.column_configs import Score
from data_designer.config.utils.misc import extract_keywords_from_jinja2_template
from pydantic import BaseModel, Field, field_serializer, field_validator, model_validator
from typing_extensions import Self

from data_designer_nemotron_voice_agent_sdg.callables import callable_name, check_callable_reference, is_import_string

REPAIR_TRACE_POSTFIX = "__repair_trace"
CRITIQUE_TRACE_POSTFIX = "__critique_trace"

# Variables a repair / rewrite / judge template may use besides the row's columns.
REPAIR_CONTEXT_VARIABLES = frozenset(
    {"prompt", "errors", "previous", "candidate", "last_parsed", "raw", "attempt", "history"}
)
CRITIQUE_CONTEXT_VARIABLES = frozenset({"candidate", "critique", "errors", "judgment", "round", "previous", "raw"})

DEFAULT_REPAIR_PROMPT = (
    "{{ prompt }}\n\n"
    "Your previous response failed validation:\n"
    "{% for error in errors %}- {{ error }}\n{% endfor %}"
    "\nPrevious response:\n{{ raw }}\n\n"
    "Return the entire corrected response. Keep what was correct; change only what the errors require."
)
DEFAULT_CORRECTION_MESSAGE = (
    "Your response failed validation:\n"
    "{% for error in errors %}- {{ error }}\n{% endfor %}"
    "\nReturn the entire corrected response. Keep what was correct; change only what the errors require."
)
DEFAULT_REWRITE_PROMPT = (
    "Revise the candidate below so that it addresses every point of the critique.\n\n"
    "Candidate:\n{{ candidate }}\n\n"
    "Critique:\n{% for point in critique %}- {{ point }}\n{% endfor %}"
    "{% if errors %}\nYour previous revision failed validation:\n"
    "{% for error in errors %}- {{ error }}\n{% endfor %}{% endif %}"
    "\nReturn the entire revised candidate in the same format."
)


def _template_columns(template: Any, context: frozenset[str]) -> list[str]:
    if not isinstance(template, str) or is_import_string(template):
        return []
    return sorted(extract_keywords_from_jinja2_template(template) - context)


def _check_template_or_callable(value: Any) -> Any:
    if isinstance(value, str) and not is_import_string(value):
        extract_keywords_from_jinja2_template(value)  # raises on invalid Jinja2
        return value
    return check_callable_reference(value)


class _ValidatedGenerationMixin(BaseModel):
    """Fields shared by both columns: how a model response becomes a valid candidate."""

    parser: Any = Field(
        default=None,
        description="Callable or import string: str -> candidate; raises on an unparsable "
        "response. Default: a JSON object (bare or in one code fence), or the output_format "
        "recipe when output_format is set.",
    )
    validators: list[Any] = Field(
        default_factory=list,
        description="Callables or import strings fn(candidate, row) -> list[str] | "
        "(candidate, list[str]); run in order after parsing.",
    )
    short_circuit: bool = Field(default=True, description="Stop at the first validator that reports errors.")
    serialize_validators: bool = Field(
        default=False,
        description="Run this column's validators one at a time (for validators that are not thread-safe).",
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="Columns the callables read from the row (added to required_columns).",
    )
    store_as_json: bool = Field(
        default=False,
        description="Store the value and the trace as JSON text. Parquet cannot store some JSON "
        "shapes (e.g. an empty object), which otherwise drops the row group in create().",
    )

    @field_validator("parser")
    @classmethod
    def _check_parser(cls, value: Any) -> Any:
        return None if value is None else check_callable_reference(value)

    @field_validator("validators")
    @classmethod
    def _check_validators(cls, value: list[Any]) -> list[Any]:
        return [check_callable_reference(item) for item in value]

    @field_serializer("parser")
    def _serialize_parser(self, value: Any) -> str | None:
        return None if value is None else callable_name(value)

    @field_serializer("validators")
    def _serialize_validators(self, value: list[Any]) -> list[str]:
        return [callable_name(item) for item in value]


class RepairUntilValidColumnConfig(_ValidatedGenerationMixin, SingleColumnConfig):
    """Generate a candidate, validate it, feed the errors back and regenerate until valid.

    Each attempt's response is parsed and run through ``validators``. A failing
    attempt's errors are fed back to the model, up to ``max_attempts`` attempts:

    - ``feedback="reprompt"`` (default): a fresh single-turn request whose prompt is
      ``repair_prompt`` rendered with the base ``prompt``, the ``errors``, the
      ``previous`` parsed candidate (None if unparsable) and its ``raw`` text.
      Validators run in a worker thread.
    - ``feedback="dd_correction"``: Data Designer's own correction loop
      (``ModelFacade.generate(max_correction_steps=...)``): the errors are returned to
      the model as a user turn of the same conversation (the message text is still
      ``repair_prompt``'s). Validators run inside the parser, on the event loop, so
      keep them fast. Requests differ from ``reprompt``'s.

    The column holds the final candidate (the last one when no attempt passes); the
    side-effect column ``{name}__repair_trace`` holds ``{"valid", "attempts",
    "rounds": [{"attempt", "errors", "validator", "raw"}]}``.
    """

    column_type: Literal["repair-until-valid"] = "repair-until-valid"
    model_alias: str = Field(description="Alias of the model that generates (and repairs, by default).")
    repair_model_alias: str | None = Field(
        default=None, description="Alias of the model for repair attempts (reprompt mode only)."
    )
    prompt: str = Field(description="Jinja2 template of the generation prompt.")
    system_prompt: str | None = Field(default=None, description="Jinja2 template of the system prompt.")
    output_format: dict | type[BaseModel] | None = Field(
        default=None,
        description="Optional JSON schema / Pydantic model; when set, Data Designer's "
        "structured-output recipe adds its schema instructions to the prompt and checks the schema.",
    )
    max_attempts: int = Field(default=3, ge=1, description="Attempts in all (the first plus repairs).")
    feedback: Literal["reprompt", "dd_correction"] = "reprompt"
    repair_prompt: Any = Field(
        default=None,
        description="Jinja2 template (row columns plus prompt, errors, previous, candidate (after the "
        "validators that ran), last_parsed, raw, "
        "attempt, history) or a callable(context: dict) -> str giving the next attempt's full prompt "
        "(reprompt) or the correction message (dd_correction). Default: DEFAULT_REPAIR_PROMPT "
        "or DEFAULT_CORRECTION_MESSAGE.",
    )
    max_feedback_errors: int = Field(default=12, ge=1, description="Errors passed to the repair prompt.")
    include_raw: bool = Field(default=True, description="Keep each attempt's raw response in the trace.")
    include_candidates: bool = Field(
        default=False, description="Keep each attempt's candidate (after the validators that ran) in the trace."
    )
    on_failure: Literal["keep", "null"] = Field(
        default="keep",
        description="Column value when no attempt passes: the last candidate, or null.",
    )

    @staticmethod
    def get_column_emoji() -> str:
        return "🔁"

    @field_validator("repair_prompt")
    @classmethod
    def _check_repair_prompt(cls, value: Any) -> Any:
        return None if value is None else _check_template_or_callable(value)

    @field_serializer("repair_prompt")
    def _serialize_repair_prompt(self, value: Any) -> str | None:
        return value if value is None or isinstance(value, str) else callable_name(value)

    @model_validator(mode="after")
    def _repair_model_needs_reprompt(self) -> Self:
        if self.repair_model_alias and self.feedback == "dd_correction":
            raise ValueError("repair_model_alias needs feedback='reprompt' (a correction conversation keeps one model)")
        return self

    @property
    def effective_repair_prompt(self) -> Any:
        if self.repair_prompt is not None:
            return self.repair_prompt
        return DEFAULT_CORRECTION_MESSAGE if self.feedback == "dd_correction" else DEFAULT_REPAIR_PROMPT

    @field_serializer("output_format")
    def _serialize_output_format(self, value: Any) -> Any:
        if isinstance(value, type) and issubclass(value, BaseModel):
            return value.model_json_schema()
        return value

    @property
    def required_columns(self) -> list[str]:
        columns = set(extract_keywords_from_jinja2_template(self.prompt))
        if self.system_prompt:
            columns |= extract_keywords_from_jinja2_template(self.system_prompt)
        columns |= set(_template_columns(self.effective_repair_prompt, REPAIR_CONTEXT_VARIABLES))
        columns |= set(self.depends_on)
        return sorted(columns)

    @property
    def side_effect_columns(self) -> list[str]:
        return [f"{self.name}{REPAIR_TRACE_POSTFIX}"]

    def get_model_aliases(self) -> list[str]:
        return list(dict.fromkeys(a for a in (self.model_alias, self.repair_model_alias) if a))


class CritiqueAndRewriteColumnConfig(_ValidatedGenerationMixin, SingleColumnConfig):
    """Judge a candidate; below the bar, rewrite it from the critique; repeat.

    The judge reads ``target_column`` (``{{ candidate }}`` in ``judge_prompt``) and
    either scores it with Data Designer ``Score`` rubrics (pass: every score at or
    above ``min_score``; critique: the failing scores' reasoning) or returns a JSON
    object mapped by ``verdict_fn(judgment, candidate, row) -> {"passed": bool,
    "critique": list[str], "rewrite": bool}``. On a fail the rewrite model gets
    ``rewrite_prompt`` (candidate, critique and the previous rewrite's validation
    ``errors``); a rewrite must parse and pass ``validators`` before it is judged
    again. At most ``max_rewrites`` rewrites; with ``budget_from`` (an upstream
    repair-until-valid column) the attempts that column spent on the row count
    against the same budget, so generation, repairs and rewrites share one cap.

    The column holds the final candidate (the original if no rewrite was accepted);
    ``{name}__critique_trace`` holds ``{"passed", "rewrites", "rounds"}``.
    """

    column_type: Literal["critique-and-rewrite"] = "critique-and-rewrite"
    target_column: str = Field(description="Column holding the candidate to critique.")
    judge_model_alias: str = Field(description="Alias of the judge model.")
    judge_prompt: Any = Field(
        description="Jinja2 template (row columns plus candidate, round) or callable(context) -> str."
    )
    judge_system_prompt: str | None = None
    scores: list[Score] | None = Field(default=None, description="Rubrics; requires min_score.")
    min_score: float | None = Field(default=None, description="Pass bar for every rubric score.")
    verdict_fn: Any = Field(default=None, description="Callable or import string mapping a JSON judgment to a verdict.")
    model_alias: str = Field(description="Alias of the rewrite model.")
    rewrite_prompt: Any = Field(
        default=DEFAULT_REWRITE_PROMPT,
        description="Jinja2 template (row columns plus candidate, critique, errors, judgment, and "
        "previous / raw: the last rewrite, if any) or callable(context) -> str.",
    )
    rewrite_system_prompt: str | None = None
    max_rewrites: int = Field(default=2, ge=0)
    budget_from: str | None = Field(
        default=None,
        description="A repair-until-valid column whose spent attempts count against max_rewrites.",
    )

    @staticmethod
    def get_column_emoji() -> str:
        return "🧐"

    @field_validator("judge_prompt", "rewrite_prompt")
    @classmethod
    def _check_prompts(cls, value: Any) -> Any:
        return _check_template_or_callable(value)

    @field_validator("verdict_fn")
    @classmethod
    def _check_verdict_fn(cls, value: Any) -> Any:
        return None if value is None else check_callable_reference(value)

    @field_serializer("judge_prompt", "rewrite_prompt", "verdict_fn")
    def _serialize_callables(self, value: Any) -> Any:
        return value if value is None or isinstance(value, str) else callable_name(value)

    @model_validator(mode="after")
    def _one_verdict_source(self) -> Self:
        if (self.scores is None) == (self.verdict_fn is None):
            raise ValueError("set exactly one of scores (with min_score) or verdict_fn")
        if self.scores is not None and self.min_score is None:
            raise ValueError("scores need min_score")
        return self

    @property
    def required_columns(self) -> list[str]:
        columns = {self.target_column, *self.depends_on}
        if self.budget_from:
            columns.add(self.budget_from + REPAIR_TRACE_POSTFIX)
        columns |= set(_template_columns(self.judge_prompt, CRITIQUE_CONTEXT_VARIABLES))
        columns |= set(_template_columns(self.rewrite_prompt, CRITIQUE_CONTEXT_VARIABLES))
        for template in (self.judge_system_prompt, self.rewrite_system_prompt):
            if template:
                columns |= extract_keywords_from_jinja2_template(template)
        return sorted(columns)

    @property
    def side_effect_columns(self) -> list[str]:
        return [f"{self.name}{CRITIQUE_TRACE_POSTFIX}"]

    def get_model_aliases(self) -> list[str]:
        return list(dict.fromkeys([self.judge_model_alias, self.model_alias]))


STAGED_TRACE_POSTFIX = "__staged_trace"


class StageConfig(BaseModel):
    """One stage of a staged-repair column."""

    name: str
    model_alias: str
    repair_model_alias: str | None = Field(default=None, description="Model for calls with feedback.")
    prompt: Any = Field(description="callable(context) -> str; context: the row plus outputs (earlier stages).")
    system_prompt: str | None = Field(default=None, description="Literal system prompt.")
    parser: Any = None
    validators: list[Any] = Field(default_factory=list, description="The stage's checks (validator protocol).")
    repair_prompt: Any = Field(
        default=None,
        description="callable(context) -> str, used on every call: context has prompt, errors (the "
        "stage's feedback, possibly empty), previous (its last output as recorded, or None), raw.",
    )
    repair_shows: Literal["parsed", "checked"] = Field(
        default="parsed",
        description="What the stage's record keeps for its repair prompt: the parsed answer, or the "
        "answer as the validators left it (a completed stage).",
    )
    max_attempts: int = Field(
        default=2, ge=1, description="Calls of this stage (reset when an earlier stage is redone)."
    )

    @field_validator("prompt", "repair_prompt", "parser")
    @classmethod
    def _check_callables(cls, value: Any) -> Any:
        return None if value is None else check_callable_reference(value)

    @field_validator("validators")
    @classmethod
    def _check_validators(cls, value: list[Any]) -> list[Any]:
        return [check_callable_reference(item) for item in value]

    @field_serializer("prompt", "repair_prompt", "parser")
    def _serialize_callables(self, value: Any) -> Any:
        return None if value is None else callable_name(value)

    @field_serializer("validators")
    def _serialize_validators(self, value: list[Any]) -> list[str]:
        return [callable_name(item) for item in value]


class StagedRepairColumnConfig(SingleColumnConfig):
    """Generate a candidate in ordered stages; repair any stage, including an earlier one.

    Each iteration calls every stage that has no accepted output yet, in order. A
    stage whose checks fail ends the iteration and is retried with its errors.
    With all stages accepted, ``checks`` run on ``{stage: output}`` and give the
    candidate; an optional judge may then pass it or send a critique to a stage.
    Failed checks go to ``route_fn``, which names the stage that owns the fault.
    Redoing an earlier stage discards the later stages' outputs and resets their
    feedback and budgets. Calls per stage are capped by its ``max_attempts``;
    iterations by ``max_iterations``.

    The column holds the last candidate that reached the checks (None if none
    did); ``{name}__staged_trace`` holds ``{"valid", "iterations": [{"stages":
    {stage: {"errors", "validator", "raw"}}, "errors", "judge", "repair_stage",
    "status"}]}``.
    """

    column_type: Literal["staged-repair"] = "staged-repair"
    stages: list[StageConfig] = Field(min_length=1)
    checks: list[Any] = Field(
        default_factory=list,
        description="Validators on {stage: output}; a (candidate, errors) result sets the candidate.",
    )
    judge_model_alias: str | None = None
    judge_prompt: Any = Field(default=None, description="callable(context) -> str; context: the row plus candidate.")
    judge_system_prompt: str | None = None
    verdict_fn: Any = Field(
        default=None,
        description="(judgment, candidate, row) -> {'passed', 'critique', 'route'}: route names the "
        "stage the critique goes to (None: the last stage). Raises on an invalid judgment.",
    )
    route_fn: Any = Field(
        default=None,
        description="(candidate, errors, previous_errors, row) -> (stage, feedback) after failed "
        "checks or a critique to the last stage; an earlier stage is redone if its budget allows.",
    )
    max_iterations: int = Field(default=4, ge=1)
    serialize_validators: bool = False
    store_as_json: bool = False
    depends_on: list[str] = Field(default_factory=list)

    @field_validator("checks")
    @classmethod
    def _check_checks(cls, value: list[Any]) -> list[Any]:
        return [check_callable_reference(item) for item in value]

    @field_validator("judge_prompt", "verdict_fn", "route_fn")
    @classmethod
    def _check_fns(cls, value: Any) -> Any:
        return None if value is None else check_callable_reference(value)

    @field_serializer("checks")
    def _serialize_checks(self, value: list[Any]) -> list[str]:
        return [callable_name(item) for item in value]

    @field_serializer("judge_prompt", "verdict_fn", "route_fn")
    def _serialize_fns(self, value: Any) -> Any:
        return None if value is None else callable_name(value)

    @model_validator(mode="after")
    def _judge_needs_its_parts(self) -> Self:
        parts = (self.judge_model_alias, self.judge_prompt, self.verdict_fn)
        if any(parts) and not all(parts):
            raise ValueError("a judge needs judge_model_alias, judge_prompt and verdict_fn")
        if len({stage.name for stage in self.stages}) != len(self.stages):
            raise ValueError("stage names must be unique")
        return self

    @staticmethod
    def get_column_emoji() -> str:
        return "🪜"

    @property
    def required_columns(self) -> list[str]:
        return sorted(set(self.depends_on))

    @property
    def side_effect_columns(self) -> list[str]:
        return [f"{self.name}{STAGED_TRACE_POSTFIX}"]

    def get_model_aliases(self) -> list[str]:
        aliases = [a for stage in self.stages for a in (stage.model_alias, stage.repair_model_alias)]
        aliases.append(self.judge_model_alias)
        return list(dict.fromkeys(alias for alias in aliases if alias))


class SimulatedConversationColumnConfig(SingleColumnConfig):
    """Run a multi-agent conversation (e.g. an agent with tools and a simulated user).

    ``roles`` maps role names to model aliases; the column gives ``runner`` a
    ``RoleModel`` per role (``await complete(messages, tools, **params)`` through
    Data Designer's model clients). ``runner`` (callable or import string) is
    ``async fn(row, roles, params) -> value``: it owns the turn logic, stopping rules
    and tool execution, so a pipeline keeps its own. ``data_designer_nemotron_voice_agent_sdg.conversation:
    basic_conversation`` is a reference runner.
    """

    column_type: Literal["simulated-conversation"] = "simulated-conversation"
    roles: dict[str, str] = Field(
        default_factory=dict, description="Role name -> model alias (none: a model-free step, e.g. checks)."
    )
    runner: Any = Field(description="async fn(row, roles, params) -> value.")
    params: dict[str, Any] = Field(default_factory=dict, description="Passed to the runner as-is.")
    serialize: bool = Field(default=False, description="Run one row at a time (a runner that is not concurrency-safe).")
    store_as_json: bool = False
    depends_on: list[str] = Field(default_factory=list)

    @field_validator("runner")
    @classmethod
    def _check_runner(cls, value: Any) -> Any:
        return check_callable_reference(value)

    @field_serializer("runner")
    def _serialize_runner(self, value: Any) -> str:
        return callable_name(value)

    @field_serializer("params")
    def _serialize_params(self, value: dict[str, Any]) -> dict[str, Any]:
        """Callables in params (e.g. a tool executor) serialize by name, as runner does."""

        def plain(item: Any) -> Any:
            if isinstance(item, dict):
                return {key: plain(inner) for key, inner in item.items()}
            if isinstance(item, (list, tuple)):
                return [plain(inner) for inner in item]
            return callable_name(item) if callable(item) else item

        return plain(value)

    @staticmethod
    def get_column_emoji() -> str:
        return "💬"

    @property
    def required_columns(self) -> list[str]:
        return sorted(set(self.depends_on))

    @property
    def side_effect_columns(self) -> list[str]:
        return []

    def get_model_aliases(self) -> list[str]:
        return list(dict.fromkeys(self.roles.values()))


# --- dedup-filter processor -------------------------------------------------

DEDUP_TRACE_POSTFIX = "__dedup_trace"
DEDUP_FLAG_POSTFIX = "__dedup_flagged"

Normalizer = Literal["nfkc", "casefold", "strip_punctuation", "collapse_whitespace", "strip"]
DEFAULT_NORMALIZE: list[str] = ["nfkc", "casefold", "collapse_whitespace", "strip"]


class NearDuplicateConfig(ConfigBase):
    """When two values are near-duplicates: one similarity per field; a match on any
    field at or above its threshold is a match."""

    method: Literal["token_jaccard", "sequence_ratio", "embedding"] = Field(
        default="token_jaccard",
        description="token_jaccard: Jaccard overlap of the [a-z0-9]+ word sets; sequence_ratio: "
        "difflib ratio of the normalized texts; embedding: cosine of the vectors of a Data "
        "Designer embedding model (model_alias).",
    )
    threshold: float | dict[str, float] = Field(
        description="Similarity at or above which two values match, in (0, 1]: one number, or one per near field."
    )
    fields: list[str] | None = Field(
        default=None, description="Fields compared for similarity (default: the processor's fields)."
    )
    model_alias: str | None = Field(default=None, description="Embedding model alias (method 'embedding' only).")
    embedding_batch_size: int = Field(default=64, ge=1, description="Texts per embedding request.")

    @field_validator("threshold")
    @classmethod
    def _check_threshold(cls, value: float | dict[str, float]) -> float | dict[str, float]:
        if isinstance(value, dict) and not value:
            raise ValueError("a per-field threshold map must not be empty")
        for name, number in value.items() if isinstance(value, dict) else [("threshold", value)]:
            if not 0 < number <= 1:
                raise ValueError(f"near-duplicate threshold {name!r} must be in (0, 1], got {number}")
        return value

    @model_validator(mode="after")
    def _check_method(self) -> Self:
        if self.method == "embedding" and not self.model_alias:
            raise ValueError("near-duplicate method 'embedding' needs model_alias (an embedding model)")
        if self.method != "embedding" and self.model_alias:
            raise ValueError(f"model_alias is used by method 'embedding' only, not {self.method!r}")
        if self.fields is not None and (not self.fields or len(set(self.fields)) != len(self.fields)):
            raise ValueError("near.fields must be non-empty and without repeats")
        return self


class HeldoutConfig(ConfigBase):
    """Records generated rows must not match: a file, or a callable ``module:attr``."""

    path: str | None = Field(
        default=None, description="A .jsonl, .json (a list of objects), .csv or .parquet file of records."
    )
    loader: Any = Field(
        default=None,
        description="Callable or import string 'module:attr' called with no arguments; returns the "
        "records (an iterable of dicts, or a DataFrame).",
    )
    field_map: dict[str, str] = Field(
        default_factory=dict, description="Processor field -> held-out record field (default: the same name)."
    )
    id_field: str | None = Field(default=None, description="Held-out field the trace names for a match.")
    allow_empty: bool = Field(default=False, description="Accept an empty held-out set (otherwise loading fails).")

    @field_validator("loader")
    @classmethod
    def _check_loader(cls, value: Any) -> Any:
        return None if value is None else check_callable_reference(value)

    @field_serializer("loader")
    def _serialize_loader(self, value: Any) -> str | None:
        return None if value is None else callable_name(value)

    @model_validator(mode="after")
    def _check_source(self) -> Self:
        if (self.path is None) == (self.loader is None):
            raise ValueError("heldout needs exactly one of path or loader")
        if self.path is not None and not self.path.lower().endswith((".jsonl", ".json", ".csv", ".parquet")):
            raise ValueError(f"heldout path must be .jsonl, .json, .csv or .parquet, got {self.path!r}")
        return self


class DedupFilterProcessorConfig(ProcessorConfig):
    """Flag or drop exact duplicates, near-duplicates and held-out leakage over the
    whole generated dataset (after generation, so across batches).

    Rows are visited in order: the first of a group of duplicates is kept and the
    later ones match it. A flagged row does not join the kept pool. Checks:
    ``exact`` (the normalized values of ``fields``), ``near`` (a similarity per
    field), ``heldout`` (the same checks against a held-out record set) and
    ``checks`` (callables ``fn(row, context) -> list[str]`` for domain rules). Every
    row gets ``{name}__dedup_trace`` (JSON text: ``flagged``, ``action``,
    ``reasons``) and ``{name}__dedup_flagged``. With ``action='drop'`` the flagged
    rows leave the dataset; every decision, with the dropped rows, is written to
    ``processors-files/{name}.parquet``.
    """

    processor_type: Literal["dedup-filter"] = "dedup-filter"
    fields: list[str] = Field(description="Columns (or 'column.key.path' into JSON objects) that identify a record.")
    normalize: list[Normalizer] = Field(
        default_factory=lambda: list(DEFAULT_NORMALIZE),
        description="Text normalization steps, in order, applied to every compared value.",
    )
    parse_json: bool = Field(
        default=True, description="Read JSON object / array text as JSON (key order then does not matter)."
    )
    exact: bool = Field(default=True, description="Match the normalized values exactly.")
    exact_key: Literal["combined", "per_field"] = Field(
        default="combined",
        description="combined: all fields together are one identity; per_field: each field is "
        "its own identity and a repeat of any one matches.",
    )
    near: NearDuplicateConfig | None = Field(default=None, description="Near-duplicate rule (off by default).")
    heldout: HeldoutConfig | None = Field(default=None, description="Held-out records to check against.")
    scope: Literal["dataset", "heldout", "both"] | None = Field(
        default=None,
        description="What a row is compared against: earlier kept rows, the held-out set, or both "
        "(default: both with heldout, else dataset).",
    )
    checks: list[Any] = Field(
        default_factory=list,
        description="Callables or import strings fn(row, context) -> list[str]: domain checks; "
        "each message flags the row. context: DedupContext(index, kept, heldout).",
    )
    action: Literal["flag", "drop"] = Field(default="flag", description="What happens to a flagged row.")
    id_column: str | None = Field(default=None, description="Column the trace names for a matched row.")
    on_missing: Literal["error", "null"] = Field(
        default="error",
        description="A row or held-out record without a field: fail (default), or compare it as null.",
    )

    @field_validator("fields")
    @classmethod
    def _check_fields(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("fields must name at least one column")
        if len(set(value)) != len(value):
            raise ValueError(f"fields repeat a name: {value}")
        return value

    @field_validator("checks")
    @classmethod
    def _check_checks(cls, value: list[Any]) -> list[Any]:
        return [check_callable_reference(item) for item in value]

    @field_serializer("checks")
    def _serialize_checks(self, value: list[Any]) -> list[str]:
        return [callable_name(item) for item in value]

    @model_validator(mode="after")
    def _check_combination(self) -> Self:
        if self.scope is None:
            self.scope = "both" if self.heldout is not None else "dataset"
        if self.scope in ("heldout", "both") and self.heldout is None:
            raise ValueError(f"scope {self.scope!r} needs a heldout source")
        if self.scope == "dataset" and self.heldout is not None:
            raise ValueError("a heldout source is set but scope is 'dataset': use 'heldout' or 'both'")
        if not (self.exact or self.near or self.checks):
            raise ValueError("no check is enabled: set exact, near or checks")
        if self.near is not None:
            unknown = [field for field in self.near_fields if field not in self.fields]
            if unknown:
                raise ValueError(f"near.fields {unknown} are not in fields {self.fields}")
            threshold = self.near.threshold
            if isinstance(threshold, dict) and set(threshold) != set(self.near_fields):
                raise ValueError(
                    f"per-field thresholds must cover exactly the near fields {self.near_fields}, "
                    f"got {sorted(threshold)}"
                )
        if self.heldout is not None:
            unknown = [field for field in self.heldout.field_map if field not in self.fields]
            if unknown:
                raise ValueError(f"heldout.field_map keys {unknown} are not in fields {self.fields}")
        own = {self.trace_column, self.flag_column}
        if own & set(self.fields):
            raise ValueError(f"fields must not name the processor's own columns {sorted(own)}")
        return self

    @property
    def near_fields(self) -> list[str]:
        if self.near is None:
            return []
        return list(self.near.fields or self.fields)

    def near_threshold(self, field: str) -> float:
        if self.near is None:
            raise ValueError("no near-duplicate rule is configured")
        threshold = self.near.threshold
        return threshold[field] if isinstance(threshold, dict) else threshold

    @property
    def trace_column(self) -> str:
        return f"{self.name}{DEDUP_TRACE_POSTFIX}"

    @property
    def flag_column(self) -> str:
        return f"{self.name}{DEDUP_FLAG_POSTFIX}"

    def get_model_aliases(self) -> list[str]:
        return [self.near.model_alias] if self.near is not None and self.near.model_alias else []
