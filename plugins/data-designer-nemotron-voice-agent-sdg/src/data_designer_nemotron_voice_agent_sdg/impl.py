# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Column generators (``repair-until-valid``, ``critique-and-rewrite``, ``staged-repair``,
``simulated-conversation``) and the ``dedup-filter`` processor.

Both reuse Data Designer's prompt rendering (secure Jinja2), response recipes and
``ModelFacade`` (retries, rate limiting, usage tracking, MCP tools); what they add
is the loop around the model call and a per-row trace.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from typing import Any

import pandas as pd
from data_designer.config.column_configs import GenerationStrategy
from data_designer.config.errors import BuilderConfigurationError
from data_designer.config.models import GenerationType
from data_designer.engine.column_generators.generators.base import ColumnGeneratorWithModelRegistry
from data_designer.engine.column_generators.utils.judge_score_factory import (
    create_judge_response_model,
    create_judge_structured_output_model,
)
from data_designer.engine.column_generators.utils.prompt_renderer import PromptType, RecordBasedPromptRenderer
from data_designer.engine.dataset_builders.utils.async_concurrency import ensure_async_engine_loop
from data_designer.engine.models.clients.errors import SyncClientUnavailableError
from data_designer.engine.models.parsers.errors import ParserException
from data_designer.engine.models.recipes.base import ResponseRecipe
from data_designer.engine.models.recipes.response_recipes import (
    PydanticResponseRecipe,
    StructuredResponseRecipe,
    TextResponseRecipe,
)
from data_designer.engine.processing.processors.base import Processor
from data_designer.engine.processing.utils import deserialize_json_values
from data_designer.engine.storage.artifact_storage import BatchStage
from pydantic import BaseModel

from data_designer_nemotron_voice_agent_sdg.callables import (
    ValidationOutcome,
    is_import_string,
    parse_json_object,
    resolve_callable,
    run_validators,
)
from data_designer_nemotron_voice_agent_sdg.chat import RoleModel, plain_text
from data_designer_nemotron_voice_agent_sdg.config import (
    CRITIQUE_TRACE_POSTFIX,
    REPAIR_TRACE_POSTFIX,
    STAGED_TRACE_POSTFIX,
    CritiqueAndRewriteColumnConfig,
    DedupFilterProcessorConfig,
    RepairUntilValidColumnConfig,
    SimulatedConversationColumnConfig,
    StagedRepairColumnConfig,
)
from data_designer_nemotron_voice_agent_sdg.dedup import DedupConfigError, DedupFilter, load_heldout

logger = logging.getLogger(__name__)


# Prefix of the error recorded for a response the parser rejects.
PARSE_ERROR_PREFIX = "unparsable response: "


def as_text(value: Any) -> str:
    """How a candidate appears in a template: JSON for structured values."""
    if isinstance(value, str):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    return json.dumps(value, ensure_ascii=False)


class _Template:
    """One prompt: a Jinja2 template rendered by Data Designer, or a callable(context)."""

    def __init__(self, source: Any, recipe: ResponseRecipe, engine: Any, prompt_type: PromptType) -> None:
        self.source = source
        self.prompt_type = prompt_type
        self.callable = resolve_callable(source) if callable(source) or is_import_string(source) else None
        self.renderer = RecordBasedPromptRenderer(recipe, jinja_rendering_engine=engine)

    def render(self, record: dict, context: dict | None = None) -> str | None:
        if self.source is None:
            return None
        if self.callable is not None:
            return self.callable({**record, **(context or {})})
        text_context = {key: _template_value(value) for key, value in (context or {}).items()}
        return self.renderer.render(
            prompt_template=self.source, record={**record, **text_context}, prompt_type=self.prompt_type
        )


def _template_value(value: Any) -> Any:
    if isinstance(value, (dict, BaseModel)):
        return as_text(value)
    if isinstance(value, list) and not all(isinstance(item, str) for item in value):
        return as_text(value)
    return value


class _ValidatedGenerationMixin:
    """Parsing and validation shared by both generators."""

    config: Any
    _validator_lock: threading.Lock

    @staticmethod
    def get_generation_strategy() -> GenerationStrategy:
        return GenerationStrategy.CELL_BY_CELL

    def _initialize(self) -> None:
        self._validator_lock = threading.Lock()

    @property
    def _engine(self) -> Any:
        return self.resource_provider.run_config.jinja_rendering_engine

    def _stored(self, value: Any) -> Any:
        if not self.config.store_as_json or value is None:
            return value
        return json.dumps(value.model_dump(mode="json") if isinstance(value, BaseModel) else value, ensure_ascii=False)

    def _parse(self, raw: str, recipe: ResponseRecipe | None = None) -> Any:
        if self.config.parser is not None:
            return resolve_callable(self.config.parser)(raw)
        if recipe is not None:
            return recipe.parse(raw)
        return parse_json_object(raw)

    def _run_validators(self, candidate: Any, record: dict) -> ValidationOutcome:
        if self.config.serialize_validators:
            with self._validator_lock:
                return run_validators(
                    candidate, record, self.config.validators, short_circuit=self.config.short_circuit
                )
        return run_validators(candidate, record, self.config.validators, short_circuit=self.config.short_circuit)

    def _check(self, raw: str, record: dict, recipe: ResponseRecipe | None) -> tuple[Any, ValidationOutcome]:
        """(parsed value or None, outcome) of one response."""
        try:
            parsed = self._parse(raw, recipe)
        except Exception as exc:  # noqa: BLE001 - an unparsable response is a failed attempt
            return None, ValidationOutcome(candidate=None, errors=[f"{PARSE_ERROR_PREFIX}{exc}"], validator="parser")
        return parsed, self._run_validators(parsed, record)


class RepairUntilValidColumnGenerator(
    _ValidatedGenerationMixin, ColumnGeneratorWithModelRegistry[RepairUntilValidColumnConfig]
):
    def _initialize(self) -> None:
        super()._initialize()
        output_format = self.config.output_format
        if output_format is None:
            self._recipe: ResponseRecipe | None = None
            prompt_recipe: ResponseRecipe = TextResponseRecipe()
        else:
            if isinstance(output_format, type) and issubclass(output_format, BaseModel):
                output_format = output_format.model_json_schema()
            self._recipe = prompt_recipe = StructuredResponseRecipe(json_schema=output_format)
        self._prompt = _Template(self.config.prompt, prompt_recipe, self._engine, PromptType.USER_PROMPT)
        self._system = _Template(self.config.system_prompt, prompt_recipe, self._engine, PromptType.SYSTEM_PROMPT)
        self._repair = _Template(
            self.config.effective_repair_prompt, TextResponseRecipe(), self._engine, PromptType.USER_PROMPT
        )

    @property
    def model(self) -> Any:
        return plain_text(self.get_model(model_alias=self.config.model_alias))

    def _repair_context(self, prompt: str, history: list[dict], parsed: Any) -> dict:
        last = history[-1]
        return {
            "prompt": prompt,
            "errors": last["errors"][: self.config.max_feedback_errors],
            "previous": parsed,
            "candidate": last["_candidate"],
            "last_parsed": next((e["_parsed"] for e in reversed(history) if e["_parsed"] is not None), None),
            "raw": last.get("_raw", ""),
            "attempt": last["attempt"],
            "history": [_public(entry, include_raw=True) for entry in history],
        }

    async def agenerate(self, data: dict) -> dict:
        record = deserialize_json_values(data)
        prompt = self._prompt.render(record)
        system_prompt = self._system.render(record)
        history: list[dict] = []
        if self.config.feedback == "dd_correction":
            final, valid = await self._conversation(record, prompt, system_prompt, history)
        else:
            final, valid = await self._reprompt(record, prompt, system_prompt, history)
        value = final if valid or self.config.on_failure == "keep" else None
        trace = {
            "valid": valid,
            "stopped": bool(history) and history[-1]["stopped"],
            "attempts": len(history),
            "rounds": [
                _public(entry, include_raw=self.config.include_raw, include_candidate=self.config.include_candidates)
                for entry in history
            ],
        }
        data[self.config.name] = self._stored(value)
        data[self.config.name + REPAIR_TRACE_POSTFIX] = self._stored(trace)
        return data

    async def _reprompt(
        self, record: dict, prompt: str, system_prompt: str | None, history: list[dict]
    ) -> tuple[Any, bool]:
        request = prompt
        candidate: Any = None
        for attempt in range(1, self.config.max_attempts + 1):
            alias = self.config.repair_model_alias if attempt > 1 and self.config.repair_model_alias else None
            model = plain_text(self.get_model(model_alias=alias)) if alias else self.model
            raw, _ = await model.agenerate(
                prompt=request,
                system_prompt=system_prompt,
                parser=_identity,
                max_correction_steps=0,
                max_conversation_restarts=0,
                purpose=f"running generation for column '{self.config.name}' (attempt {attempt})",
            )
            parsed, outcome = await asyncio.to_thread(self._check, raw, record, self._recipe)
            candidate = outcome.candidate if outcome.candidate is not None else candidate
            history.append(_entry(attempt, raw, outcome, parsed))
            if not outcome.errors:
                return outcome.candidate, True
            if outcome.stop:
                break
            if attempt < self.config.max_attempts:
                request = self._repair.render(record, self._repair_context(prompt, history, parsed))
        return candidate, False

    async def _conversation(
        self, record: dict, prompt: str, system_prompt: str | None, history: list[dict]
    ) -> tuple[Any, bool]:
        state: dict[str, Any] = {"candidate": None}

        def parser(raw: str) -> Any:
            parsed, outcome = self._check(raw, record, self._recipe)
            if outcome.candidate is not None:
                state["candidate"] = outcome.candidate
            history.append(_entry(len(history) + 1, raw, outcome, parsed))
            if outcome.stop:
                raise _Stopped()
            if outcome.errors:
                message = self._repair.render(record, self._repair_context(prompt, history, parsed))
                raise ParserException(message) from None
            return outcome.candidate

        try:
            final, _ = await self.model.agenerate(
                prompt=prompt,
                system_prompt=system_prompt,
                parser=parser,
                max_correction_steps=self.config.max_attempts - 1,
                max_conversation_restarts=0,
                purpose=f"running generation for column '{self.config.name}'",
            )
        except Exception:
            # Data Designer raises once the correction steps are spent; a provider error
            # before any parsed attempt is a real failure.
            if not history or not history[-1]["errors"]:
                raise
            return state["candidate"], False
        return final, True


class CritiqueAndRewriteColumnGenerator(
    _ValidatedGenerationMixin, ColumnGeneratorWithModelRegistry[CritiqueAndRewriteColumnConfig]
):
    def _initialize(self) -> None:
        super()._initialize()
        if self.config.scores:
            self._judge_recipe: ResponseRecipe | None = PydanticResponseRecipe(
                data_type=create_judge_structured_output_model(
                    [create_judge_response_model(score) for score in self.config.scores]
                )
            )
        else:
            self._judge_recipe = None
        judge_prompt_recipe = self._judge_recipe or TextResponseRecipe()
        self._judge = _Template(self.config.judge_prompt, judge_prompt_recipe, self._engine, PromptType.USER_PROMPT)
        self._judge_system = _Template(
            self.config.judge_system_prompt, judge_prompt_recipe, self._engine, PromptType.SYSTEM_PROMPT
        )
        self._rewrite = _Template(
            self.config.rewrite_prompt, TextResponseRecipe(), self._engine, PromptType.USER_PROMPT
        )
        self._rewrite_system = _Template(
            self.config.rewrite_system_prompt, TextResponseRecipe(), self._engine, PromptType.SYSTEM_PROMPT
        )

    @property
    def max_conversation_correction_steps(self) -> int:
        return self.resource_provider.run_config.max_conversation_correction_steps

    async def _judge_once(self, record: dict, candidate: Any, round_index: int) -> dict:
        context = {"candidate": candidate, "round": round_index}
        recipe = self._judge_recipe

        def parse(raw: str) -> Any:
            try:
                judgment = recipe.parse(raw) if recipe is not None else parse_json_object(raw)
                return judgment, self._verdict(judgment, candidate, record)
            except ParserException:
                raise
            except Exception as exc:  # noqa: BLE001 - an invalid judgment goes back to the judge
                raise ParserException(f"invalid judgment: {exc}") from None

        try:
            (judgment, verdict), _ = await plain_text(self.get_model(self.config.judge_model_alias)).agenerate(
                prompt=self._judge.render(record, context),
                system_prompt=self._judge_system.render(record, context),
                parser=parse,
                max_correction_steps=self.max_conversation_correction_steps,
                max_conversation_restarts=0,
                purpose=f"judging for column '{self.config.name}'",
            )
        except Exception as exc:  # noqa: BLE001 - record a failed judge; keep the candidate
            return {
                "type": "judge",
                "round": round_index,
                "passed": None,
                "error": f"{type(exc).__name__}: {exc}"[:500],
            }
        if isinstance(judgment, BaseModel):
            judgment = judgment.model_dump(mode="json")
        return {"type": "judge", "round": round_index, "judgment": judgment, **verdict}

    def _verdict(self, judgment: Any, candidate: Any, record: dict) -> dict:
        if self.config.verdict_fn is not None:
            result = resolve_callable(self.config.verdict_fn)(judgment, candidate, record)
            if isinstance(result, tuple):
                result = dict(zip(("passed", "critique", "rewrite"), result))
            return {
                "passed": bool(result["passed"]),
                "critique": [str(point) for point in result.get("critique") or []],
                "rewrite": bool(result.get("rewrite", True)),
            }
        scores = judgment.model_dump(mode="json") if isinstance(judgment, BaseModel) else judgment
        critique, passed = [], True
        for name, entry in scores.items():
            score = entry.get("score")
            if not isinstance(score, (int, float)) or isinstance(score, bool) or score < self.config.min_score:
                passed = False
                critique.append(f"{name} ({score}): {entry.get('reasoning', '')}")
        return {"passed": passed, "critique": critique, "rewrite": True}

    async def _rewrite_once(
        self, record: dict, candidate: Any, critique: list[str], errors: list[str], judgment: Any, previous: tuple
    ) -> tuple[Any, ValidationOutcome, str]:
        context = {
            "candidate": candidate,
            "critique": critique,
            "errors": errors,
            "judgment": judgment,
            "previous": previous[0],
            "raw": previous[1],
        }
        raw, _ = await plain_text(self.get_model(self.config.model_alias)).agenerate(
            prompt=self._rewrite.render(record, context),
            system_prompt=self._rewrite_system.render(record, context),
            parser=_identity,
            max_correction_steps=0,
            max_conversation_restarts=0,
            purpose=f"rewriting for column '{self.config.name}'",
        )
        parsed, outcome = await asyncio.to_thread(self._check, raw, record, None)
        return parsed, outcome, raw

    async def agenerate(self, data: dict) -> dict:
        record = deserialize_json_values(data)
        candidate = record.get(self.config.target_column)
        rounds: list[dict] = []
        passed: bool | None = None
        rewrites = 0
        critique: list[str] = []
        judgment: Any = None
        errors: list[str] = []
        needs_judge = True
        previous: tuple = (None, "")
        budget = self.config.max_rewrites
        if self.config.budget_from:
            spent = record.get(self.config.budget_from + REPAIR_TRACE_POSTFIX) or {}
            budget = max(budget - int(spent.get("attempts", 0)), 0)
        while True:
            if needs_judge:
                verdict = await self._judge_once(record, candidate, len(rounds))
                rounds.append(verdict)
                passed = verdict["passed"]
                if passed is not False or not verdict.get("rewrite", True):
                    break
                critique, judgment = verdict["critique"], verdict.get("judgment")
            if rewrites >= budget:
                break
            rewrites += 1
            parsed, outcome, raw = await self._rewrite_once(record, candidate, critique, errors, judgment, previous)
            previous = (parsed, raw)
            entry = {
                "type": "rewrite",
                "round": len(rounds),
                "errors": outcome.errors,
                "validator": outcome.validator,
                "raw": raw,
            }
            if outcome.errors and outcome.candidate is not None:
                entry["candidate"] = outcome.candidate  # the rejected rewrite, as far as it got
            rounds.append(entry)
            if outcome.stop:
                entry["stopped"] = True
                break
            if outcome.errors:
                errors, needs_judge = outcome.errors, False
                continue
            candidate, errors, needs_judge = outcome.candidate, [], True
        data[self.config.name] = self._stored(candidate)
        data[self.config.name + CRITIQUE_TRACE_POSTFIX] = self._stored(
            {"passed": passed, "rewrites": rewrites, "rounds": rounds}
        )
        return data


class StagedRepairColumnGenerator(ColumnGeneratorWithModelRegistry[StagedRepairColumnConfig]):
    """The staged loop: see StagedRepairColumnConfig."""

    @staticmethod
    def get_generation_strategy() -> GenerationStrategy:
        return GenerationStrategy.CELL_BY_CELL

    def _initialize(self) -> None:
        self._validator_lock = threading.Lock()

    def _run_checks(self, candidate: Any, record: dict, validators: list[Any]) -> ValidationOutcome:
        if self.config.serialize_validators:
            with self._validator_lock:
                return run_validators(candidate, record, validators)
        return run_validators(candidate, record, validators)

    def _check_stage(self, stage: Any, raw: str, record: dict) -> tuple[Any, ValidationOutcome]:
        try:
            parsed = resolve_callable(stage.parser)(raw) if stage.parser else parse_json_object(raw)
        except Exception as exc:  # noqa: BLE001 - an unparsable answer is a failed call
            return None, ValidationOutcome(candidate=None, errors=[f"{PARSE_ERROR_PREFIX}{exc}"], validator="parser")
        return parsed, self._run_checks(parsed, record, stage.validators)

    async def _call(self, alias: str, prompt: str, system_prompt: str | None, purpose: str) -> str:
        raw, _ = await plain_text(self.get_model(alias)).agenerate(
            prompt=prompt,
            system_prompt=system_prompt,
            parser=_identity,
            max_correction_steps=0,
            max_conversation_restarts=0,
            purpose=purpose,
        )
        return raw

    async def _judge(self, record: dict, candidate: Any) -> dict:
        prompt = resolve_callable(self.config.judge_prompt)({**record, "candidate": candidate})
        try:
            raw = await self._call(
                self.config.judge_model_alias,
                prompt,
                self.config.judge_system_prompt,
                f"judging for column '{self.config.name}'",
            )
            judgment = parse_json_object(raw)
            verdict = resolve_callable(self.config.verdict_fn)(judgment, candidate, record)
        except Exception as exc:  # noqa: BLE001 - a failed judge leaves the candidate as it is
            return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:300]}
        return {
            "status": "returned",
            "judgment": judgment,
            "passed": bool(verdict["passed"]),
            "critique": [str(point) for point in verdict.get("critique") or []],
            "route": verdict.get("route"),
        }

    async def agenerate(self, data: dict) -> dict:
        record = deserialize_json_values(data)
        stages = self.config.stages
        names = [stage.name for stage in stages]
        last_stage = names[-1]
        outputs: dict[str, Any] = {name: None for name in names}
        feedback: dict[str, list[str]] = {name: [] for name in names}
        previous: dict[str, dict | None] = {name: None for name in names}
        calls = {name: 0 for name in names}
        iterations: list[dict] = []
        best: Any = None
        valid = False
        previous_errors: list[str] = []

        def redo(name: str, errors: list[str]) -> None:
            """Discard ``name`` and every later stage; ``name`` gets ``errors`` as feedback."""
            for later in names[names.index(name) :]:
                outputs[later] = None
                if later != name:
                    feedback[later], previous[later], calls[later] = [], None, 0
            feedback[name] = list(errors)

        for _ in range(self.config.max_iterations):
            iteration: dict[str, Any] = {"stages": {}}
            stopped = budget_spent = False
            for stage in stages:
                if outputs[stage.name] is not None:
                    continue
                if calls[stage.name] >= stage.max_attempts:
                    budget_spent = True
                    break
                calls[stage.name] += 1
                context = {**record, "outputs": dict(outputs)}
                base = resolve_callable(stage.prompt)(context)
                prompt = base
                if stage.repair_prompt is not None:
                    last = previous[stage.name] or {}
                    prompt = resolve_callable(stage.repair_prompt)(
                        {
                            **context,
                            "prompt": base,
                            "errors": feedback[stage.name],
                            "previous": last.get("data"),
                            "raw": last.get("raw", ""),
                            "has_previous": previous[stage.name] is not None,
                        }
                    )
                alias = (
                    stage.repair_model_alias if feedback[stage.name] and stage.repair_model_alias else stage.model_alias
                )
                raw = await self._call(
                    alias,
                    prompt,
                    stage.system_prompt,
                    f"stage '{stage.name}' of column '{self.config.name}'",
                )
                parsed, outcome = await asyncio.to_thread(
                    self._check_stage, stage, raw, {**record, "outputs": dict(outputs)}
                )
                shown = (
                    outcome.candidate if stage.repair_shows == "checked" and outcome.candidate is not None else parsed
                )
                previous[stage.name] = {"data": shown, "raw": raw}
                iteration["stages"][stage.name] = {"errors": outcome.errors, "validator": outcome.validator, "raw": raw}
                if outcome.errors:
                    iteration.update(status="invalid", errors=outcome.errors)
                    feedback[stage.name] = outcome.errors
                    stopped = outcome.stop
                    break
                outputs[stage.name] = outcome.candidate
            if budget_spent:
                break  # the iteration made no complete pass; it is not recorded
            if "status" in iteration:
                iterations.append(iteration)
                if stopped:
                    break
                continue
            checked = await asyncio.to_thread(self._run_checks, dict(outputs), record, self.config.checks)
            candidate, errors = checked.candidate, list(checked.errors)
            iteration["errors"] = errors
            judge_route = None
            if not errors and self.config.judge_model_alias:
                verdict = await self._judge(record, candidate)
                iteration["judge"] = verdict
                if verdict["status"] == "returned" and not verdict["passed"]:
                    errors = verdict["critique"]
                    iteration["errors"] = errors
                    judge_route = verdict["route"] or last_stage
            iteration["status"] = "invalid" if errors else "valid"
            iterations.append(iteration)
            best = candidate
            if not errors:
                valid = True
                break
            if checked.stop:
                break
            if judge_route is not None and judge_route != last_stage:
                if judge_route not in names:
                    iteration["unsupported_route"] = judge_route
                    break
                redo(judge_route, errors)
                iteration["repair_stage"] = judge_route
                continue
            if self.config.route_fn is not None:
                stage_name, stage_feedback = resolve_callable(self.config.route_fn)(
                    candidate, errors, previous_errors, record
                )
                previous_errors = list(errors)
                if stage_name not in names:
                    iteration["unsupported_route"] = stage_name
                    break
                index = names.index(stage_name)
                if stage_name != last_stage and calls[stage_name] < stages[index].max_attempts:
                    redo(stage_name, stage_feedback)
                    iteration["repair_stage"] = stage_name
                    continue
            feedback[last_stage] = errors
            outputs[last_stage] = None
            iteration["repair_stage"] = last_stage
        data[self.config.name] = self._stored(best)
        data[self.config.name + STAGED_TRACE_POSTFIX] = self._stored({"valid": valid, "iterations": iterations})
        return data

    def _stored(self, value: Any) -> Any:
        if not self.config.store_as_json or value is None:
            return value
        return json.dumps(value, ensure_ascii=False)


class SimulatedConversationColumnGenerator(ColumnGeneratorWithModelRegistry[SimulatedConversationColumnConfig]):
    """See SimulatedConversationColumnConfig."""

    def get_scheduling_metadata(self) -> Any:
        if not self.config.roles:
            from data_designer.config.scheduling import SchedulingMetadata

            return SchedulingMetadata.local()
        return super().get_scheduling_metadata()

    @staticmethod
    def get_generation_strategy() -> GenerationStrategy:
        return GenerationStrategy.CELL_BY_CELL

    def _initialize(self) -> None:
        self._lock: asyncio.Lock | None = None

    async def agenerate(self, data: dict) -> dict:
        record = deserialize_json_values(data)
        roles = {
            name: RoleModel(self.get_model(model_alias=alias), role=name) for name, alias in self.config.roles.items()
        }
        runner = resolve_callable(self.config.runner)
        if self.config.serialize:
            self._lock = self._lock or asyncio.Lock()
            async with self._lock:
                value = await runner(record, roles, dict(self.config.params))
        else:
            value = await runner(record, roles, dict(self.config.params))
        if self.config.store_as_json and value is not None:
            value = json.dumps(value, ensure_ascii=False)
        data[self.config.name] = value
        return data


def _identity(raw: str) -> str:
    return raw


class _Stopped(Exception):
    """Ends a Data Designer correction loop on a StopRepair (not a parse failure)."""


def _entry(attempt: int, raw: str, outcome: ValidationOutcome, parsed: Any) -> dict:
    return {
        "attempt": attempt,
        "errors": outcome.errors,
        "validator": outcome.validator,
        "stopped": outcome.stop,
        "_raw": raw,
        "_parsed": parsed,
        "_candidate": outcome.candidate,
    }


def _public(entry: dict, *, include_raw: bool, include_candidate: bool = False) -> dict:
    public = {key: value for key, value in entry.items() if not key.startswith("_")}
    if include_raw:
        public["raw"] = entry["_raw"]
    if include_candidate:
        candidate = entry["_candidate"]
        public["candidate"] = candidate.model_dump(mode="json") if isinstance(candidate, BaseModel) else candidate
    return public


# --- dedup-filter processor -------------------------------------------------


class DedupFilterProcessor(Processor[DedupFilterProcessorConfig]):
    """Flags or drops duplicates and held-out leakage over the final dataset.

    Runs at ``process_after_generation`` so it sees every batch: a post-batch
    processor sees one batch, and the async engine refuses a post-batch row-count
    change. The decisions come from ``data_designer_nemotron_voice_agent_sdg.dedup``. The embedding
    check follows ``embedding-dedup`` (data-designer-retrieval-sdg): the alias must
    resolve to an embedding model, checked when the processor is built, and vectors
    come from ``ModelFacade.generate_text_embeddings``.
    """

    def _validate(self) -> None:
        near = self.config.near
        if near is None or near.method != "embedding":
            return
        registry = self.resource_provider.model_registry
        if registry is None:
            raise BuilderConfigurationError(
                f"dedup-filter {self.config.name!r}: no model registry for the embedding check"
            )
        try:
            model_config = registry.get_model_config(model_alias=near.model_alias)
        except Exception as exc:
            raise BuilderConfigurationError(
                f"dedup-filter {self.config.name!r}: embedding model alias {near.model_alias!r} "
                f"is not configured ({type(exc).__name__}: {exc})"
            ) from exc
        if model_config.generation_type != GenerationType.EMBEDDING:
            kind = getattr(model_config.generation_type, "value", model_config.generation_type)
            raise BuilderConfigurationError(
                f"dedup-filter {self.config.name!r} needs an embedding model, but alias "
                f"{near.model_alias!r} is a {kind!r} model: configure a ModelConfig with "
                "EmbeddingInferenceParams."
            )

    def _initialize(self) -> None:
        # Loaded when the processor is built: a bad held-out source fails before generation.
        self._heldout = load_heldout(self.config)

    def _embedder(self, texts: list[str]) -> list[list[float]]:
        model = self.resource_provider.model_registry.get_model(model_alias=self.config.near.model_alias)
        try:
            return model.generate_text_embeddings(input_texts=texts, encoding_format="float")
        except SyncClientUnavailableError:
            # Async-mode clients (Data Designer's default) are bound to the engine's event
            # loop: run the call there, as Data Designer's own health check does.
            future = asyncio.run_coroutine_threadsafe(
                model.agenerate_text_embeddings(input_texts=texts, encoding_format="float"),
                ensure_async_engine_loop(),
            )
            return future.result()

    def _check_columns(self, data: pd.DataFrame) -> None:
        columns = set(data.columns)
        wanted = [*self.config.fields, *([self.config.id_column] if self.config.id_column else [])]
        missing = [name for name in wanted if name not in columns and name.partition(".")[0] not in columns]
        if missing:
            raise DedupConfigError(
                f"dedup-filter {self.config.name!r}: columns {missing} are not in the dataset "
                f"(columns: {sorted(columns)})"
            )
        clash = [name for name in (self.config.trace_column, self.config.flag_column) if name in columns]
        if clash:
            raise DedupConfigError(f"dedup-filter {self.config.name!r}: the dataset already has columns {clash}")

    def process_after_generation(self, data: pd.DataFrame) -> pd.DataFrame:
        config = self.config
        self._check_columns(data)
        records = data.to_dict(orient="records")
        embedding = config.near is not None and config.near.method == "embedding"
        dedup = DedupFilter(config, heldout=self._heldout, embedder=self._embedder if embedding else None)
        decisions = dedup.decide(records)
        traces = [dedup.trace(decision) for decision in decisions]
        flagged = [decision.flagged for decision in decisions]
        drop = config.action == "drop"
        data = data.copy()
        data[config.trace_column] = [json.dumps(trace, default=_json_default) for trace in traces]
        data[config.flag_column] = flagged
        self._write_report(records, traces, flagged, drop)
        counts: dict[str, int] = {}
        for decision in decisions:
            for check in {reason["check"] for reason in decision.reasons}:
                counts[check] = counts.get(check, 0) + 1
        logger.info(
            "dedup-filter %r: %d of %d rows flagged %s, action=%s",
            config.name,
            sum(flagged),
            len(flagged),
            counts,
            config.action,
        )
        if drop:
            data = data[[not value for value in flagged]].reset_index(drop=True)
        return data

    def _write_report(self, records: list[dict], traces: list[dict], flagged: list[bool], drop: bool) -> None:
        """Every decision, and each dropped row itself, in processors-files/{name}.parquet."""
        report = pd.DataFrame(
            {
                "row": list(range(len(records))),
                "flagged": flagged,
                "dropped": [drop and value for value in flagged],
                "trace": [json.dumps(trace, default=_json_default) for trace in traces],
                "record": [
                    json.dumps(record, default=_json_default) if drop and value else None
                    for record, value in zip(records, flagged)
                ],
            }
        )
        self.artifact_storage.write_parquet_file(
            parquet_file_name=f"{self.config.name}.parquet",
            dataframe=report,
            batch_stage=BatchStage.PROCESSORS_OUTPUTS,
        )


def _json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)
