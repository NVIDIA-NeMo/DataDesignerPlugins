# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Callables referenced from column configs: resolution, parsing and validator runs.

A config field that takes a callable accepts the callable itself or an import
string ``"package.module:attribute"``; the import string keeps the config
serializable.

Validator protocol: ``fn(candidate, row) -> errors`` where ``errors`` is a list of
messages (empty: the candidate passes). A validator may instead return
``(new_candidate, errors)``: ``new_candidate`` replaces the candidate for the
following validators and the column value (use it to complete or normalize a
candidate, e.g. to write fields the model must not own). A validator raises
``StopRepair(errors)`` when the errors cannot be repaired here (e.g. they belong
to an upstream column): the loop ends and the trace records ``stopped``.
"""

from __future__ import annotations

import importlib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

IMPORT_STRING = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_][\w.]*$")


def is_import_string(value: Any) -> bool:
    return isinstance(value, str) and IMPORT_STRING.match(value) is not None


def resolve_callable(value: Any) -> Callable[..., Any]:
    """The callable ``value`` names (itself, or the target of an import string)."""
    if callable(value):
        return value
    if is_import_string(value):
        module_name, _, attribute = value.partition(":")
        target: Any = importlib.import_module(module_name)
        for part in attribute.split("."):
            target = getattr(target, part)
        if callable(target):
            return target
    raise ValueError(f"expected a callable or a 'module:attribute' import string, got {value!r}")


def check_callable_reference(value: Any) -> Any:
    """Config-time check: a callable or a well-formed import string (imported lazily)."""
    if callable(value):
        return value
    if is_import_string(value):
        return value
    raise ValueError(f"expected a callable or a 'module:attribute' import string, got {value!r}")


def callable_name(value: Any) -> str:
    if isinstance(value, str):
        return value
    return getattr(value, "__qualname__", None) or getattr(value, "__name__", None) or repr(value)


def parse_json_object(text: str) -> dict:
    """A JSON object from a model response: bare, or inside one Markdown code fence."""
    body = text.strip()
    if body.startswith("```"):
        body = body.split("\n", 1)[1] if "\n" in body else ""
        body = body.rsplit("```", 1)[0].strip()
    value = json.loads(body)
    if not isinstance(value, dict):
        raise ValueError("the response must be a JSON object")
    return value


class StopRepair(Exception):
    """Raised by a validator: these errors end the repair loop (not repairable here)."""

    def __init__(self, errors: list[str], candidate: Any = None) -> None:
        super().__init__("; ".join(errors))
        self.errors = [str(error) for error in errors]
        self.candidate = candidate


@dataclass
class ValidationOutcome:
    candidate: Any
    errors: list[str] = field(default_factory=list)
    validator: str | None = None
    stop: bool = False


def run_validators(
    candidate: Any,
    row: dict,
    validators: Sequence[Any],
    *,
    short_circuit: bool = True,
) -> ValidationOutcome:
    """Run ``validators`` in order; with ``short_circuit`` stop at the first that fails.

    A validator that raises fails with the exception text as its error.
    """
    errors: list[str] = []
    failed: str | None = None
    for reference in validators:
        name = callable_name(reference)
        try:
            result = resolve_callable(reference)(candidate, row)
        except StopRepair as stop:
            if stop.candidate is not None:
                candidate = stop.candidate
            return ValidationOutcome(candidate=candidate, errors=[*errors, *stop.errors], validator=name, stop=True)
        except Exception as exc:  # noqa: BLE001 - a validator bug fails the candidate, not the run
            result = [f"validator {name} raised {type(exc).__name__}: {exc}"]
        if isinstance(result, tuple):
            new_candidate, found = result
            if new_candidate is not None:
                candidate = new_candidate
        else:
            found = result
        found = [str(error) for error in found or []]
        if found:
            errors.extend(found)
            failed = failed or name
            if short_circuit:
                break
    return ValidationOutcome(candidate=candidate, errors=errors, validator=failed)
