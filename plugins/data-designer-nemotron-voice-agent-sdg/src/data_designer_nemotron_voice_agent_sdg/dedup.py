# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``dedup-filter`` decisions, free of Data Designer: records in, one decision per record.

Semantics (kept in one place so the processor and tests agree):

- **Canonical value.** A field value becomes text: JSON objects and arrays (and, with
  ``parse_json``, JSON text) as compact JSON with sorted keys; anything else as
  ``str``; missing / NaN as ``null``. The ``normalize`` steps then run in order.
- **Exact.** ``combined``: the tuple of all fields' texts is one identity;
  ``per_field``: each field's text is an identity of its own, and any repeat matches.
- **Near.** One similarity per near field; the row matches when any field reaches its
  threshold (``>=``). ``token_jaccard`` compares ``[a-z0-9]+`` word sets (two empty
  sets score 0), ``sequence_ratio`` is ``difflib.SequenceMatcher.ratio``,
  ``embedding`` the cosine of model vectors. The trace reports the best match.
- **Order.** Rows are visited in order; a row that no check flags joins the kept
  pool, and later rows are compared with the kept pool only (the first of a group
  of duplicates survives, as does a flagged row's later twin unless it is flagged
  too).
- **Held-out.** The same exact and near checks against every held-out record.
- **Custom checks.** ``fn(row, context) -> list[str]``; each message is a reason.
  A check that raises, or returns anything but a list of strings, fails the run.
"""

from __future__ import annotations

import difflib
import json
import math
import re
import string
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from data_designer_nemotron_voice_agent_sdg.callables import callable_name, resolve_callable
from data_designer_nemotron_voice_agent_sdg.config import DedupFilterProcessorConfig

WORD = re.compile(r"[a-z0-9]+")
_PUNCTUATION = str.maketrans({character: " " for character in string.punctuation})
_WHITESPACE = re.compile(r"\s+")

Embedder = Callable[[list[str]], list[list[float]]]


class DedupConfigError(ValueError):
    """The data does not fit the processor's config (a missing field, an unusable held-out set)."""


@dataclass
class DedupContext:
    """What a custom check sees besides the row."""

    index: int
    kept: list[dict] = field(default_factory=list)
    heldout: list[dict] = field(default_factory=list)


@dataclass
class Decision:
    flagged: bool
    reasons: list[dict]


# --- canonical text -----------------------------------------------------------


def _is_missing(value: Any) -> bool:
    return (
        value is None
        or (isinstance(value, float) and math.isnan(value))
        or type(value).__name__ in ("NAType", "NaTType")  # pandas missing markers
    )


def _as_json(value: Any) -> Any:
    """Numpy / pandas scalars and arrays as plain Python values."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return value


def canonical_text(value: Any, parse_json: bool) -> str:
    value = _as_json(value)
    if parse_json and isinstance(value, str) and value.strip()[:1] in ("{", "["):
        try:
            value = json.loads(value)
        except ValueError:
            pass
    if _is_missing(value):
        return "null"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return str(value)


def normalize_text(text: str, steps: Sequence[str]) -> str:
    for step in steps:
        if step == "nfkc":
            text = unicodedata.normalize("NFKC", text)
        elif step == "casefold":
            text = text.casefold()
        elif step == "strip_punctuation":
            text = text.translate(_PUNCTUATION)
        elif step == "collapse_whitespace":
            text = _WHITESPACE.sub(" ", text)
        elif step == "strip":
            text = text.strip()
        else:
            raise DedupConfigError(f"unknown normalization step {step!r}")
    return text


_MISSING = object()


def field_value(record: dict, path: str, on_missing: str, where: str) -> Any:
    """``record[path]``, or a dotted path into a JSON object column (JSON text is parsed)."""
    if path in record:
        return record[path]
    head, _, rest = path.partition(".")
    value: Any = record.get(head, _MISSING) if rest else _MISSING
    for key in rest.split(".") if rest and value is not _MISSING else ():
        value = _as_json(value)
        if isinstance(value, str) and value.strip()[:1] == "{":
            try:
                value = json.loads(value)
            except ValueError:
                value = _MISSING
                break
        value = value.get(key, _MISSING) if isinstance(value, dict) else _MISSING
        if value is _MISSING:
            break
    if value is _MISSING:
        if on_missing == "null":
            return None
        raise DedupConfigError(f"{where} has no field {path!r} (set on_missing='null' to compare it as null)")
    return value


# --- held-out records -----------------------------------------------------------


def load_heldout(config: DedupFilterProcessorConfig) -> list[dict]:
    """The held-out records, checked: each a dict with every mapped field (or on_missing='null')."""
    heldout = config.heldout
    if heldout is None:
        return []
    if heldout.path is not None:
        source = heldout.path
        path = Path(heldout.path).expanduser()
        if not path.is_file():
            raise DedupConfigError(f"held-out file {heldout.path!r} does not exist")
        suffix = path.suffix.lower()
        try:
            if suffix == ".jsonl":
                with path.open(encoding="utf-8") as handle:
                    records = [json.loads(line) for line in handle if line.strip()]
            elif suffix == ".json":
                records = json.loads(path.read_text(encoding="utf-8"))
            else:
                import pandas as pd

                frame = pd.read_csv(path) if suffix == ".csv" else pd.read_parquet(path)
                records = frame.to_dict(orient="records")
        except (OSError, ValueError) as exc:
            raise DedupConfigError(f"cannot read held-out file {heldout.path!r}: {exc}") from exc
    else:
        source = callable_name(heldout.loader)
        try:
            records = resolve_callable(heldout.loader)()
        except Exception as exc:
            raise DedupConfigError(f"held-out loader {source} raised {type(exc).__name__}: {exc}") from exc
        if hasattr(records, "to_dict") and hasattr(records, "columns"):
            records = records.to_dict(orient="records")
    if isinstance(records, (str, bytes, dict)) or not hasattr(records, "__iter__"):
        raise DedupConfigError(f"held-out source {source} must give a list of records, got {type(records).__name__}")
    records = list(records)
    bad = [index for index, record in enumerate(records) if not isinstance(record, dict)]
    if bad:
        raise DedupConfigError(f"held-out source {source}: records {bad[:5]} are not objects")
    if not records and not heldout.allow_empty:
        raise DedupConfigError(
            f"held-out source {source} is empty: the leakage check would check nothing "
            "(set heldout.allow_empty=True if that is intended)"
        )
    if config.on_missing == "error":
        for index, record in enumerate(records):
            for name in config.fields:
                field_value(record, heldout.field_map.get(name, name), "error", f"held-out record {index} of {source}")
    return records


# --- similarity -----------------------------------------------------------------


def token_set(text: str) -> frozenset[str]:
    return frozenset(WORD.findall(text.lower()))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def sequence_ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def unit_vectors(vectors: Sequence[Sequence[float]]) -> list[Any]:
    """Each vector scaled to length 1 (a zero vector stays zero), as in ``embedding-dedup``."""
    matrix = np.asarray(vectors, dtype=float)
    if matrix.ndim != 2:
        raise DedupConfigError("embeddings must be a 2-D array of shape (n, d)")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return list(matrix / norms)


def cosine(a: Any, b: Any) -> float:
    """Cosine of two unit vectors, clipped to [-1, 1]."""
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


# --- the filter -----------------------------------------------------------------


class DedupFilter:
    """Decide, for each record in order, whether it duplicates or leaks."""

    def __init__(
        self,
        config: DedupFilterProcessorConfig,
        heldout: list[dict] | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.config = config
        self.heldout = list(heldout or [])
        if config.near is not None and config.near.method == "embedding" and embedder is None:
            raise DedupConfigError("near-duplicate method 'embedding' needs an embedder")
        self.embedder = embedder
        self.checks = [(callable_name(check), resolve_callable(check)) for check in config.checks]

    # representations -----------------------------------------------------------

    def _texts(self, record: dict, where: str, field_map: dict[str, str] | None = None) -> dict[str, str]:
        config = self.config
        field_map = field_map or {}
        return {
            name: normalize_text(
                canonical_text(
                    field_value(record, field_map.get(name, name), config.on_missing, where), config.parse_json
                ),
                config.normalize,
            )
            for name in config.fields
        }

    def _exact_keys(self, texts: dict[str, str]) -> list[tuple[str, str]]:
        if self.config.exact_key == "combined":
            return [("+".join(self.config.fields), json.dumps([texts[name] for name in self.config.fields]))]
        return [(name, texts[name]) for name in self.config.fields]

    def _near_reps(self, all_texts: list[dict[str, str]]) -> list[dict[str, Any]]:
        """Per record, per near field: what the similarity compares."""
        near = self.config.near
        if near is None:
            return [{} for _ in all_texts]
        if near.method == "token_jaccard":
            return [{name: token_set(texts[name]) for name in self.config.near_fields} for texts in all_texts]
        if near.method == "sequence_ratio":
            return [{name: texts[name] for name in self.config.near_fields} for texts in all_texts]
        reps: list[dict[str, Any]] = [{} for _ in all_texts]
        for name in self.config.near_fields:
            vectors = self._embed([texts[name] for texts in all_texts])
            for rep, vector in zip(reps, vectors):
                rep[name] = vector
        return reps

    def _embed(self, texts: list[str]) -> list[list[float]]:
        assert self.embedder is not None and self.config.near is not None
        size = self.config.near.embedding_batch_size
        vectors: list[list[float]] = []
        for start in range(0, len(texts), size):
            chunk = texts[start : start + size]
            got = self.embedder(chunk)
            if len(got) != len(chunk):
                raise DedupConfigError(f"the embedder returned {len(got)} vectors for {len(chunk)} texts")
            vectors.extend(got)
        return unit_vectors(vectors)

    def _similarity(self, a: Any, b: Any) -> float:
        method = self.config.near.method  # type: ignore[union-attr]
        if method == "token_jaccard":
            return jaccard(a, b)
        if method == "sequence_ratio":
            return sequence_ratio(a, b)
        return cosine(a, b)

    def _best_near(self, rep: dict[str, Any], pool: list[tuple[Any, dict[str, Any]]]) -> list[dict]:
        """One reason per near field whose best similarity over ``pool`` reaches the threshold."""
        found = []
        for name in self.config.near_fields:
            threshold = self.config.near_threshold(name)
            best, best_ref = -1.0, None
            for ref, other in pool:
                score = self._similarity(rep[name], other[name])
                if score > best:
                    best, best_ref = score, ref
            if best_ref is not None and best >= threshold:
                found.append({"field": name, "similarity": round(best, 4), "threshold": threshold, "match": best_ref})
        return found

    # decisions --------------------------------------------------------------------

    def decide(self, records: list[dict]) -> list[Decision]:
        config = self.config
        check_dataset = config.scope in ("dataset", "both")
        check_heldout = config.scope in ("heldout", "both")
        field_map = config.heldout.field_map if config.heldout is not None else {}
        id_field = config.heldout.id_field if config.heldout is not None else None

        texts = [self._texts(record, f"row {index}") for index, record in enumerate(records)]
        held_texts = (
            [self._texts(record, f"held-out record {index}", field_map) for index, record in enumerate(self.heldout)]
            if check_heldout
            else []
        )
        reps = self._near_reps(texts + held_texts)
        row_reps, held_reps = reps[: len(texts)], reps[len(texts) :]

        def held_ref(index: int) -> dict:
            ref: dict[str, Any] = {"heldout_index": index}
            if id_field is not None:
                ref["heldout_id"] = _as_json(self.heldout[index].get(id_field))
            return ref

        def row_ref(index: int) -> dict:
            ref: dict[str, Any] = {"row": index}
            if config.id_column is not None:
                ref["id"] = _as_json(records[index].get(config.id_column))
            return ref

        held_exact: dict[tuple[str, str], int] = {}
        if config.exact:
            for index, held in enumerate(held_texts):
                for key in self._exact_keys(held):
                    held_exact.setdefault(key, index)
        held_pool = [(held_ref(index), rep) for index, rep in enumerate(held_reps)]

        kept_exact: dict[tuple[str, str], int] = {}
        kept_pool: list[tuple[dict, dict[str, Any]]] = []
        kept_records: list[dict] = []
        decisions = []
        for index, record in enumerate(records):
            reasons: list[dict] = []
            keys = self._exact_keys(texts[index]) if config.exact else []
            if check_heldout:
                for label, key in keys:
                    if (label, key) in held_exact:
                        reasons.append(
                            {
                                "check": "heldout_exact",
                                "field": label,
                                "match": held_ref(held_exact[(label, key)]),
                                "message": f"{label} equals a held-out record's (after normalization)",
                            }
                        )
                if config.near is not None:
                    for hit in self._best_near(row_reps[index], held_pool):
                        reasons.append(
                            {
                                "check": "heldout_near",
                                **hit,
                                "message": f"{hit['field']} is {config.near.method} {hit['similarity']} "
                                f">= {hit['threshold']} to a held-out record",
                            }
                        )
            if check_dataset:
                for label, key in keys:
                    if (label, key) in kept_exact:
                        reasons.append(
                            {
                                "check": "exact",
                                "field": label,
                                "match": row_ref(kept_exact[(label, key)]),
                                "message": f"{label} equals an earlier kept row's (after normalization)",
                            }
                        )
                if config.near is not None:
                    for hit in self._best_near(row_reps[index], kept_pool):
                        reasons.append(
                            {
                                "check": "near",
                                **hit,
                                "message": f"{hit['field']} is {config.near.method} {hit['similarity']} "
                                f">= {hit['threshold']} to an earlier kept row",
                            }
                        )
            context = DedupContext(index=index, kept=kept_records, heldout=self.heldout)
            for name, check in self.checks:
                try:
                    messages = check(record, context)
                except Exception as exc:
                    raise RuntimeError(
                        f"dedup check {name} raised on row {index}: {type(exc).__name__}: {exc}"
                    ) from exc
                if messages is None:
                    messages = []
                if not isinstance(messages, (list, tuple)) or not all(isinstance(m, str) for m in messages):
                    raise TypeError(f"dedup check {name} must return a list of strings, got {messages!r}")
                reasons.extend({"check": "custom", "name": name, "message": message} for message in messages)
            if not reasons:
                for key in keys:
                    kept_exact.setdefault(key, index)
                kept_pool.append((row_ref(index), row_reps[index]))
                kept_records.append(record)
            decisions.append(Decision(flagged=bool(reasons), reasons=reasons))
        return decisions

    def trace(self, decision: Decision) -> dict:
        return {
            "flagged": decision.flagged,
            "action": self.config.action if decision.flagged else "keep",
            "checks": self.enabled_checks(),
            "reasons": decision.reasons,
        }

    def enabled_checks(self) -> list[str]:
        """What every row was checked for (so a trace never hides a skipped check)."""
        config = self.config
        enabled = []
        for scope, prefix in (("heldout", "heldout_"), ("dataset", "")):
            if config.scope in (scope, "both"):
                enabled += [f"{prefix}exact"] if config.exact else []
                enabled += [f"{prefix}near"] if config.near is not None else []
        enabled += [f"custom:{name}" for name, _ in self.checks]
        return enabled
