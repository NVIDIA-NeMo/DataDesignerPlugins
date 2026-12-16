# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sentence segmentation and token budgeting for retrieval documents."""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from importlib.metadata import version
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import nltk
from nltk.tokenize import sent_tokenize
from pydantic import BaseModel, Field, model_validator
from tokenizers.models import BPE
from transformers import AutoTokenizer, PreTrainedTokenizerBase, TokenizersBackend
from transformers.utils import cached_file


class TextChunkSettings(BaseModel):
    """Shared limits for one document. A missing strategy keeps legacy sentence packing."""

    chunk_strategy: Literal["hierarchical", "sentences", "none"] | None = None
    text_chunking: Literal["sentences", "none"] | None = None
    sentences_per_chunk: int | None = Field(default=None, ge=1)
    max_tokens_per_chunk: int | None = Field(default=None, ge=1)
    tokenizer: str = Field(default="nvidia/Nemotron-3.5-Embed-1B-BF16", min_length=1)
    reserved_tokens: int = Field(default=0, ge=0)
    split_oversized_sentences: bool = False
    passage_prefix: str | None = ""

    @property
    def strategy(self) -> str:
        """Return the effective strategy including the legacy spelling."""
        return self.chunk_strategy or self.text_chunking or "sentences"

    @model_validator(mode="after")
    def validate_limits(self) -> TextChunkSettings:
        """Reject conflicting strategies or impossible token limits."""
        if self.chunk_strategy and self.text_chunking and self.chunk_strategy != self.text_chunking:
            raise ValueError("text_chunking conflicts with chunk_strategy")
        if self.max_tokens_per_chunk is None:
            if self.strategy == "hierarchical" or self.reserved_tokens or self.split_oversized_sentences:
                raise ValueError(
                    "hierarchical packing, reserved_tokens and split_oversized_sentences require max_tokens_per_chunk"
                )
        elif self.reserved_tokens >= self.max_tokens_per_chunk:
            raise ValueError("reserved_tokens must be less than max_tokens_per_chunk")
        if self.strategy == "none" and self.split_oversized_sentences:
            raise ValueError("split_oversized_sentences cannot be used with whole-file chunking")
        return self

    def preparation_metadata(self, budget: TextTokenBudget | None) -> dict:
        """Describe effective settings and tokenizer assets for resume checks.

        Args:
            budget: Token counter used for this run.

        Returns:
            Stable JSON-compatible identity independent of the input directory.
        """
        return {
            "algorithm": "hierarchical-half-v1" if self.strategy == "hierarchical" else "legacy-v1",
            "chunk_strategy": self.strategy,
            "max_tokens_per_chunk": self.max_tokens_per_chunk,
            "sentences_per_chunk": self.sentences_per_chunk,
            "split_oversized_sentences": self.split_oversized_sentences,
            "reserved_tokens": self.reserved_tokens,
            "passage_prefix": budget.prefix if budget else self.passage_prefix,
            "tokenizer": self.tokenizer if budget else None,
            "nltk_version": version("nltk"),
            **(budget.metadata() if budget else {}),
        }


def ensure_nltk_punkt() -> None:
    """Download NLTK punkt tokeniser data if not already present."""
    for resource in ("tokenizers/punkt", "tokenizers/punkt_tab"):
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(resource.split("/")[-1], quiet=True)


def text_to_sentence_chunks(
    text: str,
    sentences_per_chunk: int = 5,
    doc_id: str | None = None,
    doc_path: str | None = None,
    chunk_id_offset: int = 0,
) -> list[dict]:
    """Chunk ``text`` into groups of sentences with metadata.

    Args:
        text: Input text to chunk.
        sentences_per_chunk: Sentences per chunk.
        doc_id: Optional document identifier for multi-doc bundles.
        doc_path: Optional document path for multi-doc bundles.
        chunk_id_offset: Offset for global chunk IDs when aggregating.

    Returns:
        List of chunk dicts with keys ``text``, ``start``, ``end``,
        ``sentence_count``, ``word_count``, ``chunk_id``,
        ``doc_chunk_index``, and optionally ``doc_id`` / ``doc_path``.
    """
    settings = TextChunkSettings(sentences_per_chunk=sentences_per_chunk)
    records = document_records(text, settings, None, Path(doc_path or "<text>"), chunk_id_offset=chunk_id_offset)
    for record in records:
        if doc_id is not None:
            record["doc_id"] = doc_id
        if doc_path is not None:
            record["doc_path"] = doc_path
    return records


@dataclass(frozen=True)
class TextTokenBudget:
    """Count untruncated text with a Hugging Face embedding tokenizer."""

    encoder: PreTrainedTokenizerBase
    maximum: int
    reserved: int
    tokenizer_sha256: str
    prefix: str = ""

    def count(self, text: str) -> int:
        """Count text, configured special tokens, and downstream overhead.

        Args:
            text: Exact text to be emitted as a retrieval unit.

        Returns:
            Total tokens charged against the configured maximum.
        """
        # Match the saved Mistral retrieval processor's control-token ownership
        # policy. The tokenizer normalizer removes the marker after special-token matching.
        if self.encoder.init_kwargs.get("nemo_control_token_escape_policy") == "mistral_retrieval_zwnj_prefix_v1":
            text = text.replace("[", "[\u200c").replace("<", "<\u200c")
        return (
            len(self.encoder.encode(self.prefix + text, add_special_tokens=True, truncation=False, padding=False))
            + self.reserved
        )

    def metadata(self) -> dict[str, str]:
        """Describe the tokenizer used to prepare sources for resume validation.

        Returns:
            Hash of the resolved tokenizer snapshot and tokenizer library versions.
        """
        return {
            "tokenizer_sha256": self.tokenizer_sha256,
            "tokenizers_version": version("tokenizers"),
            "transformers_version": version("transformers"),
        }


def tokenizer_fingerprint(encoder: PreTrainedTokenizerBase) -> str:
    """Hash a saved snapshot of the loaded tokenizer and its configuration.

    Args:
        encoder: Resolved tokenizer with padding and truncation disabled.

    Returns:
        SHA-256 digest covering the tokenizer assets and wrapper configuration.
    """
    with TemporaryDirectory() as directory:
        root = Path(directory)
        encoder.save_pretrained(root)
        hashes = {
            path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*"))
            if path.is_file()
        }
    return sha256(json.dumps(hashes, sort_keys=True).encode("utf-8")).hexdigest()


def resolve_passage_prefix(config: TextChunkSettings) -> str:
    """Resolve the saved document prompt when the recipe inherits its processor settings.

    Args:
        config: Tokenizer location and optional explicit formatting override.

    Returns:
        The counting prefix, including one separator for checkpoint prompts.
        An explicit empty string disables the prompt.
    """
    if config.passage_prefix is not None:
        return config.passage_prefix
    path = cached_file(
        config.tokenizer, "config_sentence_transformers.json", _raise_exceptions_for_missing_entries=False
    )
    metadata = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
    if not isinstance(metadata, dict) or not isinstance(metadata.get("prompts", {}), dict):
        raise ValueError("config_sentence_transformers.json must contain a prompts mapping")
    prompt = metadata.get("prompts", {}).get("document")
    if prompt is None:
        prompt = "passage:"  # Default of the native retrieval processor.
    if not isinstance(prompt, str):
        raise ValueError("Sentence Transformers document prompt must be a string")
    prefix = prompt.rstrip(" ")
    return prefix + " " if prefix else ""


def load_text_token_budget(config: TextChunkSettings) -> TextTokenBudget | None:
    """Load a fast tokenizer from a Hugging Face model ID or local directory.

    Args:
        config: Validated source-directory settings.

    Returns:
        Token budget, or None when token limits are disabled.

    Raises:
        ValueError: The tokenizer cannot be loaded, lacks a fast backend, or
            enables BPE dropout.
    """
    if config.max_tokens_per_chunk is None:
        return None
    try:
        try:
            encoder = AutoTokenizer.from_pretrained(config.tokenizer, use_fast=True, trust_remote_code=False)
        except AttributeError as exc:
            # Transformers can fail parsing llama_bidirec rope settings before
            # loading its standalone fast tokenizer. No model config is needed.
            if "max_position_embeddings" not in str(exc):
                raise
            encoder = TokenizersBackend.from_pretrained(config.tokenizer)
        if not encoder.is_fast:
            raise ValueError("a fast tokenizer is required for original-text offsets")
        backend = encoder.backend_tokenizer
        if isinstance(backend.model, BPE) and backend.model.dropout not in (None, 0.0):
            raise ValueError("BPE dropout must be null or 0 for deterministic token limits and resume")
        backend.no_truncation()
        backend.no_padding()
        fingerprint = tokenizer_fingerprint(encoder)
    except Exception as exc:
        raise ValueError(f"Cannot load source_directory.tokenizer {config.tokenizer}: {exc}") from exc
    return TextTokenBudget(
        encoder, config.max_tokens_per_chunk, config.reserved_tokens, fingerprint, resolve_passage_prefix(config)
    )


def split_sentence(text: str, budget: TextTokenBudget, path: Path) -> list[str]:
    """Split an oversized sentence using verified original-text substrings.

    Token offsets suggest boundaries; each actual substring is encoded again.
    Decoding token slices could change normalized text or corrupt Unicode, so
    all output is sliced from the original string instead. Offset candidates
    are computed once to avoid encoding the entire remainder on every split.

    Args:
        text: One sentence that exceeds the budget.
        budget: Token counter and cap, including overhead.
        path: Source filename for error reporting.

    Returns:
        Ordered nonempty pieces that each fit the budget.

    Raises:
        ValueError: The budget cannot fit a nonempty text prefix.
    """
    offsets = budget.encoder(
        text, add_special_tokens=False, truncation=False, padding=False, return_offsets_mapping=True
    )["offset_mapping"]
    ends = sorted({end for _, end in offsets if end > 0})
    chunks = []
    start = 0
    while start < len(text):
        if text[start].isspace():
            start += 1
            continue
        first = bisect_right(ends, start)
        candidates = ends[first : first + budget.maximum - budget.reserved]
        # A single Unicode character remains a candidate when token offsets
        # span larger strings. Never emit a partial UTF-8 byte sequence.
        candidates = sorted({start + 1, *candidates}, reverse=True)
        for end in candidates:
            piece = text[start:end].strip()
            if piece and budget.count(piece) <= budget.maximum:
                chunks.append(piece)
                start = end
                break
        else:
            raise ValueError(
                f"Cannot split source text {path} within max_tokens_per_chunk={budget.maximum}: "
                "no nonempty prefix fits including special and reserved tokens; increase the budget"
            )
    return chunks


@dataclass(frozen=True)
class Chunk:
    """Text and half-open character offsets into the original document."""

    text: str
    start: int
    end: int
    sentences: int
    first_paragraph: int
    last_paragraph: int
    fragment: bool = False

    def append(self, other: Chunk, source: str, hierarchical: bool) -> Chunk:
        """Join adjacent chunks using the strategy's whitespace convention.

        Args:
            other: Next complete sentence or paragraph.
            source: Original document.
            hierarchical: Retain within-paragraph whitespace and blank lines.

        Returns:
            A candidate whose exact text can be measured before committing.
        """
        separator = " "
        if hierarchical:
            separator = "\n\n" if self.last_paragraph != other.first_paragraph else source[self.end : other.start]
        return Chunk(
            self.text + separator + other.text,
            self.start,
            other.end,
            self.sentences + other.sentences,
            self.first_paragraph,
            other.last_paragraph,
        )


@dataclass
class ChunkStatistics:
    """Accumulate a bounded histogram during preparation, without a second input pass."""

    tokens: Counter[int] = field(default_factory=Counter)
    paragraphs: int = 0
    split_paragraphs: int = 0
    oversized_sentences: int = 0

    def summary(self) -> dict:
        """Return nearest-rank percentiles and counts for processed documents."""
        total = sum(self.tokens.values())
        result = {}
        cumulative = 0
        for size, count in sorted(self.tokens.items()):
            cumulative += count
            for percentile in (50, 95, 99, 100):
                if cumulative >= ceil(total * percentile / 100):
                    result.setdefault(f"p{percentile}", size)
        return {
            "token_percentiles": result,
            "paragraphs": self.paragraphs,
            "paragraph_split_rate": self.split_paragraphs / self.paragraphs if self.paragraphs else 0.0,
            "oversized_sentences": self.oversized_sentences,
            "measured_chunks": total,
        }


def _paragraphs(text: str) -> list[list[Chunk]]:
    """Locate Punkt sentences in order without normalizing their Unicode offsets."""
    ensure_nltk_punkt()
    result = []
    cursor = 0
    for raw in re.split(r"\n\s*\n+", text):
        paragraph = raw.strip()
        if not paragraph:
            continue
        group = []
        for sentence in sent_tokenize(paragraph):
            start = text.index(sentence, cursor)
            cursor = start + len(sentence)
            group.append(Chunk(sentence, start, cursor, 1, len(result), len(result)))
        if group:
            result.append(group)
    return result


def _fits(chunk: Chunk, config: TextChunkSettings, budget: TextTokenBudget | None) -> bool:
    """Check both limits against the exact candidate."""
    return (config.sentences_per_chunk is None or chunk.sentences <= config.sentences_per_chunk) and (
        budget is None or budget.count(chunk.text) <= budget.maximum
    )


def _fragments(sentence: Chunk, budget: TextTokenBudget, path: Path) -> list[Chunk]:
    """Map verified pieces back to the document, including repeated substrings."""
    result = []
    cursor = 0
    for piece in split_sentence(sentence.text, budget, path):
        start = sentence.text.index(piece, cursor)
        cursor = start + len(piece)
        result.append(
            Chunk(
                piece,
                sentence.start + start,
                sentence.start + cursor,
                0,
                sentence.first_paragraph,
                sentence.last_paragraph,
                True,
            )
        )
    return result


def pack_document(
    text: str,
    config: TextChunkSettings,
    budget: TextTokenBudget | None,
    path: Path,
    statistics: ChunkStatistics | None = None,
) -> list[Chunk]:
    """Pack a single document into bounded, non-overlapping passages.

    Args:
        text: Original decoded document.
        config: Effective strategy and limits.
        budget: Reusable counter when a token cap is enabled.
        path: Source filename for errors.
        statistics: Optional run-level accumulator.

    Returns:
        Ordered passages with source offsets.

    Raises:
        ValueError: A required budget is absent or content cannot fit.
    """
    if config.max_tokens_per_chunk is not None and budget is None:
        raise ValueError("Token-capped chunking requires a loaded budget")
    if not text.strip():
        return []
    stats = statistics if statistics is not None else ChunkStatistics()
    if config.strategy == "none":
        content = text.strip()
        if budget and (count := budget.count(content)) > budget.maximum:
            raise ValueError(
                f"Source text {path} uses {count} tokens including special and reserved tokens, exceeding "
                f"max_tokens_per_chunk={budget.maximum}; use text_chunking: sentences or increase the budget"
            )
        start = text.index(content)
        chunks = [Chunk(content, start, start + len(content), 0, 0, 0)]
    else:
        groups = _paragraphs(text)
        stats.paragraphs += len(groups)
        chunks = _pack_groups(text, groups, config, budget, path, stats)
        stats.split_paragraphs += len(
            {a.last_paragraph for a, b in zip(chunks, chunks[1:]) if a.last_paragraph == b.first_paragraph}
        )
    if budget:
        stats.tokens.update(budget.count(chunk.text) for chunk in chunks)
    return chunks


def _pack_groups(
    text: str,
    groups: list[list[Chunk]],
    config: TextChunkSettings,
    budget: TextTokenBudget | None,
    path: Path,
    stats: ChunkStatistics,
) -> list[Chunk]:
    """Try whole paragraphs first and fall back to sentences, then verified token fragments."""
    chunks = []
    pending = None
    hierarchical = config.strategy == "hierarchical"
    for group in groups:
        if hierarchical and budget:
            first, last = group[0], group[-1]
            paragraph = Chunk(
                text[first.start : last.end],
                first.start,
                last.end,
                len(group),
                first.first_paragraph,
                last.last_paragraph,
            )
            candidate = pending.append(paragraph, text, True) if pending else paragraph
            if _fits(candidate, config, budget):
                pending = candidate
                continue
            if pending and _fits(paragraph, config, budget):
                # Preserve the whole paragraph unless a small preceding chunk can take a sentence.
                if 2 * budget.count(pending.text) >= budget.maximum or not _fits(
                    pending.append(first, text, True), config, budget
                ):
                    chunks.append(pending)
                    pending = paragraph
                    continue
        for sentence in group:
            if pending:
                candidate = pending.append(sentence, text, hierarchical)
                if _fits(candidate, config, budget):
                    pending = candidate
                    continue
                chunks.append(pending)
                pending = None
            if budget and (count := budget.count(sentence.text)) > budget.maximum:
                if not config.split_oversized_sentences:
                    raise ValueError(
                        f"Sentence in source text {path} uses {count} tokens including special and reserved tokens, "
                        f"exceeding max_tokens_per_chunk={budget.maximum}; increase the budget or explicitly set "
                        "split_oversized_sentences: true"
                    )
                stats.oversized_sentences += 1
                chunks.extend(_fragments(sentence, budget, path))
            else:
                pending = sentence
    if pending:
        chunks.append(pending)
    return chunks


def document_records(
    text: str,
    config: TextChunkSettings,
    budget: TextTokenBudget | None,
    path: Path,
    doc_id: str | None = None,
    chunk_id_offset: int = 0,
    statistics: ChunkStatistics | None = None,
) -> list[dict]:
    """Convert chunks into Text QA records with word positions relative to the source.

    Args:
        text: Original decoded document.
        config: Effective chunking settings.
        budget: Optional reusable token counter.
        path: Source filename.
        doc_id: Relative path for bundles.
        chunk_id_offset: Number of preceding chunks in the bundle.
        statistics: Optional run-level accumulator.

    Returns:
        Numbered records. Fragments of one word share its original word position.
    """
    records = []
    words = [match.end() for match in re.finditer(r"\S+", text)]
    for index, chunk in enumerate(pack_document(text, config, budget, path, statistics), 1):
        start = bisect_right(words, chunk.start)
        count = len(chunk.text.split())
        record = {
            "text": chunk.text,
            "start": start,
            "end": start + count,
            "word_count": count,
            "sentence_count": chunk.sentences,
            "chunk_id": chunk_id_offset + index,
            "doc_chunk_index": index,
        }
        if doc_id is not None:
            record.update(doc_id=doc_id, doc_path=str(path))
        if budget or config.strategy != "sentences":
            record.update(char_start=chunk.start, char_end=chunk.end, sentence_fragment=chunk.fragment)
        records.append(record)
    return records


def prepare_text_chunks(text: str, config: TextChunkSettings, budget: TextTokenBudget | None, path: Path) -> list[str]:
    """Return prepared passage text through the legacy directory API.

    Args:
        text: Original document.
        config: Strategy and limits.
        budget: Optional reusable token counter.
        path: Source filename.

    Returns:
        Passage strings in document order.
    """
    return [chunk.text for chunk in pack_document(text, config, budget, path)]
