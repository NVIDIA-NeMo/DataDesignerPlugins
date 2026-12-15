# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline boundary and cross-reader contracts for hierarchical chunking."""

import json
from pathlib import Path

import pytest
from data_designer.engine.secret_resolver import PlaintextResolver
from test_source_token_budget import save_embedding_tokenizer
from tokenizers import Tokenizer

from data_designer_retrieval_sdg.multimodal import SourceDirectoryConfig
from data_designer_retrieval_sdg.multimodal.source_directory import load_directory_sources
from data_designer_retrieval_sdg.text_qa.generation import run_generation
from data_designer_retrieval_sdg.text_qa.run_config import GenerationRunConfig
from data_designer_retrieval_sdg.text_qa.seed_reader import DocumentChunkerSeedReader
from data_designer_retrieval_sdg.text_qa.seed_source import DocumentChunkerSeedSource


def read_seed(settings: dict):
    """Read one row via the public batching API."""
    reader = DocumentChunkerSeedReader()
    reader.attach(DocumentChunkerSeedSource(**settings), PlaintextResolver())
    return (
        reader.create_batch_reader(batch_size=1, index_range=None, shuffle=False)
        .read_next_batch()
        .to_pandas()
        .iloc[0]
        .to_dict()
    )


@pytest.fixture
def settings(tmp_path: Path) -> dict:
    """Prepare an isolated word tokenizer and a six-token budget."""
    directory = tmp_path / "docs"
    directory.mkdir()
    return dict(
        path=str(directory),
        chunk_strategy="hierarchical",
        max_tokens_per_chunk=6,
        tokenizer=save_embedding_tokenizer(tmp_path, specials=False),
        split_oversized_sentences=True,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("One two three.\n\nFour five. Six seven.", ["One two three.", "Four five. Six seven."]),
        ("One two.\n\nThree four. Five six seven.", ["One two.\n\nThree four.", "Five six seven."]),
        ("One.\n\nTwo three four five six seven.", ["One.", "Two three four five six seven."]),
        ("One.\nTwo.\n \n\nThree four five six.", ["One.\nTwo.\n\nThree four five six."]),
        ("One two. Three four five six. Seven eight.", ["One two. Three four five six.", "Seven eight."]),
        ("One two three four five six seven.", ["One two three four five six", "seven."]),
    ],
)
def test_reader_parity(settings, text, expected):
    path = Path(settings["path"]) / "input.txt"
    path.write_text(text)
    sources, manifest = load_directory_sources(SourceDirectoryConfig(**settings))
    row = read_seed(settings)
    assert [s.text for s in sources] == [chunk["text"] for chunk in row["chunks"]] == expected
    assert manifest["chunk_statistics"]["token_percentiles"]["p100"] <= 6
    assert manifest["source_preparation"]["algorithm"] == "hierarchical-half-v1"
    for record, span in zip(row["chunks"], manifest["source_spans"]["input.txt"]):
        assert all(record[key] == value for key, value in span.items())


def test_prefix_special_reserve_and_ceiling(settings, tmp_path):
    settings.update(tokenizer=save_embedding_tokenizer(tmp_path), passage_prefix="passage: ", reserved_tokens=1)
    (Path(settings["path"]) / "input.txt").write_text("One two. Three four. Five six.")
    sources, manifest = load_directory_sources(SourceDirectoryConfig(**settings))
    assert [s.text for s in sources] == ["One two.", "Three four.", "Five six."]
    assert manifest["source_preparation"]["passage_prefix"] == "passage: "
    assert manifest["chunk_statistics"]["paragraph_split_rate"] == 1.0
    assert manifest["chunk_statistics"]["token_percentiles"]["p50"] == 6
    settings.update(max_tokens_per_chunk=100, sentences_per_chunk=2)
    assert [c["sentence_count"] for c in read_seed(settings)["chunks"]] == [2, 1]


def test_unbroken_unicode_and_bundle_offsets(settings, tmp_path):
    settings.update(tokenizer=save_embedding_tokenizer(tmp_path, byte_level=True, specials=False))
    text = "é🙂" * 90
    for name in ("a.txt", "b.txt"):
        (Path(settings["path"]) / name).write_text(text)
    row = read_seed(dict(settings, multi_doc=True, num_sections=2))
    assert len(row["chunks"]) == 180
    for i, chunk in enumerate(row["chunks"]):
        assert chunk["text"] == text[chunk["char_start"] : chunk["char_end"]] == "é🙂"
        assert chunk["chunk_id"] == i + 1 and chunk["doc_chunk_index"] == i % 90 + 1
        assert chunk["doc_id"] == ("a.txt" if i < 90 else "b.txt")
        assert chunk["start"] == 0 and chunk["end"] == 1
        assert chunk["sentence_fragment"] and chunk["sentence_count"] == 0
    assert "Segment 91 [Doc: b.txt]" in row["sections_structured"][1]
    _, manifest = load_directory_sources(SourceDirectoryConfig(**settings))
    assert manifest["chunk_statistics"]["oversized_sentences"] == 2


def test_oversized_sentence_error_and_alias_conflict(settings):
    (Path(settings["path"]) / "input.txt").write_text("One two three four five six seven.")
    with pytest.raises(ValueError, match=r"input.txt uses 7 tokens.*max_tokens_per_chunk=6"):
        load_directory_sources(SourceDirectoryConfig(**dict(settings, split_oversized_sentences=False)))
    for model in (DocumentChunkerSeedSource, SourceDirectoryConfig):
        with pytest.raises(ValueError, match="conflicts"):
            model(**settings, text_chunking="sentences")
        with pytest.raises(ValueError, match="require max_tokens"):
            model(**dict(settings, max_tokens_per_chunk=None, split_oversized_sentences=False))


def test_resume_checks_assets_before_model_requests(settings, tmp_path):
    source = DocumentChunkerSeedSource(**settings)
    cfg = GenerationRunConfig(
        seed_source=source,
        dataset_name="sample",
        num_records=1,
        output_dir=tmp_path / "output",
        artifact_path=tmp_path / "runs",
        model_providers=[],
        resume="always",
    )
    dataset = cfg.artifact_path / "sample"
    dataset.mkdir(parents=True)
    (dataset / "partial").touch()
    metadata = cfg.artifact_path / ".retrieval_sdg_runs/sample"
    metadata.mkdir(parents=True)
    (metadata / "chunking.json").write_text(json.dumps(source.preparation_metadata(source.budget)))
    path = Path(source.tokenizer) / "tokenizer.json"
    encoder = Tokenizer.from_file(str(path))
    encoder.add_tokens(["new_token"])
    encoder.save(str(path))
    with pytest.raises(ValueError, match="Cannot resume"):
        run_generation(cfg)


def test_inherit_checkpoint_document_prompt_once(settings):
    """Count a nonstandard saved prompt with one separator, keeping stored evidence raw."""
    (Path(settings["path"]) / "input.txt").write_text("One two. Three four five.")
    settings["passage_prefix"] = None
    config = SourceDirectoryConfig(**settings)
    path = Path(config.tokenizer) / "config_sentence_transformers.json"
    path.write_text(json.dumps({"prompts": {"document": "search document:   "}}))
    sources, manifest = load_directory_sources(config)
    assert [s.text for s in sources] == ["One two.", "Three four five."]
    assert manifest["source_preparation"]["passage_prefix"] == "search document: "
    assert manifest["chunk_statistics"]["token_percentiles"]["p100"] == 5
    assert [c["text"] for c in read_seed(settings)["chunks"]] == [s.text for s in sources]
    path.write_text(json.dumps({"prompts": {"document": "passage: "}}))
    sources, manifest = load_directory_sources(config)
    assert [s.text for s in sources] == ["One two. Three four five."]
    assert manifest["chunk_statistics"]["token_percentiles"]["p100"] == 6
    sources, manifest = load_directory_sources(SourceDirectoryConfig(**dict(settings, passage_prefix="")))
    assert manifest["chunk_statistics"]["token_percentiles"]["p100"] == 5


def test_standalone_fast_tokenizer_with_legacy_llama_config(settings, monkeypatch):
    """Load local assets when Transformers cannot parse the custom backbone config."""
    from unittest.mock import Mock

    from transformers import AutoTokenizer

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", Mock(side_effect=AttributeError("max_position_embeddings")))
    (Path(settings["path"]) / "input.txt").write_text("One two three four five six.")
    sources, manifest = load_directory_sources(SourceDirectoryConfig(**settings))
    assert len(sources) == 1
    assert manifest["chunk_statistics"]["token_percentiles"]["p100"] == 6
