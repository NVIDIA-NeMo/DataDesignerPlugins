# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""dedup-filter: the decisions (offline, no Data Designer run) and the processor in a
Data Designer preview against the offline stub endpoint."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import data_designer.config as dd
import pandas as pd
from data_designer.engine.testing import assert_valid_plugin
from data_designer.interface import DataDesigner
from data_designer.plugins.plugin import PluginType
from data_designer.plugins.registry import PluginRegistry
from pydantic import ValidationError

from data_designer_nemotron_voice_agent_sdg.config import DedupFilterProcessorConfig
from data_designer_nemotron_voice_agent_sdg.dedup import DedupFilter, load_heldout
from data_designer_nemotron_voice_agent_sdg.plugin import dedup_filter_plugin
from data_designer_nemotron_voice_agent_sdg.testing import StubEndpoint

HELDOUT = [
    {"id": "h1", "question": "How do I reset my password?"},
    {"id": "h2", "question": "Where can I download the quarterly report?"},
]


def heldout_records():
    return HELDOUT


def decide(records, held=None, embedder=None, **config):
    config.setdefault("name", "dedup")
    dedup = DedupFilter(DedupFilterProcessorConfig(**config), heldout=held, embedder=embedder)
    return dedup, dedup.decide(records)


def checks_of(decision):
    return [reason["check"] for reason in decision.reasons]


class ExactTests(unittest.TestCase):
    def test_normalized_repeat_is_flagged_and_the_first_is_kept(self):
        records = [{"q": "Reset my password"}, {"q": "  reset   MY password "}, {"q": "Something else"}]
        _, decisions = decide(records, fields=["q"])
        self.assertEqual([d.flagged for d in decisions], [False, True, False])
        self.assertEqual(decisions[1].reasons[0]["check"], "exact")
        self.assertEqual(decisions[1].reasons[0]["match"], {"row": 0})


class NearTests(unittest.TestCase):
    def test_token_jaccard_at_or_above_the_threshold(self):
        records = [
            {"q": "how do I reset my account password"},
            {"q": "how do I reset my account password today"},  # 7/8 words shared
            {"q": "where is the nearest store"},
        ]
        _, decisions = decide(records, fields=["q"], near={"threshold": 0.875})
        self.assertEqual([d.flagged for d in decisions], [False, True, False])
        reason = decisions[1].reasons[0]
        self.assertEqual((reason["check"], reason["similarity"], reason["threshold"]), ("near", 0.875, 0.875))
        _, decisions = decide(records, fields=["q"], near={"threshold": 0.9})
        self.assertFalse(decisions[1].flagged)

    def test_embedding_cosine_through_an_embedder(self):
        vectors = {"cat": [1.0, 0.0], "kitten": [0.95, 0.05], "car": [0.0, 1.0]}
        calls = []

        def embedder(texts):
            calls.append(texts)
            return [vectors[text] for text in texts]

        records = [{"q": "cat"}, {"q": "kitten"}, {"q": "car"}]
        near = {"method": "embedding", "model_alias": "embedder", "threshold": 0.95, "embedding_batch_size": 2}
        _, decisions = decide(records, embedder=embedder, fields=["q"], exact=False, near=near)
        self.assertEqual([d.flagged for d in decisions], [False, True, False])
        self.assertEqual(calls, [["cat", "kitten"], ["car"]])


class HeldoutTests(unittest.TestCase):
    def test_exact_and_near_leakage_from_a_file_with_a_field_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "heldout.jsonl"
            path.write_text("".join(json.dumps(record) + "\n" for record in HELDOUT))
            config = DedupFilterProcessorConfig(
                name="dedup",
                fields=["text"],
                near={"threshold": 0.8},
                heldout={"path": str(path), "field_map": {"text": "question"}, "id_field": "id"},
            )
            heldout = load_heldout(config)
        records = [
            {"text": "how do I RESET my password?"},
            {"text": "WHERE can I download the quarterly report?"},
            {"text": "where can i download the annual quarterly report"},
            {"text": "Is the store open on Sunday?"},
        ]
        decisions = DedupFilter(config, heldout=heldout).decide(records)
        self.assertEqual(checks_of(decisions[0]), ["heldout_exact", "heldout_near"])
        self.assertEqual(decisions[0].reasons[0]["match"], {"heldout_index": 0, "heldout_id": "h1"})
        self.assertIn("heldout_exact", checks_of(decisions[1]))
        self.assertEqual(checks_of(decisions[2]), ["heldout_near"])
        self.assertFalse(decisions[3].flagged)


class CustomCheckTests(unittest.TestCase):
    def test_custom_checks_alone_are_a_valid_config(self):
        _, decisions = decide([{"q": "a"}], fields=["q"], exact=False, checks=[lambda row, context: ["no"]])
        self.assertTrue(decisions[0].flagged)


class ConfigRefusalTests(unittest.TestCase):
    def assertRefused(self, pattern, **config):
        config.setdefault("name", "dedup")
        config.setdefault("fields", ["q"])
        with self.assertRaisesRegex(ValidationError, pattern):
            DedupFilterProcessorConfig(**config)

    def test_bad_configs_are_refused(self):
        self.assertRefused("at least one column", fields=[])
        self.assertRefused("repeat a name", fields=["q", "q"])
        self.assertRefused("in \\(0, 1\\]", near={"threshold": 0})
        self.assertRefused("in \\(0, 1\\]", near={"threshold": 1.5})
        self.assertRefused("needs model_alias", near={"method": "embedding", "threshold": 0.9})
        self.assertRefused("embedding' only", near={"threshold": 0.9, "model_alias": "m"})
        self.assertRefused("not in fields", near={"threshold": 0.9, "fields": ["other"]})
        self.assertRefused("cover exactly", near={"threshold": {"other": 0.9}})
        self.assertRefused("exactly one of path or loader", heldout={})
        self.assertRefused("exactly one of path or loader", heldout={"path": "a.jsonl", "loader": heldout_records})
        self.assertRefused("must be .jsonl", heldout={"path": "a.txt"})
        self.assertRefused("import string", heldout={"loader": "not a callable"})
        self.assertRefused("needs a heldout source", scope="both")
        self.assertRefused("scope is 'dataset'", heldout={"loader": heldout_records}, scope="dataset")
        self.assertRefused("no check is enabled", exact=False)
        self.assertRefused("Input should be", action="delete")
        self.assertRefused("Input should be", normalize=["lowercase"])
        self.assertRefused("import string", checks=["nope"])
        self.assertRefused("field_map keys", heldout={"loader": heldout_records, "field_map": {"x": "y"}})
        self.assertRefused("own columns", fields=["dedup__dedup_trace"])


class PluginTests(unittest.TestCase):
    def test_plugin_is_valid_and_discovered(self):
        assert_valid_plugin(dedup_filter_plugin)
        self.assertIn("dedup-filter", PluginRegistry().get_plugin_names(PluginType.PROCESSOR))


# --- through Data Designer ------------------------------------------------------

REPLIES = {"t1": "Reset your password", "t2": "reset  your PASSWORD", "t3": "Download the report", "t4": "Open hours"}


def responder(messages):
    prompt = messages[-1]["content"]
    return next(reply for topic, reply in REPLIES.items() if topic in prompt)


def preview(processor, *, embedder=None, embedding_alias=None, records=4):
    """Seed topics -> an llm-text reply column (the stub) -> the dedup-filter processor."""
    with tempfile.TemporaryDirectory() as home, StubEndpoint(responder, embedder=embedder) as stub:
        os.environ["DATA_DESIGNER_HOME"] = home
        models = [
            dd.ModelConfig(
                alias="generator",
                model="generator",
                provider="stub",
                inference_parameters=dd.ChatCompletionInferenceParams(max_parallel_requests=1),
            )
        ]
        if embedding_alias:
            models.append(
                dd.ModelConfig(
                    alias=embedding_alias,
                    model="embedder",
                    provider="stub",
                    inference_parameters=dd.EmbeddingInferenceParams(),
                )
            )
        builder = dd.DataDesignerConfigBuilder(model_configs=models)
        builder.with_seed_dataset(
            dd.DataFrameSeedSource(df=pd.DataFrame({"topic": list(REPLIES)[:records]})),
            sampling_strategy=dd.SamplingStrategy.ORDERED,
        )
        builder.add_column(dd.LLMTextColumnConfig(name="reply", model_alias="generator", prompt="Answer {{ topic }}"))
        builder.add_processor(processor)
        designer = DataDesigner(
            artifact_path=os.path.join(home, "artifacts"),
            model_providers=[dd.ModelProvider(name="stub", endpoint=stub.url, provider_type="openai", api_key="x")],
        )
        designer.set_run_config(dd.RunConfig(display_tui=False))
        result = designer.preview(builder, num_records=records)
        reports = {path.name: pd.read_parquet(path) for path in Path(home).rglob(f"{processor.name}.parquet")}
        return result.dataset, reports, stub


class ProcessorRunTests(unittest.TestCase):
    def test_flag_keeps_every_row_and_writes_the_trace(self):
        dataset, reports, _ = preview(DedupFilterProcessorConfig(name="dedup", fields=["reply"], id_column="topic"))
        self.assertEqual(len(dataset), 4)
        self.assertEqual(dataset["dedup__dedup_flagged"].tolist(), [False, True, False, False])
        trace = json.loads(dataset["dedup__dedup_trace"][1])
        self.assertEqual((trace["action"], trace["reasons"][0]["match"]), ("flag", {"row": 0, "id": "t1"}))
        self.assertEqual(json.loads(dataset["dedup__dedup_trace"][0])["action"], "keep")
        self.assertEqual(reports["dedup.parquet"]["dropped"].tolist(), [False] * 4)

    def test_drop_removes_flagged_rows_and_records_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "heldout.csv"
            pd.DataFrame([{"reply": "download the report"}]).to_csv(path, index=False)
            config = DedupFilterProcessorConfig(
                name="dedup", fields=["reply"], heldout={"path": str(path)}, action="drop"
            )
            dataset, reports, _ = preview(config)
        self.assertEqual(dataset["topic"].tolist(), ["t1", "t4"])
        report = reports["dedup.parquet"]
        self.assertEqual(report["dropped"].tolist(), [False, True, True, False])
        self.assertEqual(json.loads(report["record"][2])["topic"], "t3")
        self.assertEqual(json.loads(report["trace"][2])["reasons"][0]["check"], "heldout_exact")

    def test_an_embedding_alias_that_is_a_chat_model_is_refused(self):
        config = DedupFilterProcessorConfig(
            name="dedup", fields=["reply"], near={"method": "embedding", "model_alias": "generator", "threshold": 0.9}
        )
        with self.assertRaisesRegex(Exception, "needs an embedding model"):
            preview(config)


if __name__ == "__main__":
    unittest.main()
