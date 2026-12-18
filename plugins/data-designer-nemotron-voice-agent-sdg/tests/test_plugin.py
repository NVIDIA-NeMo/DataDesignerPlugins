# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

import data_designer.config as dd
from data_designer.engine.testing import assert_valid_plugin
from data_designer.plugins.plugin import PluginType
from data_designer.plugins.registry import PluginRegistry
from pydantic import ValidationError

from data_designer_nemotron_voice_agent_sdg.config import CritiqueAndRewriteColumnConfig, RepairUntilValidColumnConfig
from data_designer_nemotron_voice_agent_sdg.plugin import (
    critique_and_rewrite_plugin,
    repair_until_valid_plugin,
    simulated_conversation_plugin,
    staged_repair_plugin,
)


def no_errors(candidate, row):
    return []


class PluginTests(unittest.TestCase):
    def test_plugins_are_valid(self):
        assert_valid_plugin(repair_until_valid_plugin)
        assert_valid_plugin(critique_and_rewrite_plugin)
        assert_valid_plugin(staged_repair_plugin)
        assert_valid_plugin(simulated_conversation_plugin)

    def test_plugins_are_discovered_through_the_entry_point(self):
        names = PluginRegistry().get_plugin_names(PluginType.COLUMN_GENERATOR)
        self.assertIn("repair-until-valid", names)
        self.assertIn("critique-and-rewrite", names)
        self.assertIn("staged-repair", names)
        self.assertIn("simulated-conversation", names)


class RepairConfigTests(unittest.TestCase):
    def test_required_columns_come_from_templates_and_depends_on(self):
        config = RepairUntilValidColumnConfig(
            name="obj",
            model_alias="m",
            prompt="About {{ topic }}",
            system_prompt="Style {{ style }}",
            repair_prompt="{{ prompt }} {{ errors }} {{ hint }}",
            depends_on=["extra"],
        )
        self.assertEqual(config.required_columns, ["extra", "hint", "style", "topic"])
        self.assertEqual(config.side_effect_columns, ["obj__repair_trace"])
        self.assertEqual(config.get_model_aliases(), ["m"])

    def test_callables_may_be_import_strings_and_serialize_by_name(self):
        config = RepairUntilValidColumnConfig(
            name="obj", model_alias="m", prompt="x", validators=[no_errors, "json:loads"], parser="json:loads"
        )
        dumped = config.model_dump(mode="json")
        self.assertEqual(dumped["validators"], ["no_errors", "json:loads"])
        self.assertEqual(dumped["parser"], "json:loads")


class CritiqueConfigTests(unittest.TestCase):
    def test_exactly_one_verdict_source(self):
        common = dict(
            name="c", target_column="obj", judge_model_alias="j", model_alias="m", judge_prompt="{{ candidate }}"
        )
        with self.assertRaises(ValidationError):
            CritiqueAndRewriteColumnConfig(**common)
        with self.assertRaises(ValidationError):
            CritiqueAndRewriteColumnConfig(
                **common, scores=[dd.Score(name="q", description="d", options={1: "bad", 5: "good"})]
            )
        config = CritiqueAndRewriteColumnConfig(**common, verdict_fn="json:loads")
        self.assertEqual(config.required_columns, ["obj"])
        self.assertEqual(config.get_model_aliases(), ["j", "m"])
        self.assertEqual(config.side_effect_columns, ["c__critique_trace"])


if __name__ == "__main__":
    unittest.main()
