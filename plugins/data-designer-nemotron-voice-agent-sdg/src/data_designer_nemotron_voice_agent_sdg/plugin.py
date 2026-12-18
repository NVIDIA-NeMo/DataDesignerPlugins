# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from data_designer.plugins.plugin import Plugin, PluginType

repair_until_valid_plugin = Plugin(
    config_qualified_name="data_designer_nemotron_voice_agent_sdg.config.RepairUntilValidColumnConfig",
    impl_qualified_name="data_designer_nemotron_voice_agent_sdg.impl.RepairUntilValidColumnGenerator",
    plugin_type=PluginType.COLUMN_GENERATOR,
)

critique_and_rewrite_plugin = Plugin(
    config_qualified_name="data_designer_nemotron_voice_agent_sdg.config.CritiqueAndRewriteColumnConfig",
    impl_qualified_name="data_designer_nemotron_voice_agent_sdg.impl.CritiqueAndRewriteColumnGenerator",
    plugin_type=PluginType.COLUMN_GENERATOR,
)

staged_repair_plugin = Plugin(
    config_qualified_name="data_designer_nemotron_voice_agent_sdg.config.StagedRepairColumnConfig",
    impl_qualified_name="data_designer_nemotron_voice_agent_sdg.impl.StagedRepairColumnGenerator",
    plugin_type=PluginType.COLUMN_GENERATOR,
)

dedup_filter_plugin = Plugin(
    config_qualified_name="data_designer_nemotron_voice_agent_sdg.config.DedupFilterProcessorConfig",
    impl_qualified_name="data_designer_nemotron_voice_agent_sdg.impl.DedupFilterProcessor",
    plugin_type=PluginType.PROCESSOR,
)

simulated_conversation_plugin = Plugin(
    config_qualified_name="data_designer_nemotron_voice_agent_sdg.config.SimulatedConversationColumnConfig",
    impl_qualified_name="data_designer_nemotron_voice_agent_sdg.impl.SimulatedConversationColumnGenerator",
    plugin_type=PluginType.COLUMN_GENERATOR,
)
