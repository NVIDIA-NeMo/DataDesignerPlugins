# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a small Data Designer config against the offline stub endpoint."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable

import data_designer.config as dd
import pandas as pd
from data_designer.interface import DataDesigner

from data_designer_nemotron_voice_agent_sdg.testing import StubEndpoint


def run(
    columns: list,
    responder: Callable[[list[dict]], str],
    seed: dict[str, list] | None = None,
    num_records: int = 1,
    run_config: dd.RunConfig | None = None,
) -> tuple[list[dict], StubEndpoint]:
    seed = seed or {"topic": ["apples"]}
    with tempfile.TemporaryDirectory() as home, StubEndpoint(responder) as stub:
        os.environ["DATA_DESIGNER_HOME"] = home
        builder = dd.DataDesignerConfigBuilder(
            model_configs=[
                dd.ModelConfig(
                    alias=alias,
                    model=alias,
                    provider="stub",
                    inference_parameters=dd.ChatCompletionInferenceParams(max_parallel_requests=1),
                )
                for alias in ("generator", "judge")
            ]
        )
        builder.with_seed_dataset(
            dd.DataFrameSeedSource(df=pd.DataFrame(seed)), sampling_strategy=dd.SamplingStrategy.ORDERED
        )
        for column in columns:
            builder.add_column(column)
        designer = DataDesigner(
            artifact_path=os.path.join(home, "artifacts"),
            model_providers=[dd.ModelProvider(name="stub", endpoint=stub.url, provider_type="openai", api_key="x")],
        )
        designer.set_run_config(run_config or dd.RunConfig(display_tui=False))
        result = designer.preview(builder, num_records=num_records)
        return result.dataset.to_dict(orient="records"), stub
