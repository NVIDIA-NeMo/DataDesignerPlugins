# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the installed distribution, including its generated console script."""

import shutil
import subprocess
import sysconfig
from importlib.metadata import distribution
from pathlib import Path

import yaml
from data_designer.engine.testing.utils import assert_valid_plugin


def test_installed_retrieval_plugins() -> None:
    """Load all three registrations from this distribution's own metadata."""
    package = distribution("data-designer-retrieval-sdg")
    entries = package.entry_points.select(group="data_designer.plugins")
    assert {"document-chunker", "embedding-dedup", "retrieval-structured"} <= entries.names
    for entry in entries:
        assert_valid_plugin(entry.load())


def test_installed_conversion_cli(tmp_path: Path) -> None:
    """Check Pydantic CLI override handling without inputs or model credentials."""
    executable = shutil.which("data-designer-retrieval-sdg", path=sysconfig.get_path("scripts"))
    assert executable is not None
    result = subprocess.run(
        [executable, "convert", "--seed", "7", "--print-resolved-config"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert yaml.safe_load(result.stdout)["seed"] == 7
