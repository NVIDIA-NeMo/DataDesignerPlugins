# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The plugin is benchmark-agnostic: no file of the package names a benchmark or domain."""

import re
import unittest
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1]
# Spelled so this file does not match itself.
NAMES = ("e" + "va", "air" + "line", "t" + "au", "it" + "sm", "medical" + "_hr", "service" + "now", "too" + "lshop")
PATTERN = re.compile(r"\b(" + "|".join(NAMES) + r")\b", re.IGNORECASE)


class NoBenchmarkNameTests(unittest.TestCase):
    def test_no_file_names_a_benchmark(self):
        hits = []
        for path in sorted(PLUGIN.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or ".egg-info" in str(path):
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for number, line in enumerate(text.splitlines(), 1):
                hits.extend(f"{path.relative_to(PLUGIN)}:{number}: {m.group(0)}" for m in PATTERN.finditer(line))
        self.assertEqual(hits, [], "\n".join(hits))


if __name__ == "__main__":
    unittest.main()
