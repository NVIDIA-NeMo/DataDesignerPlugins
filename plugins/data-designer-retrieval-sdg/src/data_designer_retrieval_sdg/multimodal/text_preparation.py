# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility imports for directory text preparation."""

from data_designer_retrieval_sdg.common.text_chunking import (
    TextTokenBudget as TextTokenBudget,
)
from data_designer_retrieval_sdg.common.text_chunking import (
    load_text_token_budget as load_text_token_budget,
)
from data_designer_retrieval_sdg.common.text_chunking import (
    prepare_text_chunks as prepare_text_chunks,
)
from data_designer_retrieval_sdg.common.text_chunking import (
    split_sentence as split_sentence,
)
from data_designer_retrieval_sdg.common.text_chunking import (
    tokenizer_fingerprint as tokenizer_fingerprint,
)
