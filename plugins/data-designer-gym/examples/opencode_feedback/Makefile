# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

.PHONY: run image

IMAGE ?= data-designer-gym-feedback:demo
GYM_PYTHON ?= $(GYM_ROOT)/.venv/bin/python
PLUGIN_PYTHON ?= ../../../../.venv/bin/python

image:
	docker build --tag "$(IMAGE)" .

run: image
	@test -n "$(GYM_ROOT)" && test -x "$(GYM_PYTHON)" && test -x "$(PLUGIN_PYTHON)"
	PYTHONPATH="$(GYM_ROOT)" "$(GYM_PYTHON)" smoke.py --gym-root "$(GYM_ROOT)" --plugin-python "$(PLUGIN_PYTHON)" --image "$(IMAGE)"
