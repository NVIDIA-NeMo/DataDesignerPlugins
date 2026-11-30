# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM python:3.13-slim-bookworm@sha256:f0fa218d5b06f9b9235024fa061cde2cb141f726de52134471053d2d9b5324a3

ARG TARGETARCH
RUN set -eu; \
    apt-get update; \
    apt-get install -y --no-install-recommends ca-certificates curl git procps ripgrep; \
    rm -rf /var/lib/apt/lists/*; \
    case "$TARGETARCH" in \
      amd64) asset=x64-baseline; digest=563b5d663637226b6e3bb4bb6803281bc39b0d2cd88db06d674b6420aab009b0 ;; \
      arm64) asset=arm64; digest=9d10185acdb72336e086e699ca363a6065f410fd3c1caed0dc8046e95ac06ccb ;; \
      *) echo "Unsupported Docker architecture $TARGETARCH" >&2; exit 1 ;; \
    esac; \
    curl -fLSs --retry 3 "https://github.com/anomalyco/opencode/releases/download/v2.3.2/opencode-linux-$asset.tar.gz" \
      -o /tmp/opencode.tar.gz; \
    printf '%s  %s\n' "$digest" /tmp/opencode.tar.gz | sha256sum -c -; \
    tar -xzf /tmp/opencode.tar.gz -C /usr/local/bin opencode; \
    rm /tmp/opencode.tar.gz; \
    sha256sum /usr/local/bin/opencode | cut -d ' ' -f 1 > /usr/local/share/opencode.sha256
