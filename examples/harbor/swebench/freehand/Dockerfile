# syntax=docker/dockerfile:1@sha256:ecfaec9ed6d810b56388c508f4121597bfbba70d41a6dfeee4d8cad5f295fc32
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM ghcr.io/astral-sh/uv@sha256:3d868e555f8f1dbc324afa005066cd11e1053fc4743b9808ca8025283e65efa5 AS uv
FROM swebench/sweb.eval.x86_64.django_1776_django-13741:latest
COPY --from=uv /uv /usr/local/bin/uv
COPY wheels /tmp/fabric-wheels
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python
RUN uv python install 3.12 \
    && uv venv --python 3.12 /opt/nemo-fabric-venv \
    && uv pip install --python /opt/nemo-fabric-venv/bin/python \
        /tmp/fabric-wheels/*.whl 'freehand-ai==0.1.2' \
    && uv pip check --python /opt/nemo-fabric-venv/bin/python \
    && rm -rf /tmp/fabric-wheels
# Keep the benchmark's Python first for commands. Fabric uses its separate
# interpreter, so installing the adapter does not replace testbed dependencies.
ENV PATH=/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:/opt/nemo-fabric-venv/bin:/usr/local/bin:$PATH \
    ADAPTER_PYTHON=/opt/nemo-fabric-venv/bin/python
WORKDIR /testbed
