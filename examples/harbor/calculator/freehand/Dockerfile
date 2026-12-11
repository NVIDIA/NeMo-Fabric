# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM python:3.12-slim-bookworm
COPY wheels /tmp/fabric-wheels
RUN pip install --no-cache-dir /tmp/fabric-wheels/*.whl 'freehand-ai==0.1.2' \
    && pip check \
    && rm -rf /tmp/fabric-wheels
COPY calculator.py /app/calculator.py
WORKDIR /app
