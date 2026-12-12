# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep the OpenClaw native interface CI job in step with the adapter's pins."""

from __future__ import annotations

from pathlib import Path

import yaml
from nemo_fabric_adapters.openclaw import adapter

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_CI_WORKFLOW = REPO_ROOT / ".github/workflows/ci_python.yml"


def _jobs() -> dict:
    return yaml.safe_load(PYTHON_CI_WORKFLOW.read_text(encoding="utf-8"))["jobs"]


def test_native_job_covers_every_supported_openclaw_version():
    lanes = _jobs()["openclaw-native"]["strategy"]["matrix"]["openclaw"]

    assert sorted(lane["version"] for lane in lanes) == sorted(
        adapter.SUPPORTED_OPENCLAW_VERSIONS
    )
    for lane in lanes:
        assert lane["upgrade"] in {"", *adapter.SUPPORTED_OPENCLAW_VERSIONS}
        assert lane["upgrade"] != lane["version"]


def test_native_job_failure_blocks_wheel_builds():
    build = _jobs()["build-wheels"]

    assert "openclaw-native" in build["needs"]
    assert "needs.openclaw-native.result == 'success'" in build["if"]
