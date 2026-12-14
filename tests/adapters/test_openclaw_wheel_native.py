# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in check that a wheel-installed adapter's instruction plugin loads.

uv installs a wheel by hard-linking its files from the uv cache, and OpenClaw
refuses hard-linked plugin files. Start therefore loads a runtime-owned copy.
Set FABRIC_OPENCLAW_TEST_COMMAND to the pinned ``openclaw`` command.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from nemo_fabric_adapters.openclaw import adapter

pytestmark = [
    pytest.mark.skipif(
        not os.environ.get("FABRIC_OPENCLAW_TEST_COMMAND"),
        reason="Set FABRIC_OPENCLAW_TEST_COMMAND to pinned OpenClaw for native qualification",
    ),
    pytest.mark.skipif(os.name != "posix", reason="Hard links are checked on POSIX"),
]

REPO_ROOT = Path(__file__).resolve().parents[2]


def _plugin_status(plugin: Path, home: Path) -> str | None:
    """Return OpenClaw's status for the instruction plugin loaded from a folder."""
    home.mkdir()
    config = home / "openclaw.json"
    config.write_text(
        json.dumps(
            {
                "plugins": {
                    "load": {"paths": [str(plugin)]},
                    "entries": {
                        adapter.SHARED_CONFIG_PLUGIN: {
                            "enabled": True,
                            "config": {"agentId": "main", "systemInstruction": "x"},
                        }
                    },
                }
            }
        )
    )
    result = subprocess.run(
        [
            os.environ["FABRIC_OPENCLAW_TEST_COMMAND"],
            "plugins",
            "inspect",
            adapter.SHARED_CONFIG_PLUGIN,
            "--json",
        ],
        env={
            **os.environ,
            "OPENCLAW_CONFIG_PATH": str(config),
            "OPENCLAW_STATE_DIR": str(home / "state"),
        },
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if result.returncode != 0:
        return None
    start = result.stdout.index("{")
    return json.loads(result.stdout[start:]).get("plugin", {}).get("status")


def test_wheel_installed_instruction_plugin_loads_from_a_runtime_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv builds and installs the adapter wheel")
    dist = tmp_path / "dist"
    subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(dist), "adapters/python/openclaw"],
        cwd=REPO_ROOT,
        check=True,
    )
    venv = tmp_path / "venv"
    subprocess.run([uv, "venv", "--python", sys.executable, str(venv)], check=True)
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(venv / "bin" / "python"),
            "--no-deps",
            "--link-mode",
            "hardlink",
            "--cache-dir",
            str(tmp_path / "uv-cache"),
            str(next(dist.glob("*.whl"))),
        ],
        check=True,
    )
    [installed] = venv.rglob("nemo_fabric_adapters/openclaw/native_config")
    assert (installed / "openclaw.plugin.json").stat().st_nlink > 1

    assert _plugin_status(installed, tmp_path / "installed") is None

    monkeypatch.setattr(adapter, "SHARED_CONFIG_PLUGIN_SOURCE", installed)
    plugins = {"load": {"paths": [str(installed)]}}
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    adapter._copy_shared_config_plugin(plugins, state_dir)
    [copied] = plugins["load"]["paths"]

    assert _plugin_status(Path(copied), tmp_path / "copied") == "loaded"
