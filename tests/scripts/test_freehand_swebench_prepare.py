# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(
    os.name != "posix" or not shutil.which("sha256sum"),
    reason="POSIX preparation script",
)
def test_wheel_manifest_survives_staging_and_run_directory_moves(tmp_path):
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    for package in [
        "nemo_fabric",
        "nemo_fabric_runtime",
        "nemo_fabric_evidence",
        "nemo_fabric_adapter_contract",
        "nemo_fabric_adapter_catalog",
        "nemo_fabric_adapters_common",
        "nemo_fabric_adapters_freehand",
    ]:
        (wheels / f"{package}-0.8.0-py3-none-any.whl").write_bytes(package.encode())
    mock_harbor = tmp_path / "mock-harbor"
    mock_harbor.write_text(
        f"#!{sys.executable}\n"
        + """
import sys
from pathlib import Path
root = Path(sys.argv[sys.argv.index('--output-dir') + 1]) / 'django__django-13741'
(root / 'environment').mkdir(parents=True)
(root / 'task.toml').write_text('[environment]')
"""
    )
    mock_harbor.chmod(0o700)
    run = tmp_path / "run"
    subprocess.run(
        ["bash", str(ROOT / "examples/harbor/swebench/prepare_freehand_swebench.sh")],
        env={
            **os.environ,
            "FABRIC_WHEELS_DIR": str(wheels),
            "FREEHAND_SWEBENCH_RUN_ROOT": str(run),
            "HARBOR_BIN": str(mock_harbor),
        },
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    moved = tmp_path / "moved"
    run.rename(moved)
    result = subprocess.run(
        ["sha256sum", "-c", "wheel-sha256.txt"],
        cwd=moved,
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.stdout.count(": OK") == 7
    assert ".prepare." not in (moved / "wheel-sha256.txt").read_text()
