# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    os.name == "nt", reason="CI audit drivers run under POSIX bash"
)


@pytest.mark.skipif(shutil.which("just") is None, reason="just is required")
@pytest.mark.parametrize(
    "failure_project", [None, ".", "sdk/python/nemo-fabric-runtime"]
)
def test_python_audit_covers_every_lock_and_preserves_failure(
    tmp_path, failure_project
):
    log = tmp_path / "calls.jsonl"
    uv = tmp_path / "uv"
    uv.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['AUDIT_LOG'], 'a') as output:\n"
        "    output.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "print(json.dumps({'summary': {'vulnerabilities': 0}, 'vulnerabilities': [], 'adverse_statuses': []}))\n"
        "raise SystemExit(7 if sys.argv[-1] == os.environ.get('FAIL_PROJECT') else 0)\n"
    )
    uv.chmod(0o755)
    env = dict(
        os.environ,
        PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        AUDIT_LOG=str(log),
    )
    env.pop("FAIL_PROJECT", None)
    if failure_project is not None:
        env["FAIL_PROJECT"] = failure_project
    result = subprocess.run(
        ["just", "audit-python"], cwd=ROOT, env=env, capture_output=True, text=True
    )
    assert result.returncode == (2 if failure_project else 0), result.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    tracked = subprocess.check_output(
        ["git", "ls-files", "--", "uv.lock", "*/uv.lock"], cwd=ROOT, text=True
    ).splitlines()
    expected = {str(Path(path).parent) for path in tracked}
    assert {call[-1] for call in calls} == expected
    assert len(calls) == len(expected)
    assert all(
        call[:5] == ["audit", "--locked", "--output-format", "json", "--project"]
        for call in calls
    )


@pytest.mark.parametrize("exit_code", [0, 7])
def test_rust_audit_clears_git_context_and_preserves_failure(tmp_path, exit_code):
    cargo = tmp_path / "cargo"
    cargo.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['CARGO_AUDIT_LOG'], 'w') as output:\n"
        "    json.dump({'args': sys.argv[1:], 'git': {key: os.environ.get(key) "
        "for key in ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE')}}, output)\n"
        "print(json.dumps({'vulnerabilities': [], 'warnings': {}}))\n"
        f"raise SystemExit({exit_code})\n"
    )
    cargo.chmod(0o755)
    env = dict(
        os.environ,
        PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        GIT_DIR=str(tmp_path / "other.git"),
        GIT_WORK_TREE=str(tmp_path),
        GIT_INDEX_FILE=str(tmp_path / "other.index"),
        CARGO_AUDIT_LOG=str(tmp_path / "cargo.json"),
    )
    result = subprocess.run(
        ["bash", "scripts/lint/check_cargo_dependencies.sh"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == (2 if exit_code else 0), result.stderr
    recorded = json.loads((tmp_path / "cargo.json").read_text())
    assert recorded["args"] == [
        "deny",
        "--locked",
        "--all-features",
        "--format",
        "json",
        "check",
        "advisories",
        "--audit-compatible-output",
    ]
    assert all(value is None for value in recorded["git"].values())


def test_rust_audit_stops_when_git_context_cannot_be_enumerated(tmp_path):
    git = tmp_path / "git"
    git.write_text("#!/usr/bin/env bash\nexit 42\n")
    git.chmod(0o755)
    marker = tmp_path / "cargo-ran"
    cargo = tmp_path / "cargo"
    cargo.write_text(f'#!/usr/bin/env bash\ntouch "{marker}"\n')
    cargo.chmod(0o755)
    result = subprocess.run(
        ["bash", "scripts/lint/check_cargo_dependencies.sh"],
        cwd=ROOT,
        env=dict(os.environ, PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}"),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 42
    assert not marker.exists()
