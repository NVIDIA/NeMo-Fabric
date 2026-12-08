# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``--fail-on-skip`` option that native qualification runs depend on."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parents[1]

SCENARIOS = """
import pytest


@pytest.fixture
def cleaned(tmp_path_factory):
    yield
    (tmp_path_factory.getbasetemp() / "cleaned").touch()


@pytest.fixture
def missing_prerequisite(cleaned):
    pytest.skip("prerequisite missing")


@pytest.mark.skip(reason="marked skip")
def test_marked():
    pass


def test_fixture_skip(missing_prerequisite):
    pass


@pytest.mark.xfail(reason="known failure", strict=True)
def test_expected_failure():
    assert False


def test_passes():
    pass
"""


def _run(tmp_path: Path, *options: str) -> tuple[str, Path]:
    (tmp_path / "test_scenarios.py").write_text(SCENARIOS)
    basetemp = tmp_path / "basetemp"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "_utils.fail_on_skip",
            "-p",
            "no:cacheprovider",
            "--rootdir",
            str(tmp_path),
            "--basetemp",
            str(basetemp),
            "-rA",
            *options,
            str(tmp_path / "test_scenarios.py"),
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(TESTS_DIR)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    return result.stdout + result.stderr, basetemp


def test_skips_fail_under_the_option_and_cleanup_still_runs(tmp_path):
    output, basetemp = _run(tmp_path, "--fail-on-skip")

    # A skip happens during setup, so pytest reports the enforced skip as an error.
    assert "1 passed, 1 xfailed, 2 errors" in output, output
    for test in ("test_marked", "test_fixture_skip"):
        assert f"ERROR test_scenarios.py::{test}" in output, output
    for reason in ("marked skip", "prerequisite missing"):
        assert f"Skipped under --fail-on-skip: Skipped: {reason}" in output, output
    assert (basetemp / "cleaned").exists(), "fixture teardown did not run"


def test_skips_stay_skipped_without_the_option(tmp_path):
    output, basetemp = _run(tmp_path)

    assert "1 passed, 2 skipped, 1 xfailed" in output, output
    assert (basetemp / "cleaned").exists(), "fixture teardown did not run"
