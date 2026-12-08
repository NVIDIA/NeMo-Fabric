# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference checks must use verified source without replacing the tested SDK."""

import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "python_api_source",
    Path(__file__).resolve().parents[2] / "scripts/docs/python_api_source.py",
)
source = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(source)


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "docs"
    (root / ".github").mkdir(parents=True)
    (root / ".github/python-api-docs-source.json").write_text(
        json.dumps({"commit": "a" * 40, "module": "nemo_fabric.cancel"})
    )
    return root


def test_current_sdk_takes_precedence_after_feature_lands(checkout):
    package = checkout / "sdk/python/nemo-fabric-runtime/src/nemo_fabric"
    package.mkdir(parents=True)
    (package / "cancel.py").touch()
    assert source.required_commit(checkout) == ""
    assert source.sdk_source(checkout) == package.parent


def test_pending_reference_requires_dependency_checkout(checkout, monkeypatch):
    monkeypatch.delenv("NEMO_FABRIC_DOCS_SOURCE_ROOT", raising=False)
    with pytest.raises(ValueError, match="NEMO_FABRIC_DOCS_SOURCE_ROOT"):
        source.sdk_source(checkout)


@pytest.mark.parametrize("actual_commit", ["a" * 40, "b" * 40])
def test_dependency_checkout_must_match_pin(
    checkout, tmp_path, monkeypatch, actual_commit
):
    dependency = tmp_path / "dependency"
    package = dependency / "sdk/python/nemo-fabric-runtime/src/nemo_fabric"
    package.mkdir(parents=True)
    (package / "cancel.py").touch()
    monkeypatch.setenv("NEMO_FABRIC_DOCS_SOURCE_ROOT", str(dependency))
    monkeypatch.setattr(
        source.subprocess, "check_output", lambda *args, **kwargs: actual_commit + "\n"
    )
    if actual_commit == "a" * 40:
        assert source.sdk_source(checkout) == package.parent
    else:
        with pytest.raises(ValueError, match="commit"):
            source.sdk_source(checkout)


def test_invalid_pin_cannot_reach_workflow_outputs(checkout):
    (checkout / ".github/python-api-docs-source.json").write_text(
        json.dumps(
            {"commit": "a" * 40 + "\nother=value", "module": "nemo_fabric.cancel"}
        )
    )
    with pytest.raises(ValueError, match="metadata"):
        source.required_commit(checkout)
