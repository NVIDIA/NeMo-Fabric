# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from types import SimpleNamespace

import pytest

from nemo_fabric_adapters.freehand import artifacts

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="FreeHand artifact capture requires POSIX"
)


def test_time_budget_removes_partial_export(tmp_path, monkeypatch):
    session = tmp_path / "session"
    session.mkdir()
    transcript = session / "transcript.json"
    transcript.write_bytes(b"x" * (2 * 64 * 1024))
    agent = SimpleNamespace(
        h=session,
        log_dir=session,
        trace=SimpleNamespace(blobs=session / "blobs", requests=session / "requests"),
    )
    root = tmp_path / "output"
    context = SimpleNamespace(
        artifacts=SimpleNamespace(root=root), deadline_millis=None
    )
    ticks = iter([0, 0, 0, 0, 2, 2])
    monkeypatch.setattr(artifacts.time, "monotonic", lambda: next(ticks, 2))
    result, errors = artifacts.export_evidence(agent, context, timeout_seconds=1)
    assert result == []
    assert any("capture_time_budget_exceeded" in error for error in errors)
    assert not [p for p in root.rglob("*") if p.is_file()]
    assert transcript.stat().st_size == 2 * 64 * 1024


def test_missing_source_does_not_unlink_through_replaced_directory(
    tmp_path, monkeypatch
):
    root = tmp_path / "output"
    root.mkdir()
    replaced = root / "replaced"
    replaced.write_text("directory was replaced")
    monkeypatch.setattr(artifacts, "mkdtemp", lambda **kwargs: str(replaced))
    missing = tmp_path / "missing"
    agent = SimpleNamespace(
        h=missing,
        log_dir=missing,
        trace=SimpleNamespace(blobs=missing / "blobs", requests=missing / "requests"),
    )
    context = SimpleNamespace(
        artifacts=SimpleNamespace(root=root), deadline_millis=None
    )
    result, errors = artifacts.export_evidence(agent, context)
    assert result == []
    assert errors == []
    assert replaced.read_text() == "directory was replaced"
