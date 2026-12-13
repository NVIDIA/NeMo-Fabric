# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from nemo_fabric import RunResult
from nemo_fabric.integrations.harbor import telemetry
from nemo_fabric.integrations.harbor.models import FabricRunPayload
from nemo_fabric.integrations.harbor.telemetry import publish_telemetry_evidence

TRAJECTORY = {
    "schema_version": "ATIF-v1.7",
    "session_id": "runtime-1",
    "agent": {"name": "fabric", "version": "0.1.0"},
    "steps": [{"step_id": 1, "source": "agent", "message": "done"}],
}


def run_mapping(*artifacts: dict[str, str]) -> dict:
    return {
        "agent_name": "harbor-codex",
        "harness": "codex",
        "adapter_kind": "python",
        "adapter_id": "nvidia.fabric.codex",
        "status": "succeeded",
        "runtime_id": "runtime-1",
        "invocation_id": "invocation-1",
        "request_id": "request-1",
        "output": {"response": "done"},
        "error": None,
        "artifacts": {"root": None, "artifacts": list(artifacts)},
        "telemetry": [],
        "events": [],
        "metadata": {},
        "usage": {
            "input_tokens": 20,
            "input_tokens_include_cache": True,
            "output_tokens": 5,
            "cost_usd": 0.25,
        },
    }


def task_artifact(path: Path, logs: Path) -> dict[str, str]:
    return {
        "name": "atif",
        "kind": "atif",
        "path": str(Path("/logs/agent") / path.relative_to(logs)),
        "media_type": "application/json",
    }


@pytest.fixture(name="relay_trial")
def relay_trial_fixture(tmp_path: Path):
    logs = tmp_path / "agent"
    source = (
        logs / "fabric-artifacts" / "relay" / "runtime-1" / "trajectory-s.atif.json"
    )
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps(TRAJECTORY))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    result = RunResult.from_mapping(run_mapping(task_artifact(source, logs)))
    return logs, source, digest, result


def atif_files(logs: Path) -> list[Path]:
    return sorted(
        path
        for path in logs.rglob("*.json")
        if path.name != "telemetry-validation.json"
    )


def test_canonical_retention_keeps_one_trajectory(relay_trial):
    logs, source, digest, result = relay_trial

    summary = publish_telemetry_evidence(result, logs, retention="canonical")

    verdict = summary["trajectory"]
    canonical = logs / "trajectory.json"
    assert atif_files(logs) == [canonical]
    assert hashlib.sha256(canonical.read_bytes()).hexdigest() == digest
    assert verdict["status"] == "valid"
    assert verdict["retention"] == "canonical"
    assert verdict["source"] == {
        "path": str(source),
        "sha256": digest,
        "bytes": canonical.stat().st_size,
        "retained": False,
    }
    assert verdict["canonical"]["sha256"] == digest
    assert verdict["relocated"] == [
        {
            "from": "/logs/agent/fabric-artifacts/relay/runtime-1/trajectory-s.atif.json",
            "to": "/logs/agent/trajectory.json",
        }
    ]


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_canonical_file_gets_the_same_mode_as_a_diagnostic_copy(tmp_path):
    def publish(retention: str) -> int:
        logs = tmp_path / retention / "agent"
        source = logs / "relay" / "trajectory-s.atif.json"
        source.parent.mkdir(parents=True)
        source.write_text(json.dumps(TRAJECTORY))
        source.chmod(0o600)
        result = RunResult.from_mapping(run_mapping(task_artifact(source, logs)))
        publish_telemetry_evidence(result, logs, retention=retention)
        return (logs / "trajectory.json").stat().st_mode & 0o777

    previous = os.umask(0o022)
    try:
        diagnostic = publish("diagnostic")
        canonical = publish("canonical")
    finally:
        os.umask(previous)

    assert diagnostic == 0o644
    assert canonical == diagnostic


def test_diagnostic_retention_keeps_source_and_copy(relay_trial):
    logs, source, digest, result = relay_trial

    verdict = publish_telemetry_evidence(result, logs)["trajectory"]

    assert atif_files(logs) == sorted([source, logs / "trajectory.json"])
    assert verdict["retention"] == "diagnostic"
    assert verdict["source"]["retained"] is True
    assert verdict["source"]["sha256"] == digest
    assert verdict["relocated"] == []


def test_canonical_retention_is_a_no_op_for_an_already_canonical_source(tmp_path):
    logs = tmp_path / "agent"
    logs.mkdir()
    canonical = logs / "trajectory.json"
    canonical.write_text(json.dumps(TRAJECTORY))
    result = RunResult.from_mapping(run_mapping(task_artifact(canonical, logs)))

    verdict = publish_telemetry_evidence(result, logs, retention="canonical")[
        "trajectory"
    ]

    assert atif_files(logs) == [canonical]
    assert verdict["source"]["retained"] is True
    assert verdict["relocated"] == []


def test_canonical_retention_copies_across_devices(relay_trial, monkeypatch):
    logs, source, digest, result = relay_trial
    real_replace = os.replace

    def cross_device(src, dst):
        if Path(src) == source:
            raise OSError(18, "Invalid cross-device link")
        return real_replace(src, dst)

    monkeypatch.setattr(telemetry.os, "replace", cross_device)

    verdict = publish_telemetry_evidence(result, logs, retention="canonical")[
        "trajectory"
    ]

    assert atif_files(logs) == [logs / "trajectory.json"]
    assert verdict["canonical"]["sha256"] == digest
    assert verdict["source"]["retained"] is False
    assert not list(logs.glob(".trajectory.json.*"))


def test_failed_promotion_keeps_the_source(relay_trial, monkeypatch):
    logs, source, digest, result = relay_trial

    def unavailable(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(telemetry.os, "replace", unavailable)

    summary = publish_telemetry_evidence(result, logs, retention="canonical")

    assert summary["status"] == "failed"
    assert summary["trajectory"]["status"] == "invalid"
    assert summary["trajectory"]["code"] == "trajectory_promotion_failed"
    assert "source is kept" in summary["trajectory"]["reason"]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    assert not (logs / "trajectory.json").exists()
    assert not list(logs.glob(".trajectory.json.*"))


def test_unreadable_canonical_after_rename_restores_the_source(
    relay_trial, monkeypatch
):
    logs, source, digest, result = relay_trial

    def unreadable(path):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(telemetry, "_sha256", unreadable)

    summary = publish_telemetry_evidence(result, logs, retention="canonical")

    assert summary["trajectory"]["code"] == "trajectory_promotion_failed"
    assert "restored" in summary["trajectory"]["reason"]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    assert not (logs / "trajectory.json").exists()


def test_failed_restore_reports_where_the_trajectory_remains(relay_trial, monkeypatch):
    logs, source, digest, result = relay_trial
    real_replace = os.replace

    def unreadable(path):
        raise OSError(5, "Input/output error")

    def no_restore(src, dst):
        if Path(dst) == source:
            raise OSError(30, "Read-only file system")
        return real_replace(src, dst)

    monkeypatch.setattr(telemetry, "_sha256", unreadable)
    monkeypatch.setattr(telemetry.os, "replace", no_restore)

    summary = publish_telemetry_evidence(result, logs, retention="canonical")

    reason = summary["trajectory"]["reason"]
    assert summary["trajectory"]["code"] == "trajectory_promotion_failed"
    assert "could not be restored" in reason
    assert str(logs / "trajectory.json") in reason
    assert "restored to" not in reason


def test_retained_source_when_removal_fails(relay_trial, monkeypatch):
    logs, source, digest, result = relay_trial
    real_replace = os.replace
    real_unlink = Path.unlink

    def cross_device(src, dst):
        if Path(src) == source:
            raise OSError(18, "Invalid cross-device link")
        return real_replace(src, dst)

    def locked(path, missing_ok=False):
        if path == source:
            raise PermissionError("read-only source")
        return real_unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(telemetry.os, "replace", cross_device)
    monkeypatch.setattr(Path, "unlink", locked)

    verdict = publish_telemetry_evidence(result, logs, retention="canonical")[
        "trajectory"
    ]

    assert verdict["status"] == "valid"
    assert verdict["source"]["retained"] is True
    assert verdict["relocated"] == []
    assert source.exists()


# Host side


def test_spec_document_omits_default_retention():
    from nemo_fabric import RunRequest
    from nemo_fabric.integrations.harbor.fabric_agent import _spec_document
    from nemo_fabric.integrations.harbor.fabric_agent import build_harbor_config

    def document(retention: str) -> dict:
        payload = FabricRunPayload(
            config=build_harbor_config(
                adapter_id="demo.fabric.smoke", workspace="/testbed"
            ),
            config_base_dir="/workspace",
            request=RunRequest(input="fix it"),
            trajectory_retention=retention,
        )
        return json.loads(_spec_document(payload))

    default = document("diagnostic")
    canonical = document("canonical")

    # An older task runner, which forbids unknown fields, still accepts the default.
    assert "trajectory_retention" not in default
    assert FabricRunPayload.model_validate(default).trajectory_retention == (
        "diagnostic"
    )
    assert canonical["trajectory_retention"] == "canonical"


RELAY_SOURCE = "/logs/agent/fabric-artifacts/relay/runtime-1/trajectory-s.atif.json"
IDENTITY = {
    "runtime_id": "runtime-1",
    "invocation_id": "invocation-1",
    "request_id": "request-1",
}


def relocation_case(**changes):
    fabric = {
        **IDENTITY,
        "artifacts": {
            "root": "/logs/agent/fabric-artifacts",
            "artifacts": [
                {"name": "atif", "kind": "atif", "path": RELAY_SOURCE},
                {"name": "other", "kind": "atof", "path": RELAY_SOURCE},
            ],
        },
    }
    trajectory = {
        "status": "valid",
        "retention": "canonical",
        "source": {"path": RELAY_SOURCE, "retained": False},
        "relocated": [{"from": RELAY_SOURCE, "to": "/logs/agent/trajectory.json"}],
    }
    summary = {**IDENTITY, "trajectory": trajectory}
    for key, value in changes.items():
        target = summary if key in IDENTITY else trajectory
        target[key] = value
    return fabric, summary


def paths(fabric) -> list[str]:
    return [entry["path"] for entry in fabric["artifacts"]["artifacts"]]


def test_relocation_rewrites_only_the_atif_reference():
    from nemo_fabric.integrations.harbor.fabric_agent import (
        _apply_trajectory_relocation,
    )

    fabric, summary = relocation_case()
    _apply_trajectory_relocation(fabric, summary)

    assert paths(fabric) == ["/logs/agent/trajectory.json", RELAY_SOURCE]


@pytest.mark.parametrize(
    "changes",
    [
        {"invocation_id": "invocation-0"},
        {"status": "invalid"},
        {"retention": "diagnostic"},
        {"source": {"path": RELAY_SOURCE, "retained": True}},
        {"relocated": [{"from": RELAY_SOURCE, "to": "/etc/passwd"}]},
    ],
)
def test_relocation_ignores_untrusted_or_stale_maps(changes):
    from nemo_fabric.integrations.harbor.fabric_agent import (
        _apply_trajectory_relocation,
    )

    fabric, summary = relocation_case(**changes)
    _apply_trajectory_relocation(fabric, summary)

    assert paths(fabric) == [RELAY_SOURCE, RELAY_SOURCE]


class FakeEnvironment:
    def __init__(self, result: dict, files: dict[str, bytes]) -> None:
        self.result = result
        self.files = files
        self.uploaded: dict | None = None

    async def upload_file(self, source, _destination):
        self.uploaded = json.loads(Path(source).read_text())

    async def exec(self, *_args, **_kwargs):
        return SimpleNamespace(return_code=0, stdout="", stderr="")

    async def download_file(self, source, destination):
        if source.startswith("/tmp/fabric-result-"):
            Path(destination).write_text(json.dumps(self.result), encoding="utf-8")
            return
        if source not in self.files:
            raise FileNotFoundError(source)
        Path(destination).write_bytes(self.files[source])


def test_promotion_failure_is_unscored_with_its_own_code(tmp_path: Path):
    pytest.importorskip("harbor")
    from harbor.models.agent.context import AgentContext
    from harbor.trial.trial import Trial
    from nemo_fabric.integrations.harbor import FabricAgent
    from nemo_fabric.integrations.harbor import FabricTrajectoryError

    verdict = {
        "status": "invalid",
        "code": "trajectory_promotion_failed",
        "reason": "could not move the trajectory; the source is kept",
    }
    summary = json.dumps(
        {
            "status": "failed",
            "runtime_id": "runtime-1",
            "invocation_id": "invocation-1",
            "request_id": "request-1",
            "trajectory": verdict,
        }
    ).encode()
    environment = FakeEnvironment(
        run_mapping(), {"/logs/agent/telemetry-validation.json": summary}
    )
    agent = FabricAgent(
        logs_dir=tmp_path,
        fabric_adapter_id="nvidia.fabric.codex",
        fabric_trajectory={"required": True, "retention": "canonical"},
    )
    context = AgentContext()

    with pytest.raises(FabricTrajectoryError) as raised:
        asyncio.run(agent.run("fix it", environment, context))
    Trial._populate_agent_context(
        SimpleNamespace(agent=agent, user_agent=None), context
    )

    assert raised.value.code == "trajectory_promotion_failed"
    assert environment.uploaded["trajectory_retention"] == "canonical"
    evidence = context.metadata["fabric"]["trajectory_evidence"]
    assert evidence["code"] == "trajectory_promotion_failed"
    assert context.n_input_tokens == 20
    assert context.cost_usd == 0.25


def test_relocation_ignores_moves_for_unrecorded_sources():
    from nemo_fabric.integrations.harbor.fabric_agent import (
        _apply_trajectory_relocation,
    )

    fabric, summary = relocation_case(
        relocated=[
            {"from": RELAY_SOURCE, "to": "/logs/agent/trajectory.json"},
            {"from": "/logs/agent/x.json", "to": "/logs/agent/trajectory.json"},
        ]
    )
    fabric["artifacts"]["artifacts"].append(
        {"name": "x", "kind": "atif", "path": "/logs/agent/x.json"}
    )
    _apply_trajectory_relocation(fabric, summary)

    assert paths(fabric) == [
        "/logs/agent/trajectory.json",
        RELAY_SOURCE,
        "/logs/agent/x.json",
    ]
