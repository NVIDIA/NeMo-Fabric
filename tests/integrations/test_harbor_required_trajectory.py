# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from nemo_fabric import FabricConfigError
from nemo_fabric import RunResult
from nemo_fabric.integrations.harbor.telemetry import publish_telemetry_evidence

pytest.importorskip("harbor")

TRAJECTORY = {
    "schema_version": "ATIF-v1.7",
    "session_id": "runtime-1",
    "agent": {"name": "fabric", "version": "0.1.0"},
    "steps": [{"step_id": 1, "source": "agent", "message": "done"}],
}
ATOF_RECORD = {
    "atof_version": "1.0",
    "kind": "event",
    "name": "agent.end",
    "timestamp": "2026-07-13T00:00:00Z",
    "uuid": "019f616c-5eb1-7c92-928f-b4130bd4a519",
}


def run_mapping(*artifacts: dict[str, str], status: str = "succeeded") -> dict:
    return {
        "agent_name": "harbor-codex",
        "harness": "codex",
        "adapter_kind": "python",
        "adapter_id": "nvidia.fabric.codex",
        "status": status,
        "runtime_id": "runtime-1",
        "invocation_id": "invocation-1",
        "request_id": "request-1",
        "output": {"response": "done"},
        "error": None
        if status == "succeeded"
        else {"stage": "invoke", "code": "harness_failed", "message": "boom"},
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


def task_artifact(kind: str, path: Path, logs: Path) -> dict[str, str]:
    return {
        "name": kind,
        "kind": kind,
        "path": str(Path("/logs/agent") / path.relative_to(logs)),
        "media_type": "application/json",
    }


def write_atif(logs: Path, name: str = "trajectory-run.atif.json", value=None) -> Path:
    path = logs / "relay" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(TRAJECTORY if value is None else value))
    return path


def write_atof(logs: Path) -> Path:
    path = logs / "events.atof.jsonl"
    path.write_text(json.dumps(ATOF_RECORD) + "\n")
    return path


# Task-side verdicts


def test_valid_trajectory_verdict_records_canonical_hash(tmp_path: Path):
    logs = tmp_path / "agent"
    logs.mkdir()
    atif = write_atif(logs)
    result = RunResult.from_mapping(
        run_mapping(
            task_artifact("atof", write_atof(logs), logs),
            task_artifact("atif", atif, logs),
        )
    )

    verdict = publish_telemetry_evidence(result, logs)["trajectory"]

    canonical = (logs / "trajectory.json").read_bytes()
    assert verdict["status"] == "valid"
    assert verdict["code"] is None
    assert verdict["canonical"]["sha256"] == hashlib.sha256(canonical).hexdigest()
    assert verdict["canonical"]["bytes"] == len(canonical)
    assert verdict["source"]["path"] == str(atif)
    assert verdict["steps"] == 1
    written = json.loads((logs / "telemetry-validation.json").read_text())
    assert written["trajectory"] == verdict


@pytest.mark.parametrize(
    ("build", "status", "code"),
    [
        (lambda logs: [], "missing", "trajectory_missing"),
        (
            lambda logs: [task_artifact("atof", write_atof(logs), logs)],
            "atof_only",
            "trajectory_atof_only",
        ),
        (
            lambda logs: [
                task_artifact("atif", write_atif(logs, value={"steps": []}), logs)
            ],
            "invalid",
            "trajectory_invalid",
        ),
        (
            lambda logs: [
                task_artifact("atif", write_atif(logs, "a.atif.json"), logs),
                task_artifact("atif", write_atif(logs, "b.atif.json"), logs),
            ],
            "ambiguous",
            "trajectory_ambiguous",
        ),
    ],
)
def test_unusable_trajectory_verdicts(tmp_path: Path, build, status, code):
    logs = tmp_path / "agent"
    logs.mkdir()
    result = RunResult.from_mapping(run_mapping(*build(logs)))

    verdict = publish_telemetry_evidence(result, logs)["trajectory"]

    assert verdict["status"] == status
    assert verdict["code"] == code
    assert not (logs / "trajectory.json").exists()


# Preflight source selection


def descriptor(outputs: list[str] | None) -> dict:
    providers = {} if outputs is None else {"relay": {"outputs": outputs}}
    return {"telemetry": {"providers": providers}}


@pytest.mark.parametrize(
    ("metadata", "telemetry", "code"),
    [
        (descriptor(["atif", "otel"]), None, None),
        (descriptor(["atif"]), "relay", None),
        (descriptor(["atif"]), "none", "trajectory_source_disabled"),
        (descriptor(["atof"]), None, "trajectory_unsupported"),
        (descriptor(None), "relay", "trajectory_unsupported"),
        (None, None, "trajectory_unsupported"),
    ],
)
def test_trajectory_source_selection(metadata, telemetry, code):
    from nemo_fabric.integrations.harbor.fabric_agent import select_trajectory_source

    if code is None:
        assert select_trajectory_source("acme.agent", metadata, telemetry) == "relay"
        return
    with pytest.raises(FabricConfigError) as raised:
        select_trajectory_source("acme.agent", metadata, telemetry)
    assert raised.value.code == code


def test_required_trajectory_enables_relay_when_telemetry_is_unset(tmp_path: Path):
    from nemo_fabric.integrations.harbor import FabricAgent

    agent = FabricAgent(
        logs_dir=tmp_path,
        fabric_adapter_id="nvidia.fabric.codex",
        fabric_trajectory={"required": True},
        fabric_relay_export={"atof": {"enabled": False}},
    )

    assert agent.fabric_telemetry == "relay"
    assert agent.capabilities.atif is True
    relay = agent._build_config().relay
    assert relay is not None
    assert relay.observability.atif.enabled is True
    assert relay.observability.atof.enabled is False


@pytest.mark.parametrize(
    ("export", "atof_enabled"),
    [(None, False), ({"atof": {"enabled": True}}, True)],
)
def test_auto_selected_relay_keeps_atof_opt_in(tmp_path: Path, export, atof_enabled):
    from nemo_fabric.integrations.harbor import FabricAgent

    agent = FabricAgent(
        logs_dir=tmp_path,
        fabric_adapter_id="nvidia.fabric.codex",
        fabric_trajectory={"required": True},
        fabric_relay_export=export,
    )

    relay = agent._build_config().relay
    assert relay.observability.atif.enabled is True
    assert relay.observability.atof.enabled is atof_enabled


def test_explicit_relay_keeps_its_atof_default(tmp_path: Path):
    from nemo_fabric.integrations.harbor import FabricAgent

    agent = FabricAgent(
        logs_dir=tmp_path,
        fabric_adapter_id="nvidia.fabric.codex",
        fabric_telemetry="relay",
        fabric_trajectory={"required": True},
    )

    assert agent._build_config().relay.observability.atof.enabled is True


@pytest.mark.parametrize("export", [None, {"atof": {"enabled": False}}])
def test_required_trajectory_rejects_disabled_telemetry(tmp_path: Path, export):
    from harbor.agents.factory import AgentFactory
    from harbor.models.trial.config import AgentConfig
    from nemo_fabric.integrations.harbor import FabricAgent

    kwargs = {
        "fabric_adapter_id": "nvidia.fabric.codex",
        "fabric_telemetry": "none",
        "fabric_trajectory": {"required": True},
        "fabric_relay_export": export,
    }
    # Option validation leaves the conflict to the coded construction error.
    AgentFactory.run_preflight(
        AgentConfig(
            import_path="nemo_fabric.integrations.harbor:FabricAgent",
            kwargs={key: value for key, value in kwargs.items() if value is not None},
        )
    )
    with pytest.raises(FabricConfigError) as raised:
        FabricAgent(logs_dir=tmp_path, **kwargs)
    assert raised.value.code == "trajectory_source_disabled"


def test_default_options_leave_telemetry_off(tmp_path: Path):
    from nemo_fabric.integrations.harbor import FabricAgent

    agent = FabricAgent(logs_dir=tmp_path, fabric_adapter_id="nvidia.fabric.codex")

    assert agent.fabric_telemetry == "none"
    assert agent._build_config().relay is None


@pytest.mark.parametrize(
    ("trajectory", "error"),
    [
        ({"required": "yes"}, "valid boolean"),
        ({"retention": "single"}, "diagnostic"),
        ({"required": True, "keep": "all"}, "Unknown option"),
    ],
)
def test_harbor_rejects_invalid_trajectory_options(trajectory, error):
    from harbor.agents.factory import AgentFactory
    from harbor.models.trial.config import AgentConfig

    agent = AgentConfig(
        import_path="nemo_fabric.integrations.harbor:FabricAgent",
        kwargs={
            "fabric_adapter_id": "nvidia.fabric.codex",
            "fabric_trajectory": trajectory,
        },
    )
    with pytest.raises(ValueError, match=error):
        AgentFactory.run_preflight(agent)


# Host behavior


class FakeEnvironment:
    """Serve the runner result and task-side logs by path."""

    def __init__(self, result: dict, files: dict[str, bytes]) -> None:
        self.result = result
        self.files = files

    async def upload_file(self, _source, _destination):
        return None

    async def exec(self, *_args, **_kwargs):
        return SimpleNamespace(return_code=0, stdout="", stderr="")

    async def download_file(self, source, destination):
        if source.startswith("/tmp/fabric-result-"):
            Path(destination).write_text(json.dumps(self.result), encoding="utf-8")
            return
        if source not in self.files:
            raise FileNotFoundError(source)
        Path(destination).write_bytes(self.files[source])


IDENTITY = {
    "runtime_id": "runtime-1",
    "invocation_id": "invocation-1",
    "request_id": "request-1",
}


def task_logs(
    verdict: dict | None,
    trajectory: bytes | None = None,
    identity: dict | None = None,
) -> dict:
    files = {}
    if verdict is not None:
        summary = {
            "status": "succeeded",
            **(IDENTITY if identity is None else identity),
            "trajectory": verdict,
        }
        files["/logs/agent/telemetry-validation.json"] = json.dumps(summary).encode()
    if trajectory is not None:
        files["/logs/agent/trajectory.json"] = trajectory
    return files


def valid_verdict(data: bytes) -> dict:
    return {
        "status": "valid",
        "code": None,
        "reason": None,
        "canonical": {
            "path": "/logs/agent/trajectory.json",
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        },
    }


def run_agent(tmp_path: Path, environment: FakeEnvironment, *, required: bool):
    from harbor.models.agent.context import AgentContext
    from harbor.trial.trial import Trial
    from nemo_fabric.integrations.harbor import FabricAgent

    agent = FabricAgent(
        logs_dir=tmp_path,
        fabric_adapter_id="nvidia.fabric.codex",
        fabric_trajectory={"required": required},
    )
    context = AgentContext()
    error = None
    try:
        asyncio.run(agent.run("fix it", environment, context))
    except Exception as raised:  # noqa: BLE001 - the test inspects it
        error = raised
    # Harbor populates the context after run(), including when run() raised.
    Trial._populate_agent_context(
        SimpleNamespace(agent=agent, user_agent=None), context
    )
    return context, error


def test_required_valid_trajectory_is_scored(tmp_path: Path):
    data = json.dumps(TRAJECTORY).encode()
    environment = FakeEnvironment(run_mapping(), task_logs(valid_verdict(data), data))

    context, error = run_agent(tmp_path, environment, required=True)

    assert error is None
    evidence = context.metadata["fabric"]["trajectory_evidence"]
    assert evidence["status"] == "valid"
    assert evidence["code"] is None
    assert evidence["required"] is True


@pytest.mark.parametrize(
    ("files", "code"),
    [
        ({}, "trajectory_missing"),
        (task_logs({"status": "atof_only"}), "trajectory_atof_only"),
        (
            task_logs({"status": "ambiguous", "reason": "2 files"}),
            "trajectory_ambiguous",
        ),
        (
            task_logs(valid_verdict(b"other"), json.dumps(TRAJECTORY).encode()),
            "trajectory_invalid",
        ),
        (
            task_logs(valid_verdict(b"{}"), b"{}"),
            "trajectory_invalid",
        ),
        # Evidence left by an earlier invocation is not this run's verdict.
        (
            task_logs(
                valid_verdict(json.dumps(TRAJECTORY).encode()),
                json.dumps(TRAJECTORY).encode(),
                identity={**IDENTITY, "invocation_id": "invocation-0"},
            ),
            "trajectory_missing",
        ),
        # A malformed code falls back to the code for the status.
        (task_logs({"status": "ambiguous", "code": []}), "trajectory_ambiguous"),
        # A malformed status is not a verdict.
        (task_logs({"status": []}), "trajectory_missing"),
        (task_logs({"status": {}}), "trajectory_missing"),
        # An older task-side runner writes no verdict.
        (
            {"/logs/agent/telemetry-validation.json": b'{"status": "succeeded"}'},
            "trajectory_missing",
        ),
    ],
)
def test_required_unusable_trajectory_is_unscored_with_accounting(
    tmp_path: Path, files, code
):
    from nemo_fabric.integrations.harbor import FabricTrajectoryError

    context, error = run_agent(
        tmp_path, FakeEnvironment(run_mapping(), files), required=True
    )

    assert isinstance(error, FabricTrajectoryError)
    assert error.code == code
    assert code in str(error)
    evidence = context.metadata["fabric"]["trajectory_evidence"]
    assert evidence["code"] == code
    assert evidence["required"] is True
    # The invocation completed, so its accounting stays.
    assert context.n_input_tokens == 20
    assert context.n_output_tokens == 5
    assert context.cost_usd == 0.25


def test_run_failure_takes_precedence_over_trajectory_check(tmp_path: Path):
    from nemo_fabric.integrations.harbor import FabricTrajectoryError

    context, error = run_agent(
        tmp_path, FakeEnvironment(run_mapping(status="failed"), {}), required=True
    )

    assert isinstance(error, RuntimeError)
    assert not isinstance(error, FabricTrajectoryError)
    assert "boom" in str(error)
    evidence = context.metadata["fabric"]["trajectory_evidence"]
    assert evidence["status"] == "not_checked"


def test_optional_trajectory_never_raises(tmp_path: Path):
    context, error = run_agent(
        tmp_path, FakeEnvironment(run_mapping(), {}), required=False
    )

    assert error is None
    assert "trajectory_evidence" not in context.metadata["fabric"]


def test_unreadable_canonical_file_is_an_invalid_trajectory(tmp_path, monkeypatch):
    from nemo_fabric.integrations.harbor.fabric_agent import trajectory_evidence

    data = json.dumps(TRAJECTORY).encode()
    path = tmp_path / "trajectory.json"
    path.write_bytes(data)
    real_read = Path.read_bytes

    def unreadable(self):
        if self == path:
            raise PermissionError("denied")
        return real_read(self)

    monkeypatch.setattr(Path, "read_bytes", unreadable)
    summary = {**IDENTITY, "trajectory": valid_verdict(data)}

    evidence = trajectory_evidence(summary, path)

    assert evidence["code"] == "trajectory_invalid"
    assert "could not be read" in evidence["reason"]
