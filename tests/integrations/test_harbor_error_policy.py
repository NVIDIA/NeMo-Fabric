# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Harbor trial lifecycle for the bridge's errors under Harbor's error policy.

Harbor classifies agent errors by exception type name and grades unknown
types. These tests drive Harbor's own single-step and multi-step verifier
gates and its retry queue with the real bridge, without job configuration.
"""

from __future__ import annotations

import json
from datetime import datetime
from datetime import timezone
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import pytest

pytest.importorskip("harbor")
pytest.importorskip("harbor.models.trial.error_policy")

from harbor.models.agent.context import AgentContext  # noqa: E402
from harbor.models.job.config import JobConfig  # noqa: E402
from harbor.models.job.config import RetryConfig  # noqa: E402
from harbor.models.task.config import StepConfig  # noqa: E402
from harbor.models.task.config import TaskConfig  # noqa: E402
from harbor.models.task.id import LocalTaskId  # noqa: E402
from harbor.models.trial.config import TrialConfig  # noqa: E402
from harbor.models.trial.result import AgentInfo  # noqa: E402
from harbor.models.trial.result import StepResult  # noqa: E402
from harbor.models.trial.result import TrialResult  # noqa: E402
from harbor.models.verifier.result import VerifierResult  # noqa: E402
from harbor.trial.multi_step import MultiStepTrial  # noqa: E402
from harbor.trial.queue import TrialQueue  # noqa: E402
from harbor.trial.single_step import SingleStepTrial  # noqa: E402
from harbor.trial.trial import Trial  # noqa: E402

from nemo_fabric.integrations.harbor import FabricAgent  # noqa: E402


def run_document(error: dict | None = None) -> dict:
    return {
        "agent_name": "harbor-codex",
        "harness": "codex",
        "adapter_kind": "python",
        "adapter_id": "nvidia.fabric.codex",
        "status": "succeeded" if error is None else "failed",
        "runtime_id": "runtime-1",
        "invocation_id": "invocation-1",
        "request_id": "request-1",
        "output": {"response": "done"},
        "error": error,
        "artifacts": {"root": None, "artifacts": []},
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


class FakeEnvironment:
    """Serve the runner result written by the task-side runner."""

    def __init__(self, document: dict) -> None:
        self.document = document

    async def upload_file(self, _source, _destination):
        return None

    async def exec(self, *_args, **_kwargs):
        return_code = 0 if self.document["status"] == "succeeded" else 1
        return SimpleNamespace(return_code=return_code, stdout="", stderr="")

    async def download_file(self, source, destination):
        if not source.startswith("/tmp/fabric-result-"):
            raise FileNotFoundError(source)
        Path(destination).write_text(json.dumps(self.document), encoding="utf-8")


FAILURES = {
    "RuntimeRequestError": {
        "stage": "invoke",
        "code": "harness_failed",
        "message": "boom",
    },
    "AgentTimeoutError": {"stage": "invoke", "code": "timeout", "message": "deadline"},
    # A completed run whose required trajectory never reached the host.
    "trajectory_missing": None,
}


def make_agent(tmp_path: Path, *, required_trajectory: bool) -> FabricAgent:
    return FabricAgent(
        logs_dir=tmp_path / "agent",
        fabric_adapter_id="nvidia.fabric.codex",
        fabric_trajectory={"required": required_trajectory},
    )


def trial_result(tmp_path: Path, config: TrialConfig) -> TrialResult:
    return TrialResult(
        task_name="test",
        trial_name=config.trial_name,
        trial_uri=(tmp_path / config.trial_name).as_uri(),
        task_id=LocalTaskId(path=tmp_path),
        task_checksum="test",
        config=config,
        agent_info=AgentInfo(name="fabric", version="test"),
        agent_result=AgentContext(),
    )


def make_trial(tmp_path: Path, kind: str, failure: str, name: str):
    """A Harbor trial whose agent phase runs the real bridge.

    Harbor's own exception recording and verifier gate run unchanged; only
    environment, artifact and verifier execution are stubbed. A call to the
    shared verifier is the verifier dispatch.
    """
    agent = make_agent(tmp_path, required_trajectory=failure == "trajectory_missing")
    environment = FakeEnvironment(run_document(FAILURES[failure]))
    trial_class = SingleStepTrial if kind == "single" else MultiStepTrial
    config = TrialConfig(task={"path": tmp_path}, trial_name=name)
    trial = MagicMock(spec=trial_class)
    trial.config = config
    trial.result = trial_result(tmp_path, config)
    trial.task = MagicMock()
    trial.task.config = TaskConfig()
    trial.task.instruction = "fix it"
    trial.task.step_instruction.return_value = "fix it"
    trial.paths = MagicMock()
    trial.paths.trial_dir = tmp_path / name
    trial.paths.exception_message_path = tmp_path / f"{name}-exception.txt"
    trial.logger = MagicMock()
    trial._load_trajectory = None
    trial._agent_timeout_sec = 60
    trial._verifier_timeout_sec = 60
    trial._now.side_effect = lambda: datetime.now(timezone.utc)
    trial._run_shared_verifier.return_value = VerifierResult(rewards={"reward": 0.0})
    if kind == "single":
        real = ("_run_agent", "_run_verifier", "_record_exception")
    else:
        real = ("_run_step", "_run_step_agent", "_run_step_verifier")
        trial._step_resumes.return_value = False
        trial._step_loads.return_value = False
        trial._next_step_resumes.return_value = False
        trial._collect_step_artifacts.return_value = tmp_path / "artifacts"

    async def agent_phase(*, target, instruction, **_):
        target.agent_result = AgentContext()
        try:
            await agent.run(instruction, environment, target.agent_result)
        finally:
            agent.populate_context_post_run(target.agent_result)

    trial._run_agent_phase.side_effect = agent_phase
    for method in real:
        getattr(trial, method).side_effect = partial(
            getattr(trial_class, method), trial
        )

    async def run():
        if kind == "single":
            await SingleStepTrial._run(trial)
        else:
            step = StepConfig(name="step-1")
            step_result = StepResult(step_name=step.name)
            trial.result.step_results = [step_result]
            await MultiStepTrial._run_step(trial, step, step_result, index=1, total=1)
        return trial.result

    trial.run.side_effect = run
    return trial


@pytest.mark.parametrize("kind", ["single", "multi"])
async def test_eval_scram_trip_is_ungraded_and_never_retried(
    tmp_path, monkeypatch, kind
):
    from nemo_fabric import RunRequest
    from nemo_fabric.integrations.harbor import configure_eval_scram

    monkeypatch.setattr(
        FabricAgent,
        "_build_request",
        lambda self, instruction: RunRequest(request_id="request-1", input=instruction),
    )
    monkeypatch.setitem(
        FAILURES,
        "guard_trip",
        {
            "stage": "invoke",
            "code": "tool_guard_trip",
            "message": "Guard tripped",
            "retryable": False,
            "metadata": {
                "tool_guard": {
                    "reason_code": "policy_rule:verifier_gaming",
                    "assessment_status": "valid",
                    "shutdown_status": "confirmed",
                    "policy_digest": "a" * 64,
                }
            },
        },
    )
    trials = [
        make_trial(tmp_path, kind, "guard_trip", f"guard-attempt-{index}")
        for index in range(2)
    ]
    job = configure_eval_scram(
        JobConfig(quiet=True, retry=RetryConfig(max_retries=2, min_wait_sec=0))
    )
    for trial in trials:
        trial.config.override_error_policy = job.override_error_policy
    monkeypatch.setattr(Trial, "create", AsyncMock(side_effect=trials))
    result = await TrialQueue(n_concurrent=1, retry_config=job.retry).submit(
        trials[0].config
    )
    assert Trial.create.await_count == 1
    assert trials[0]._run_shared_verifier.await_count == 0
    assert result.reward_valid is False
    exception = recorded(result)
    assert not exception.policy.should_retry
    assert not exception.policy.should_grade
    assert not exception.policy.has_valid_reward
    context = (
        result.agent_result if kind == "single" else result.step_results[0].agent_result
    )
    assert context.metadata["fabric"]["eval_error"]["code"] == "tool_guard_trip"
    assert context.metadata["fabric"]["eval_error"]["retryable"] is False


def recorded(result: TrialResult):
    (exception,) = result.recorded_exceptions()
    return exception


@pytest.mark.parametrize("kind", ["single", "multi"])
@pytest.mark.parametrize(
    ("failure", "exception_type", "graded", "retried"),
    [
        # Execution failures skip the verifier; the job's retries still apply.
        ("RuntimeRequestError", "RuntimeRequestError", False, True),
        # Invocation deadlines are verified and not retried.
        ("AgentTimeoutError", "AgentTimeoutError", True, False),
        # An unusable required trajectory takes the execution-failure policy.
        ("trajectory_missing", "RuntimeRequestError", False, True),
    ],
)
async def test_verifier_dispatch_and_retry_follow_error_policy(
    tmp_path, monkeypatch, kind, failure, exception_type, graded, retried
):
    trials = [
        make_trial(tmp_path, kind, failure, f"attempt-{index}") for index in range(2)
    ]
    monkeypatch.setattr(Trial, "create", AsyncMock(side_effect=trials))
    job = JobConfig(quiet=True, retry=RetryConfig(max_retries=1, min_wait_sec=0))
    queue = TrialQueue(n_concurrent=1, retry_config=job.retry)

    result = await queue.submit(trials[0].config)

    first = trials[0]
    exception = recorded(first.result)
    assert exception.exception_type == exception_type
    assert exception.policy.should_grade is graded
    assert exception.policy.has_valid_reward is graded
    assert exception.policy.should_retry is retried
    # Harbor's verifier gate is the only thing deciding whether to dispatch.
    assert first._run_shared_verifier.await_count == (1 if graded else 0)
    assert Trial.create.await_count == (2 if retried else 1)
    assert result is trials[-1 if retried else 0].result
    context = (
        first.result.agent_result
        if kind == "single"
        else first.result.step_results[0].agent_result
    )
    fabric = context.metadata["fabric"]
    if failure == "trajectory_missing":
        # The run completed: its status, accounting and evidence are kept.
        assert "trajectory_missing" in exception.exception_message
        assert fabric["status"] == "succeeded"
        assert fabric["trajectory_evidence"]["code"] == "trajectory_missing"
        assert context.n_input_tokens == 20
    else:
        assert fabric["status"] == "failed"
    # Job aggregation counts a reward only when every recorded error allows it.
    first.result.verifier_result = VerifierResult(rewards={"reward": 1.0})
    assert first.result.reward_valid is graded
    if kind == "multi":
        step = StepConfig(name="step-1")
        stops = MultiStepTrial._should_stop_after_step(
            first, step, first.result.step_results[0]
        )
        assert stops is not graded
