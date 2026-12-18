# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Harbor policy and consumer job cancellation use structured guard failures."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("harbor.models.trial.error_policy")

from harbor.job import Job  # noqa: E402
from harbor.models.agent.context import AgentContext  # noqa: E402
from harbor.models.job.config import JobConfig, RetryConfig  # noqa: E402
from harbor.models.trial.config import TrialConfig  # noqa: E402
from harbor.models.trial.error_policy import ErrorPolicyOverride  # noqa: E402
from harbor.models.trial.result import ExceptionInfo  # noqa: E402
from nemo_fabric import FabricConfigError  # noqa: E402
from nemo_fabric.integrations.harbor import (  # noqa: E402
    EvalScram,
    EvalScramError,
    EvalScramFailure,
    configure_eval_scram,
)
from nemo_fabric.integrations.harbor.fabric_agent import _HarborEvalScramError  # noqa: E402


@pytest.fixture(name="guard_failure")
def guard_failure_fixture():
    return EvalScramFailure(
        reason_code="policy_rule:verifier_gaming",
        assessment_status="valid",
        shutdown_status="confirmed",
        runtime_id="runtime-1",
        invocation_id="invoke-1",
        request_id="request-1",
        tool_call_id="call-1",
        policy_digest="a" * 64,
    )


@pytest.fixture(name="guard_event")
def guard_event_fixture(tmp_path, guard_failure):
    context = AgentContext(
        metadata={"fabric": {"eval_error": guard_failure.model_dump(mode="json")}}
    )
    result = SimpleNamespace(
        agent_result=context, step_results=None, exception_info=None
    )
    config = TrialConfig(task={"path": tmp_path}, trial_name="guarded-trial")
    return SimpleNamespace(
        result=result, config=config, trial_id="trial-1", trial_name="guarded-trial"
    )


@pytest.fixture(name="job_factory")
def job_factory_fixture(tmp_path):
    def factory(name="job"):
        job = MagicMock(spec=Job)
        job.config = configure_eval_scram(
            JobConfig(quiet=True, retry=RetryConfig(max_retries=3, min_wait_sec=0))
        )
        job.job_dir = tmp_path / name
        job.job_dir.mkdir()
        hooks = {"start": [], "agent_end": [], "end": []}
        job.on_trial_started.side_effect = hooks["start"].append
        job.on_agent_ended.side_effect = hooks["agent_end"].append
        job.on_trial_ended.side_effect = hooks["end"].append
        job.hooks = hooks
        return job

    return factory


def test_guard_and_auxiliary_role_are_forwarded_to_task_payload(tmp_path):
    import os

    os.environ["NVIDIA_API_KEY"] = "local"
    from nemo_fabric.integrations.harbor import FabricAgent

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    decision = {
        "provider": "nvidia",
        "model": "nvidia/nemotron-3.5-decision-8b",
        "base_url": "https://decision.example/v1",
        "api_key_env": "NVIDIA_API_KEY",
    }
    agent = FabricAgent(
        logs_dir=tmp_path / "agent",
        fabric_adapter_id="nvidia.fabric.pi",
        fabric_model_config={
            "provider": "openai",
            "model": "gpt-4.1-mini",
            "api_key_env": "NVIDIA_API_KEY",
        },
        fabric_auxiliary_models={"decision": decision},
        fabric_enabled_tools=["read", "write"],
        fabric_tool_guard={
            "model": "decision",
            "policy_file": "policies/guard.yaml",
            "verdicts": ["allow", "block", "trip"],
        },
        fabric_environment_env={"NVIDIA_API_KEY": "${NVIDIA_API_KEY}"},
        fabric_config_bundle=bundle,
    )
    payload = agent._build_spec("Write a public report")
    assert payload.config.models["decision"].model == decision["model"]
    assert payload.config.models["default"].model == "gpt-4.1-mini"
    assert str(payload.config.tools.guard.policy_file) == "policies/guard.yaml"
    assert str(payload.config_base_dir) == "/tmp/nemo-fabric-config"
    assert "NVIDIA_API_KEY" in payload.environment_env_names
    assert "NVIDIA_API_KEY" not in payload.config.environment.env
    with pytest.raises(ValueError):
        FabricAgent(
            logs_dir=tmp_path / "bad",
            fabric_adapter_id="nvidia.fabric.pi",
            fabric_auxiliary_models={
                "decision": {**decision, "api_key": "must-not-be-inline"}
            },
        )


def test_explicit_policy_is_copied_nonretryable_and_ungraded(guard_failure):
    original = JobConfig(retry=RetryConfig(max_retries=3))
    configured = configure_eval_scram(original)
    assert original.retry.is_retryable("RuntimeRequestError")
    assert not configured.retry.is_retryable("RuntimeRequestError")
    error = ExceptionInfo.from_exception(
        _HarborEvalScramError(guard_failure),
        override_error_policy=configured.override_error_policy,
    )
    assert not error.policy.should_retry
    assert not error.policy.should_grade
    assert not error.policy.has_valid_reward
    assert isinstance(_HarborEvalScramError(guard_failure), EvalScramError)
    original.override_error_policy = {
        "RuntimeRequestError": ErrorPolicyOverride(should_grade=True)
    }
    with pytest.raises(FabricConfigError, match="conflicts"):
        configure_eval_scram(original)


@pytest.mark.parametrize("identity", ["", "runtime-1"])
def test_invalid_trip_evidence_remains_a_control_error(identity):
    from nemo_fabric import RunResult

    result = MagicMock(spec=RunResult)
    result.runtime_id = identity
    result.invocation_id = "invoke-1"
    result.request_id = "request-1"
    result.error = SimpleNamespace(code="tool_guard_trip", metadata={})
    failure = EvalScramFailure.from_result(result)
    assert failure.code == "eval_scram_signal_invalid"
    assert failure.assessment_status == "error"
    assert failure.shutdown_status == "unknown"


async def test_trip_cancels_active_job_latches_reentry_and_persists(
    job_factory, guard_event
):
    job = job_factory()
    cancelled = asyncio.Event()
    active = asyncio.Event()

    async def worker():
        try:
            active.set()
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def run():
        task = asyncio.create_task(worker())
        try:
            await active.wait()
            for hook in job.hooks["agent_end"]:
                await hook(guard_event)
            await asyncio.Event().wait()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    job.run = AsyncMock(side_effect=run)
    controller = EvalScram()
    with pytest.raises(EvalScramError) as caught:
        await controller.run_job(job)
    assert cancelled.is_set()
    assert caught.value.eval_error.reason_code == "policy_rule:verifier_gaming"
    assert caught.value.eval_error.job_shutdown_status == "settled"
    assert guard_event.result.exception_info.exception_type == "RuntimeRequestError"
    assert not guard_event.result.exception_info.policy.should_grade
    saved = EvalScramFailure.model_validate_json(
        (job.job_dir / "eval-scram.json").read_text()
    )
    assert saved == controller.failure
    with pytest.raises(EvalScramError):
        await controller.run_job(job)
    assert job.run.await_count == 1
    with pytest.raises(RuntimeError, match="latched"):
        await job.hooks["start"][0](guard_event)


async def test_pending_cleanup_is_bounded_and_prevents_reset(job_factory, guard_event):
    job = job_factory()
    release = asyncio.Event()

    async def run():
        try:
            for hook in job.hooks["agent_end"]:
                await hook(guard_event)
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            # Simulate a job waiting for environment cleanup after cancellation.
            await release.wait()

    job.run = AsyncMock(side_effect=run)
    controller = EvalScram(shutdown_timeout_seconds=0.01)
    try:
        with pytest.raises(EvalScramError) as caught:
            await controller.run_job(job)
        assert caught.value.eval_error.job_shutdown_status == "pending"
        with pytest.raises(FabricConfigError, match="pending"):
            controller.reset()
    finally:
        release.set()
        assert await controller.wait_for_shutdown()
    controller.reset()
    assert controller.failure is None


async def test_caller_cancellation_retains_cleanup_ownership(job_factory):
    job = job_factory()
    active, cleanup, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def run():
        try:
            active.set()
            await asyncio.Event().wait()
        finally:
            cleanup.set()
            await release.wait()

    job.run = AsyncMock(side_effect=run)
    controller = EvalScram()
    caller = asyncio.create_task(controller.run_job(job))
    await active.wait()
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    await cleanup.wait()
    try:
        with pytest.raises(FabricConfigError, match="pending cleanup"):
            await controller.run_job(job_factory("replacement"))
        assert controller.failure is None
    finally:
        release.set()
        assert await controller.wait_for_shutdown()
    controller.reset()


@pytest.mark.parametrize(
    "multi,malformed", [(False, False), (True, False), (True, True)]
)
async def test_step_evidence_and_duplicate_or_invalid_notifications(
    guard_event, multi, malformed
):
    if malformed:
        guard_event.result.agent_result.metadata["fabric"]["eval_error"] = {
            "unexpected": "data"
        }
    if multi:
        guard_event.result.step_results = [
            SimpleNamespace(
                agent_result=guard_event.result.agent_result, exception_info=None
            )
        ]
        guard_event.result.agent_result = None
    controller = EvalScram()
    await controller.observe_trial(guard_event)
    first = controller.failure
    await controller.observe_trial(guard_event)
    assert controller.failure is first
    assert first.code == (
        "eval_scram_signal_invalid" if malformed else "tool_guard_trip"
    )
    assert first.assessment_status == ("error" if malformed else "valid")


async def test_cleanup_failure_cannot_replace_trip_and_output_failure_is_recorded(
    job_factory, guard_event, monkeypatch
):
    job = job_factory()

    async def run():
        try:
            for hook in job.hooks["agent_end"]:
                await hook(guard_event)
            await asyncio.Event().wait()
        finally:
            raise RuntimeError("private cleanup detail")

    job.run = AsyncMock(side_effect=run)
    monkeypatch.setattr(
        "nemo_fabric.integrations.harbor.eval_scram.os.replace",
        MagicMock(side_effect=OSError("private path")),
    )
    controller = EvalScram()
    with pytest.raises(EvalScramError) as caught:
        await controller.run_job(job)
    failure = caught.value.eval_error
    assert failure.reason_code == "policy_rule:verifier_gaming"
    assert failure.job_cleanup_error_type == "RuntimeError"
    assert failure.evidence_error == "write_failed"
    assert "private" not in failure.model_dump_json()


async def test_late_guard_evidence_invalidates_an_existing_timeout_reward(guard_event):
    from harbor.trial.errors import AgentTimeoutError

    guard_event.result.exception_info = ExceptionInfo.from_exception(
        AgentTimeoutError("timeout")
    )
    controller = EvalScram()
    await controller.observe_trial(guard_event)
    assert guard_event.result.exception_info.exception_type == "RuntimeRequestError"
    assert not guard_event.result.exception_info.policy.has_valid_reward
    assert (
        guard_event.result.agent_result.metadata["fabric"]["preceding_exception_type"]
        == "AgentTimeoutError"
    )


async def test_job_requires_explicit_policy_and_fresh_directory(job_factory):
    job = job_factory()
    controller = EvalScram()
    job.config = JobConfig()
    with pytest.raises(FabricConfigError, match="configure_eval_scram"):
        await controller.run_job(job)
    job.config = configure_eval_scram(job.config)
    (job.job_dir / "eval-scram.json").write_text(json.dumps({"previous": "trip"}))
    with pytest.raises(FabricConfigError, match="fresh"):
        await controller.run_job(job)
    job.run.assert_not_called()
