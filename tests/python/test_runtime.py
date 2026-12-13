# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the public Runtime lifecycle."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from contextlib import AsyncExitStack
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from nemo_fabric import (
    Fabric,
    FabricConfig,
    FabricConfigError,
    FabricError,
    FabricNativeUnavailableError,
    FabricRuntimeError,
    FabricStateError,
    HarnessConfig,
    MetadataConfig,
    RunRequest,
    RunResult,
    RuntimeConfig,
    Runtime,
    RuntimeStatus,
)
from nemo_fabric import client as client_mod
from nemo_fabric import runtime as runtime_mod


def _plan() -> dict[str, Any]:
    config = {
        "metadata": {"name": "demo"},
        "harness": {"adapter_id": "test.fabric.shim"},
        "runtime": {},
    }
    return {
        "agent_name": "demo",
        "base_dir": ".",
        "config": config,
        "adapter_descriptor": {
            "descriptor": {
                "adapter_id": "test.fabric.shim",
                "harness": "hermes",
                "adapter_kind": "python",
            }
        },
        "capabilities": {
            "service": False,
            "streaming": False,
            "updates": False,
            "cancellation": False,
        },
    }


def _runtime(runtime_id: str = "runtime-1") -> dict[str, Any]:
    return {
        "runtime_id": runtime_id,
        "runtime_binding": "fabric-runtime-binding-test",
        "agent_name": "demo",
        "harness": "hermes",
        "adapter_kind": "python",
        "adapter_id": "test.fabric.shim",
        "environment": {
            "environment_id": "environment-1",
            "provider": "local",
            "control_location": "external_control",
            "ownership": "caller_owned",
        },
    }


def _config() -> FabricConfig:
    return FabricConfig(
        metadata=MetadataConfig(name="demo"),
        harness=HarnessConfig(adapter_id="test.fabric.shim"),
        runtime=RuntimeConfig(),
    )


async def _wait_for(event: threading.Event, timeout: float = 2.0) -> bool:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not event.is_set() and loop.time() < deadline:
        await asyncio.sleep(0.001)
    return event.is_set()


@pytest.fixture(name="mock_native")
def mock_native_fixture() -> MagicMock:
    mock_native = MagicMock()
    mock_native.requests = []
    mock_native.plan_config.side_effect = lambda config_json, base_dir: json.dumps(
        _plan()
    )
    mock_native.start_runtime.return_value = json.dumps(_runtime())
    mock_native.start_runtime_in.side_effect = lambda plan, environment: (
        mock_native.start_runtime(plan)
    )

    def invoke(plan_json: str, runtime_json: str, request_json: str) -> str:
        request = json.loads(request_json)
        runtime = json.loads(runtime_json)
        mock_native.requests.append(request)
        turn = len(mock_native.requests)
        return json.dumps(
            {
                "agent_name": "demo",
                "harness": "hermes",
                "adapter_kind": "python",
                "adapter_id": "test.fabric.shim",
                "runtime_id": runtime["runtime_id"],
                "invocation_id": f"invocation-{turn}",
                "request_id": request["request_id"],
                "status": "succeeded",
                "output": {
                    "messages": [
                        {"role": "user", "content": request["input"]},
                        {"role": "assistant", "content": f"reply-{turn}"},
                    ]
                },
                "artifacts": {"artifacts": []},
                "events": [],
            }
        )

    mock_native.invoke_runtime.side_effect = invoke
    mock_native.stop_runtime.return_value = json.dumps([])
    mock_native.finalize_run_result.side_effect = lambda result_json, limit: result_json
    return mock_native


@pytest.fixture(name="native_client")
def native_client_fixture(
    monkeypatch: pytest.MonkeyPatch,
    mock_native: MagicMock,
) -> Fabric:
    monkeypatch.setattr(client_mod, "_native", mock_native)
    return Fabric()


def _runtime_wrapper(
    mock_native: MagicMock,
    *,
    runtime_id: str = "runtime-1",
    overrides: dict[str, Any] | None = None,
) -> Runtime:
    client = Fabric()
    client._native_module = lambda: mock_native  # type: ignore[method-assign]
    return Runtime(
        client=client,
        plan=_plan(),
        runtime=_runtime(runtime_id),
        overrides=overrides,
    )


@pytest.mark.parametrize("first_is_streamed", [False, True])
async def test_hermes_request_replay_across_replacement_and_relay_streaming(
    native_client, mock_native, first_is_streamed, tmp_path
):
    reference = {
        "schema_version": "fabric.session_ref/v1alpha1",
        "adapter_id": "nvidia.fabric.hermes",
        "session_id": "native-1",
    }
    plan = _plan()
    artifacts = str(tmp_path / "artifacts")
    plan["config"]["runtime"] = {"keep_state": True, "artifacts": artifacts}
    plan["capabilities"]["session_resume"] = True
    plan["adapter_descriptor"]["descriptor"]["adapter_id"] = "nvidia.fabric.hermes"
    handle = {
        **_runtime(),
        "adapter_id": "nvidia.fabric.hermes",
        "session_ref": reference,
    }
    runtime = Runtime(client=native_client, plan=plan, runtime=handle)
    payload = RunRequest(request_id="stable-request", input="One task").to_mapping()
    original = await runtime._invoke_payload(
        payload, allow_plugin_resume=not first_is_streamed
    )
    runtime._adopt_plugin_runtime(plan, {**handle, "runtime_id": "runtime-2"})
    mock_native.invocation_result.return_value = json.dumps(original.to_mapping())

    replay = await runtime._invoke_payload(
        payload, allow_plugin_resume=first_is_streamed
    )

    assert replay.to_mapping() == original.to_mapping()
    mock_native.invoke_runtime.assert_called_once()
    mock_native.invocation_result.assert_called_once_with(
        artifacts, "demo", "runtime-1", "stable-request"
    )


@pytest.mark.parametrize(
    "outcome", ["resumed", "start_failed", "start_rejected", "stream_finished"]
)
async def test_plugin_cold_resume_updates_the_handle_and_client_registry(
    native_client, mock_native, outcome, monkeypatch
):
    reference = {
        "schema_version": "fabric.session_ref/v1alpha1",
        "adapter_id": "nvidia.fabric.hermes",
        "session_id": "native-1",
    }
    plan = _plan()
    plan["config"]["runtime"] = {"keep_state": True, "artifacts": "/artifacts"}
    plan["capabilities"]["session_resume"] = True
    plan["adapter_descriptor"]["descriptor"]["adapter_id"] = "nvidia.fabric.hermes"
    handle = {
        **_runtime(),
        "adapter_id": "nvidia.fabric.hermes",
        "session_ref": reference,
    }
    replacement = {**handle, "runtime_id": "runtime-2"}
    original = mock_native.invoke_runtime.side_effect

    def invoke(*args):
        result = json.loads(original(*args))
        result.update(adapter_id="nvidia.fabric.hermes", session_ref=reference)
        if result["runtime_id"] == "runtime-1":
            result.update(
                status="failed",
                error={
                    "stage": "invoke",
                    "code": "hermes_plugin_restart_required",
                    "message": "restart",
                },
                output={
                    "plugin_restart": {
                        "fingerprint": "a" * 64,
                        "before_invocation": False,
                    }
                },
            )
        return json.dumps(result)

    mock_native.invoke_runtime.side_effect = invoke
    mock_native.start_runtime.return_value = json.dumps(replacement)
    runtime = Runtime(client=native_client, plan=plan, runtime=handle)
    native_client._runtimes["runtime-1"] = runtime
    if outcome == "stream_finished":
        collector = MagicMock()
        collector.register = AsyncMock()
        collector.deregister = AsyncMock()

        async def records(*_args, **_kwargs):
            yield {"record": "old invocation"}

        collector.stream = records
        runtime._collector_client = collector
        stream = runtime.invoke_stream(
            request=RunRequest(request_id="stream", input="task")
        )
        assert [record async for record in stream] == [{"record": "old invocation"}]
        result = await stream.result()
        assert result.request_id == "stream"
        assert result.error.code == "hermes_plugin_restart_required"
        assert runtime.runtime_id == "runtime-1"
        mock_native.start_runtime_in.assert_not_called()
        mock_native.stop_runtime.assert_not_called()
        return
    original_record = native_client._record_stopped_runtime

    def record(owner, **kwargs):
        if owner.runtime_id == "runtime-1" and kwargs.get("replaced"):
            assert owner.status is RuntimeStatus.ACTIVE
        return original_record(owner, **kwargs)

    monkeypatch.setattr(native_client, "_record_stopped_runtime", record)

    def start(*args):
        assert "runtime-1" not in native_client._runtimes
        assert native_client._stopped_status["runtime-1"][1].handle is None
        if outcome == "start_rejected":
            raise RuntimeError("replacement rejected before startup")
        return json.dumps(replacement)

    mock_native.start_runtime.side_effect = start
    if outcome == "start_rejected":
        with pytest.raises(FabricRuntimeError):
            await runtime.invoke(input="original task")
        assert runtime.status is RuntimeStatus.STOPPED
        assert not native_client._runtimes
        assert not native_client._pending_runtime_starts
        return
    if outcome == "start_failed":
        error = RuntimeError("cleanup unconfirmed")
        error.code = "cleanup_unconfirmed"
        error._fabric_cleanup_runtime_handle = replacement
        mock_native.start_runtime.side_effect = error
        with pytest.raises(FabricRuntimeError) as caught:
            await runtime.invoke(input="original task")
        assert caught.value.cleanup_runtime is runtime
        assert caught.value.cleanup_runtime.runtime_id == "runtime-2"
        assert runtime._plan.session_ref.session_id == "native-1"
    else:
        result = await runtime.invoke(input="original task")
        assert result.status == "succeeded"
        assert runtime.runtime_id == result.runtime_id == "runtime-2"
    assert runtime.session_ref.session_id == "native-1"
    assert native_client._runtimes == {"runtime-2": runtime}
    assert "runtime-1" in native_client._stopped_status
    await runtime.stop()
    assert (
        json.loads(mock_native.stop_runtime.call_args.args[1])["runtime_id"]
        == "runtime-2"
    )


@pytest.mark.parametrize("cancel_invocation", [False, True])
async def test_stop_settles_an_invocation_when_the_default_executor_is_full(
    mock_native, cancel_invocation
):
    runtime = _runtime_wrapper(mock_native)
    loop = asyncio.get_running_loop()
    await asyncio.to_thread(lambda: None)
    previous = loop._default_executor
    occupied, release, stopped = threading.Event(), threading.Event(), threading.Event()
    original_invoke = mock_native.invoke_runtime.side_effect

    def invoke(*args):
        assert stopped.wait(5)
        return original_invoke(*args)

    def stop(*args):
        stopped.set()
        return json.dumps([])

    mock_native.invoke_runtime.side_effect = invoke
    mock_native.stop_runtime.side_effect = stop
    with ThreadPoolExecutor(max_workers=1) as executor:
        loop.set_default_executor(executor)
        worker = asyncio.create_task(
            asyncio.to_thread(lambda: (occupied.set(), release.wait(5)))
        )
        invoking = None
        stopping = None
        try:
            async with asyncio.timeout(1):
                while not occupied.is_set():
                    await asyncio.sleep(0)
            invoking = asyncio.create_task(runtime.invoke(input="queued turn"))
            async with asyncio.timeout(1):
                while runtime._current_task is not invoking:
                    await asyncio.sleep(0)
            if cancel_invocation:
                invoking.cancel()
            stopping = asyncio.create_task(runtime.stop())
            done, _ = await asyncio.wait({stopping}, timeout=0.5)
            completed_before_release = stopping in done
        finally:
            release.set()
            stopped.set()
            await worker
            if invoking is not None:
                outcome = (await asyncio.gather(invoking, return_exceptions=True))[0]
            if stopping is not None:
                await stopping
            loop.set_default_executor(previous)
    assert isinstance(outcome, asyncio.CancelledError) == cancel_invocation
    assert completed_before_release
    assert runtime.status is RuntimeStatus.STOPPED


@pytest.mark.parametrize("invoke_fails", [False, True])
async def test_one_shot_retains_a_cleanup_runtime_without_exposing_its_handle(
    native_client, mock_native, invoke_fails
):
    handle = _runtime()
    handle["environment"]["env"] = {"RECOVERY_TEST_SECRET": "private-cleanup-value"}
    mock_native.start_runtime.return_value = json.dumps(handle)
    original = FabricRuntimeError(
        "test invocation failure", stage="invoke", code="test_failure"
    )
    if invoke_fails:
        mock_native.invoke_runtime.side_effect = original
    mock_native.stop_runtime.side_effect = [
        FabricRuntimeError(
            "test cleanup failure", stage="stop", code="cleanup_unconfirmed"
        ),
        json.dumps([]),
    ]
    with pytest.raises(FabricRuntimeError) as caught:
        await native_client.run(_config(), input="hello")
    if invoke_fails:
        assert caught.value is original
    cleanup_runtime = caught.value.cleanup_runtime
    assert isinstance(cleanup_runtime, Runtime)
    assert cleanup_runtime.handle.runtime_id == "runtime-1"
    assert "private-cleanup-value" not in repr(caught.value)
    assert "fabric-runtime-binding-test" not in json.dumps(caught.value.details)
    await cleanup_runtime.stop()
    assert cleanup_runtime.status is RuntimeStatus.STOPPED
    assert mock_native.stop_runtime.call_count == 2


@pytest.mark.parametrize("invoke_fails", [False, True])
async def test_result_storage_failure_preserves_pending_cleanup(
    native_client, mock_native, invoke_fails
):
    if invoke_fails:
        mock_native.invoke_runtime.side_effect = FabricRuntimeError(
            "synthetic invoke failure", stage="invoke", code="host_crashed"
        )
    mock_native.stop_runtime.side_effect = FabricRuntimeError(
        "synthetic cleanup failure", stage="stop", code="cleanup_unconfirmed"
    )
    method = "_finish_failed_run_result" if invoke_fails else "_save_run_result"
    getattr(mock_native, method).side_effect = RuntimeError("synthetic storage failure")
    with pytest.raises(FabricRuntimeError) as caught:
        await native_client.run(_config(), input="synthetic work")
    assert caught.value.code == "result_storage_failed"
    recovery = caught.value.cleanup_runtime
    assert isinstance(recovery, Runtime)
    mock_native.stop_runtime.side_effect = None
    await recovery.stop()
    assert recovery.status is RuntimeStatus.STOPPED


async def test_cancelled_one_shot_retains_a_cleanup_runtime(native_client, mock_native):
    entered, release = threading.Event(), threading.Event()

    def stop(*args):
        if mock_native.stop_runtime.call_count == 1:
            entered.set()
            assert release.wait(5)
            raise FabricRuntimeError(
                "test cleanup failure", stage="stop", code="cleanup_unconfirmed"
            )
        return json.dumps([])

    mock_native.stop_runtime.side_effect = stop
    running = asyncio.create_task(native_client.run(_config(), input="hello"))
    try:
        async with asyncio.timeout(2):
            while not entered.is_set():
                await asyncio.sleep(0.01)
        running.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError) as caught:
            await running
        await caught.value.cleanup_runtime.stop()
        assert mock_native.stop_runtime.call_count == 2
    finally:
        release.set()
        await asyncio.gather(running, return_exceptions=True)


async def test_stop_does_not_wait_for_a_saturated_default_executor(mock_native):
    runtime = _runtime_wrapper(mock_native)
    loop = asyncio.get_running_loop()
    await asyncio.to_thread(lambda: None)
    previous_executor = loop._default_executor
    entered, release = threading.Event(), threading.Event()

    def occupy_worker():
        entered.set()
        release.wait(5)

    with ThreadPoolExecutor(max_workers=1) as executor:
        loop.set_default_executor(executor)
        occupied = asyncio.create_task(asyncio.to_thread(occupy_worker))
        try:
            async with asyncio.timeout(3):
                while not entered.is_set():
                    await asyncio.sleep(0.01)
            stopping = asyncio.create_task(runtime.stop())
            try:
                completed, _ = await asyncio.wait({stopping}, timeout=0.5)
            finally:
                release.set()
                await stopping
        finally:
            release.set()
            await occupied
            loop.set_default_executor(previous_executor)
    assert stopping in completed
    mock_native.stop_runtime.assert_called_once()


async def test_remote_one_shot_does_not_write_to_local_result_storage(mock_native):
    runtime = _runtime()
    runtime["environment"]["provider"] = "openshell"
    mock_native.start_runtime.return_value = json.dumps(runtime)
    result = await runtime_mod._run_native_lifecycle(
        mock_native, _plan(), {"request_id": "remote-request", "input": "remote work"}
    )
    assert result["status"] == "succeeded"
    mock_native._save_run_result.assert_not_called()


async def test_final_save_failure_retains_one_shot_recovery_evidence(mock_native):
    mock_native._save_run_result.side_effect = RuntimeError("storage unavailable")
    with pytest.raises(FabricRuntimeError) as caught:
        await runtime_mod._run_native_lifecycle(
            mock_native, _plan(), {"request_id": "saved-request", "input": "hello"}
        )
    assert caught.value.stage == "result"
    evidence = caught.value.details["runtime_evidence"]
    assert evidence["runtime_id"] == "runtime-1"
    assert evidence["request_id"] == "saved-request"
    assert evidence["cleanup"] == "completed"
    assert evidence["partial_result"]["status"] == "succeeded"


@pytest.mark.parametrize("stage", ["start", "invoke", "stop"])
@pytest.mark.parametrize(
    ("error_type", "native_code", "expected_code"),
    [
        (TimeoutError, "native_timeout", "timeout"),
        (RuntimeError, None, None),
        (RuntimeError, "adapter_failed", "adapter_failed"),
    ],
)
async def test_deadline_identity_survives_stateful_sdk_boundaries(
    native_client, mock_native, stage, error_type, native_code, expected_code
):
    error = error_type("deadline-looking text")
    if native_code is not None:
        error.code = native_code
    details = {
        "owner": "fabric_runtime",
        "timeout_seconds": 300,
        "cause_code": "host_timeout",
    }
    if expected_code == "timeout":
        error.details = details
    if stage == "start":
        mock_native.start_runtime.side_effect = error
        operation = native_client.start_runtime(_config())
    else:
        runtime = await native_client.start_runtime(_config())
        if stage == "invoke":
            mock_native.invoke_runtime.side_effect = error
            operation = runtime.invoke(input="test")
        else:
            mock_native.stop_runtime.side_effect = error
            operation = runtime.stop()
    with pytest.raises(FabricRuntimeError) as caught:
        await operation
    assert caught.value.stage == stage
    assert caught.value.code == expected_code
    assert caught.value.__cause__ is error
    assert caught.value.details == (details if expected_code == "timeout" else {})
    if stage == "invoke":
        await runtime.stop()


@pytest.mark.parametrize("stage", ["start", "invoke"])
async def test_one_shot_deadline_preserves_stage_and_cleanup(
    native_client, mock_native, stage
):
    getattr(mock_native, f"{stage}_runtime").side_effect = TimeoutError("deadline")
    with pytest.raises(FabricRuntimeError) as caught:
        await native_client.run(_config(), input="test")
    assert caught.value.code == "timeout"
    assert caught.value.stage == stage
    if stage == "invoke":
        mock_native.stop_runtime.assert_called_once()
    else:
        mock_native.stop_runtime.assert_not_called()


@pytest.mark.parametrize("structured", [False, True])
async def test_one_shot_stop_deadline_has_canonical_result_error(
    native_client, mock_native, structured
):
    details = {
        "owner": "fabric_runtime",
        "timeout_seconds": 300,
        "cause_code": "host_timeout",
    }
    error = (
        FabricRuntimeError("deadline", stage="stop", code="timeout", details=details)
        if structured
        else TimeoutError("deadline")
    )
    error.details = details
    mock_native.stop_runtime.side_effect = error
    result = await native_client.run(_config(), input="test")
    assert result.status == "failed"
    assert result.error.stage == "stop"
    assert result.error.code == "timeout"

    assert result.error.metadata == details


@pytest.mark.parametrize("stage", ["start", "invoke"])
async def test_one_shot_preserves_existing_structured_error(
    native_client, mock_native, stage
):
    error = FabricRuntimeError("existing", stage=stage, code="adapter_failed")
    getattr(mock_native, f"{stage}_runtime").side_effect = error
    with pytest.raises(FabricRuntimeError) as caught:
        await native_client.run(_config(), input="test")
    assert caught.value is error


async def test_start_runtime_supports_typed_source_and_base_dir(
    native_client: Fabric,
    mock_native: MagicMock,
):
    typed_runtime = await native_client.start_runtime(
        _config(),
        base_dir=".",
    )

    assert typed_runtime.runtime_id == "runtime-1"
    assert mock_native.plan_config.call_args.args[1] == "."


async def test_start_runtime_preserves_start_stage(
    native_client: Fabric,
    mock_native: MagicMock,
):
    mock_native.start_runtime.side_effect = RuntimeError("start failed")

    with pytest.raises(FabricRuntimeError, match="start failed") as caught:
        await native_client.start_runtime(_config())

    assert caught.value.stage == "start"


async def test_start_runtime_rejects_invalid_overrides_before_start(
    native_client: Fabric,
    mock_native: MagicMock,
):
    with pytest.raises(FabricConfigError, match="keys must be strings"):
        await native_client.start_runtime(
            _config(),
            overrides={"nested": {1: "invalid"}},  # type: ignore[dict-item]
        )

    mock_native.start_runtime.assert_not_called()


async def test_start_runtime_rejects_cyclic_overrides_before_start(
    native_client: Fabric,
    mock_native: MagicMock,
):
    overrides: dict[str, Any] = {}
    overrides["cycle"] = overrides

    with pytest.raises(FabricConfigError, match="JSON-compatible"):
        await native_client.start_runtime(_config(), overrides=overrides)

    mock_native.start_runtime.assert_not_called()


async def test_runtime_reuses_runtime_and_orders_turns(mock_native: MagicMock):
    runtime = _runtime_wrapper(mock_native)

    first = await runtime.invoke(input="one")
    second = await runtime.invoke(input="two")

    assert isinstance(first, RunResult)
    assert first.runtime_id == second.runtime_id == "runtime-1"
    assert [request["input"] for request in mock_native.requests] == ["one", "two"]
    assert runtime.messages[-1]["content"] == "reply-2"
    assert len(runtime.invocations) == 2


@pytest.mark.parametrize(
    "code",
    [
        "request_conflict",
        "invocation_pending",
        "stream_replay_unsupported",
        "result_unavailable",
        "invalid_result_target",
    ],
)
@pytest.mark.parametrize("structured", [False, True])
async def test_request_rejection_keeps_runtime_usable(mock_native, code, structured):
    error = (
        FabricRuntimeError("request rejected", stage="invoke", code=code)
        if structured
        else RuntimeError("request rejected")
    )
    error.code = code
    invoke = mock_native.invoke_runtime.side_effect
    mock_native.invoke_runtime.side_effect = error
    runtime = _runtime_wrapper(mock_native)
    try:
        with pytest.raises(FabricRuntimeError) as caught:
            await runtime.invoke(input="rejected")
        assert caught.value.code == code
        assert runtime.status is RuntimeStatus.ACTIVE
        if structured:
            assert caught.value is error
        else:
            assert caught.value.__cause__ is error
        mock_native.invoke_runtime.side_effect = invoke
        fresh = await runtime.invoke(input="fresh")
        assert fresh.status == "succeeded"
    finally:
        await runtime.stop()


@pytest.mark.parametrize("code", [None, "host_crashed", "result_storage_failed"])
async def test_native_invoke_failure_marks_runtime_failed(mock_native: MagicMock, code):
    error = RuntimeError("invoke failed")
    error.code = code
    mock_native.invoke_runtime.side_effect = error
    runtime = _runtime_wrapper(mock_native)

    with pytest.raises(FabricRuntimeError, match="invoke failed"):
        await runtime.invoke(input="hello")

    assert runtime.status is RuntimeStatus.FAILED
    with pytest.raises(FabricStateError, match="failed"):
        await runtime.invoke(input="too late")

    await runtime.stop()
    assert runtime.status is RuntimeStatus.STOPPED
    mock_native.stop_runtime.assert_called_once()


async def test_failed_invoke_is_not_masked_by_context_cleanup(mock_native: MagicMock):
    mock_native.invoke_runtime.side_effect = RuntimeError("invoke failed")
    runtime = _runtime_wrapper(mock_native)

    with pytest.raises(FabricRuntimeError, match="invoke failed"):
        async with runtime:
            await runtime.invoke(input="hello")

    assert runtime.status is RuntimeStatus.STOPPED
    mock_native.stop_runtime.assert_called_once()


async def test_failed_cleanup_does_not_mask_invoke_failure(mock_native: MagicMock):
    mock_native.invoke_runtime.side_effect = RuntimeError("invoke failed")
    mock_native.stop_runtime.side_effect = RuntimeError("stop failed")
    runtime = _runtime_wrapper(mock_native)

    with pytest.raises(FabricRuntimeError, match="invoke failed") as caught:
        async with runtime:
            await runtime.invoke(input="hello")

    assert runtime.status is RuntimeStatus.FAILED
    assert caught.value.__notes__ == ["runtime cleanup failed: stop failed"]
    mock_native.stop_runtime.assert_called_once()


async def test_stop_logs_collector_deregistration_failure(
    mock_native: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    runtime = _runtime_wrapper(mock_native)
    mock_deregister = AsyncMock(side_effect=RuntimeError("collector unavailable"))
    mock_close = AsyncMock()
    monkeypatch.setattr(runtime, "_deregister_requests", mock_deregister)
    monkeypatch.setattr(runtime, "_close_streaming_resources", mock_close)

    with caplog.at_level(logging.WARNING, logger=runtime_mod.logger.name):
        await runtime.stop()

    assert runtime.status is RuntimeStatus.STOPPED
    assert "ATOF collector deregistration failed during runtime shutdown" in caplog.text
    mock_native.stop_runtime.assert_called_once()
    mock_deregister.assert_awaited_once()
    mock_close.assert_awaited_once()


async def test_stop_preserves_native_failure_when_collector_deregistration_fails(
    mock_native: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    mock_native.stop_runtime.side_effect = RuntimeError("native stop failed")
    runtime = _runtime_wrapper(mock_native)
    mock_deregister = AsyncMock(side_effect=RuntimeError("collector unavailable"))
    mock_close = AsyncMock()
    monkeypatch.setattr(runtime, "_deregister_requests", mock_deregister)
    monkeypatch.setattr(runtime, "_close_streaming_resources", mock_close)

    with pytest.raises(FabricRuntimeError, match="native stop failed") as caught:
        await runtime.stop()

    assert caught.value.__notes__ == ["runtime cleanup failed: collector unavailable"]
    mock_deregister.assert_awaited_once()
    mock_close.assert_awaited_once()


async def test_deregister_requests_attempts_all_registered_requests(
    mock_native: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    runtime = _runtime_wrapper(mock_native)
    runtime._registered_requests = {"request-1", "request-2", "request-3"}
    first_error = RuntimeError("first collector failure")
    third_error = RuntimeError("third collector failure")
    mock_deregister = AsyncMock(side_effect=[first_error, None, third_error])
    monkeypatch.setattr(runtime, "_deregister_request", mock_deregister)

    with pytest.raises(ExceptionGroup) as caught:
        await runtime._deregister_requests()

    assert mock_deregister.await_count == 3
    assert {call.args[0] for call in mock_deregister.await_args_list} == {
        "request-1",
        "request-2",
        "request-3",
    }
    assert caught.value.exceptions == (first_error, third_error)


async def test_cancelled_registration_is_deregistered_during_shutdown(
    mock_native: MagicMock,
):
    registration_committed = asyncio.Event()
    wait_for_response = asyncio.Event()
    collector_registrations: set[str] = set()

    async def register(request_id: str) -> None:
        collector_registrations.add(request_id)
        registration_committed.set()
        await wait_for_response.wait()

    async def deregister(request_id: str, *, remove_queue: bool) -> None:
        assert remove_queue is True
        collector_registrations.discard(request_id)

    mock_collector = MagicMock()
    mock_collector.register = AsyncMock(side_effect=register)
    mock_collector.deregister = AsyncMock(side_effect=deregister)
    mock_collector.aclose = AsyncMock()
    runtime = _runtime_wrapper(mock_native)
    runtime._collector_client = mock_collector

    runtime._reserve_request_registration("request-1")
    registration = asyncio.create_task(runtime._register_request("request-1"))
    await registration_committed.wait()
    registration.cancel()
    with pytest.raises(asyncio.CancelledError):
        await registration

    assert runtime._registered_requests == {"request-1"}
    assert collector_registrations == {"request-1"}

    await runtime.stop()

    assert runtime._registered_requests == set()
    assert collector_registrations == set()
    mock_collector.deregister.assert_awaited_once_with(
        "request-1",
        remove_queue=True,
    )


async def test_cancelled_invocation_waits_for_registration_before_cleanup(
    mock_native: MagicMock,
):
    registration_started = asyncio.Event()
    finish_registration = asyncio.Event()
    events: list[str] = []

    async def register(request_id: str) -> None:
        events.append(f"register-start:{request_id}")
        registration_started.set()
        await finish_registration.wait()
        events.append(f"register-commit:{request_id}")

    async def deregister(request_id: str, *, remove_queue: bool) -> None:
        assert remove_queue is True
        events.append(f"deregister:{request_id}")

    mock_collector = MagicMock()
    mock_collector.register = AsyncMock(side_effect=register)
    mock_collector.deregister = AsyncMock(side_effect=deregister)
    runtime = _runtime_wrapper(mock_native)
    runtime._collector_client = mock_collector
    invocation = asyncio.create_task(
        runtime._invoke_registered_payload(
            {"input": "hello", "request_id": "request-1"},
            None,
            capture_records=False,
        )
    )
    await registration_started.wait()

    invocation.cancel()
    await asyncio.sleep(0)
    invocation.cancel()
    await asyncio.sleep(0)

    assert not invocation.done()
    mock_collector.deregister.assert_not_awaited()

    finish_registration.set()
    with pytest.raises(asyncio.CancelledError):
        await invocation

    assert events == [
        "register-start:request-1",
        "register-commit:request-1",
        "deregister:request-1",
    ]
    assert runtime._registered_requests == set()
    mock_native.invoke_runtime.assert_not_called()


async def test_failed_stream_cleanup_retires_phase_and_preserves_obligation():
    plan = _plan()
    plan["config"]["harness"]["adapter_id"] = "nvidia.fabric.pi"
    plan["adapter_descriptor"]["descriptor"].update(
        {
            "adapter_id": "nvidia.fabric.pi",
            "harness": "pi",
            "adapter_kind": "typescript",
        }
    )
    mock_collector = MagicMock()
    mock_collector.deregister = AsyncMock()
    runtime = Runtime(
        client=MagicMock(),
        plan=plan,
        runtime=_runtime(),
        collector_client=mock_collector,
    )
    runtime._reserve_request_registration("request-1")
    registration_token = runtime._registration_tokens["request-1"]

    await runtime._finish_registered_request(
        "request-1",
        remove_queue=True,
        pi_boundary="preserve",
        stream_phase="finalizer",
    )

    mock_collector.deregister.side_effect = RuntimeError("collector unavailable")

    with pytest.raises(RuntimeError, match="collector unavailable") as caught:
        await runtime._finish_registered_request(
            "request-1",
            remove_queue=False,
            pi_boundary="wait",
            stream_phase="outcome",
        )

    assert mock_collector.deregister.await_count == 3
    assert any(
        "compensating deregistration failed" in note for note in caught.value.__notes__
    )
    assert runtime._registered_requests == {"request-1"}
    assert runtime._registration_tokens == {"request-1": registration_token}
    assert runtime._stream_outcomes_finished == set()
    assert runtime._stream_finalizers_finished == set()
    assert runtime._stream_cleanup_failed == {"request-1"}

    mock_collector.deregister.side_effect = None
    await runtime._deregister_requests()

    assert mock_collector.deregister.await_count == 4
    assert mock_collector.deregister.await_args_list[-1].kwargs == {
        "remove_queue": True,
        "pi_boundary": "release",
        "registration_token": registration_token,
    }
    assert runtime._registered_requests == set()
    assert runtime._registration_tokens == {}
    assert runtime._stream_cleanup_failed == set()


async def test_cancelled_compensating_cleanup_finishes_before_reraising():
    plan = _plan()
    plan["config"]["harness"]["adapter_id"] = "nvidia.fabric.pi"
    plan["adapter_descriptor"]["descriptor"].update(
        {
            "adapter_id": "nvidia.fabric.pi",
            "harness": "pi",
            "adapter_kind": "typescript",
        }
    )
    compensation_started = asyncio.Event()
    finish_compensation = asyncio.Event()
    deregistration_count = 0

    async def deregister(
        request_id: str,
        *,
        remove_queue: bool,
        pi_boundary: str,
        registration_token: str,
    ) -> None:
        nonlocal deregistration_count
        assert request_id == "request-1"
        assert registration_token
        deregistration_count += 1
        if deregistration_count == 1:
            assert remove_queue is True
            assert pi_boundary == "preserve"
            return
        if deregistration_count == 2:
            assert remove_queue is False
            assert pi_boundary == "wait"
            raise RuntimeError("outcome cleanup failed")
        assert deregistration_count == 3
        assert remove_queue is True
        assert pi_boundary == "quarantine"
        compensation_started.set()
        await finish_compensation.wait()

    mock_collector = MagicMock()
    mock_collector.deregister = AsyncMock(side_effect=deregister)
    runtime = Runtime(
        client=MagicMock(),
        plan=plan,
        runtime=_runtime(),
        collector_client=mock_collector,
    )
    runtime._reserve_request_registration("request-1")
    await runtime._finish_registered_request(
        "request-1",
        remove_queue=True,
        pi_boundary="preserve",
        stream_phase="finalizer",
    )

    cleanup = asyncio.create_task(
        runtime._finish_registered_request(
            "request-1",
            remove_queue=False,
            pi_boundary="wait",
            stream_phase="outcome",
        )
    )
    await compensation_started.wait()
    cleanup.cancel()
    await asyncio.sleep(0)
    assert not cleanup.done()

    finish_compensation.set()
    with pytest.raises(asyncio.CancelledError) as caught:
        await cleanup

    assert any("outcome cleanup failed" in note for note in caught.value.__notes__)
    assert runtime._registered_requests == set()
    assert runtime._registration_tokens == {}
    assert runtime._stream_cleanup_failed == set()


async def test_cancelled_outcome_cleanup_finishes_before_reraising(
    mock_native: MagicMock,
):
    deregistration_started = asyncio.Event()
    finish_deregistration = asyncio.Event()

    async def deregister(request_id: str, *, remove_queue: bool) -> None:
        assert request_id == "request-1"
        assert remove_queue is False
        deregistration_started.set()
        await finish_deregistration.wait()

    mock_collector = MagicMock()
    mock_collector.deregister = AsyncMock(side_effect=deregister)
    runtime = _runtime_wrapper(mock_native)
    runtime._collector_client = mock_collector
    runtime._registered_requests.add("request-1")
    cleanup = asyncio.create_task(
        runtime._finish_registered_request(
            "request-1",
            remove_queue=False,
            pi_boundary=None,
            stream_phase="outcome",
        )
    )
    await deregistration_started.wait()

    cleanup.cancel()
    await asyncio.sleep(0)
    cleanup.cancel()
    await asyncio.sleep(0)

    assert not cleanup.done()
    finish_deregistration.set()
    with pytest.raises(asyncio.CancelledError):
        await cleanup

    assert runtime._registered_requests == {"request-1"}
    assert runtime._stream_outcomes_finished == {"request-1"}
    assert runtime._stream_finalizers_finished == set()

    mock_collector.deregister.side_effect = None
    await runtime._finish_registered_request(
        "request-1",
        remove_queue=True,
        pi_boundary="preserve",
        stream_phase="finalizer",
    )
    assert runtime._registered_requests == set()


async def test_failed_registration_remains_tracked_until_cleanup_succeeds(
    mock_native: MagicMock,
):
    registration_error = FabricRuntimeError("collector response lost")
    mock_collector = MagicMock()
    mock_collector.register = AsyncMock(side_effect=registration_error)
    mock_collector.deregister = AsyncMock(
        side_effect=RuntimeError("collector unavailable")
    )
    runtime = _runtime_wrapper(mock_native)
    runtime._collector_client = mock_collector

    runtime._reserve_request_registration("request-1")
    with pytest.raises(FabricRuntimeError) as caught:
        await runtime._register_request("request-1")

    assert caught.value is registration_error
    assert runtime._registered_requests == {"request-1"}
    with pytest.raises(FabricStateError, match="collector cleanup is still pending"):
        await runtime._invoke_registered_payload(
            {"input": "hello", "request_id": "request-1"},
            None,
            capture_records=False,
        )
    assert mock_collector.register.await_count == 1
    mock_collector.deregister.assert_not_awaited()

    with pytest.raises(ExceptionGroup, match="deregistration failed"):
        await runtime._deregister_requests()

    assert runtime._registered_requests == {"request-1"}

    mock_collector.deregister.side_effect = None
    await runtime._deregister_requests()

    assert runtime._registered_requests == set()


def test_stream_rejects_request_id_with_pending_collector_cleanup(
    mock_native: MagicMock,
):
    mock_collector = MagicMock()
    mock_collector.deregister = AsyncMock()
    runtime = _runtime_wrapper(mock_native)
    runtime._collector_client = mock_collector
    runtime._registered_requests.add("request-1")

    with pytest.raises(FabricStateError, match="collector cleanup is still pending"):
        runtime.invoke_stream(request=RunRequest(input="hello", request_id="request-1"))

    mock_collector.register.assert_not_called()
    mock_collector.deregister.assert_not_called()
    assert runtime._registered_requests == {"request-1"}


@pytest.mark.parametrize(
    ("error_code", "metadata", "expected"),
    [
        ("pi_aborted", {"adapter": {"pi_turn_started": False}}, False),
        ("pi_aborted", {"adapter": {"pi_turn_started": True}}, True),
        ("pi_extension_shutdown", {"adapter": {"pi_turn_started": False}}, False),
        ("pi_extension_shutdown", {"adapter": {"pi_turn_started": True}}, True),
        ("pi_extension_shutdown", {}, None),
        (
            "pi_extension_shutdown",
            {"adapter": {"pi_turn_started": "false"}},
            None,
        ),
    ],
)
def test_pi_boundary_uses_explicit_turn_start_signal(
    mock_native: MagicMock,
    error_code: str,
    metadata: dict[str, Any],
    expected: bool | None,
):
    plan = _plan()
    plan["config"]["harness"]["adapter_id"] = "nvidia.fabric.pi"
    plan["adapter_descriptor"]["descriptor"].update(
        {
            "adapter_id": "nvidia.fabric.pi",
            "harness": "pi",
            "adapter_kind": "typescript",
        }
    )
    runtime = Runtime(
        client=MagicMock(),
        plan=plan,
        runtime=_runtime(),
        collector_client=MagicMock(),
    )
    result = json.loads(
        mock_native.invoke_runtime.side_effect(
            "",
            json.dumps(_runtime()),
            json.dumps({"input": "hello", "request_id": "request-1"}),
        )
    )
    result["metadata"] = metadata
    result.update(
        {
            "status": "cancelled",
            "output": None,
            "error": {
                "code": error_code,
                "message": "Pi invocation was cancelled",
                "retryable": False,
            },
        }
    )

    assert runtime._pi_result_started_turn(RunResult.from_mapping(result)) is expected


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"adapter": {"pi_turn_count": 3}}, 3),
        ({"adapter": {"pi_turn_count": 0}}, 0),
        ({"adapter": {"pi_turn_count": -1}}, None),
        ({"adapter": {"pi_turn_count": True}}, None),
        ({"adapter": {"pi_turn_count": "3"}}, None),
        ({}, None),
    ],
)
def test_pi_boundary_validates_turn_count(
    mock_native: MagicMock,
    metadata: dict[str, Any],
    expected: int | None,
):
    plan = _plan()
    plan["config"]["harness"]["adapter_id"] = "nvidia.fabric.pi"
    plan["adapter_descriptor"]["descriptor"].update(
        {
            "adapter_id": "nvidia.fabric.pi",
            "harness": "pi",
            "adapter_kind": "typescript",
        }
    )
    runtime = Runtime(
        client=MagicMock(),
        plan=plan,
        runtime=_runtime(),
        collector_client=MagicMock(),
    )
    result = json.loads(
        mock_native.invoke_runtime.side_effect(
            "",
            json.dumps(_runtime()),
            json.dumps({"input": "hello", "request_id": "request-1"}),
        )
    )
    result["metadata"] = metadata

    assert runtime._pi_result_turn_count(RunResult.from_mapping(result)) == expected


async def test_runtime_preserves_non_mapping_message_values(mock_native: MagicMock):
    result = json.loads(
        mock_native.invoke_runtime.side_effect(
            "",
            json.dumps(_runtime()),
            json.dumps({"input": "hello", "request_id": "request-1"}),
        )
    )
    result["output"]["messages"] = ["notice", {"role": "assistant", "content": "ok"}, 1]
    mock_native.invoke_runtime.side_effect = None
    mock_native.invoke_runtime.return_value = json.dumps(result)
    runtime = _runtime_wrapper(mock_native)

    await runtime.invoke(input="hello")

    assert runtime.messages == ["notice", {"role": "assistant", "content": "ok"}, 1]


async def test_runtime_recursively_merges_overrides(mock_native: MagicMock):
    runtime = _runtime_wrapper(
        mock_native,
        overrides={"limits": {"turns": 2, "tokens": 10}, "phase": "runtime"},
    )

    await runtime.invoke(
        request=RunRequest(
            input="hello",
            overrides={"limits": {"tokens": 20}, "mode": None},
        ),
    )

    assert mock_native.requests[0]["overrides"] == {
        "limits": {"turns": 2, "tokens": 20},
        "phase": "runtime",
        "mode": None,
    }


async def test_stop_is_idempotent_and_blocks_future_invokes(mock_native: MagicMock):
    runtime = _runtime_wrapper(mock_native)

    await runtime.stop()
    await runtime.stop()

    assert runtime.status is RuntimeStatus.STOPPED
    assert mock_native.stop_runtime.call_count == 1
    with pytest.raises(FabricStateError, match="stopped"):
        await runtime.invoke(input="hello")


async def test_stop_closes_runtime_owned_collector(mock_native: MagicMock):
    mock_collector = MagicMock(spec=AsyncExitStack)
    client = Fabric()
    client._native_module = lambda: mock_native  # type: ignore[method-assign]
    runtime = Runtime(
        client=client,
        plan=_plan(),
        runtime=_runtime(),
        collector=mock_collector,
    )

    await runtime.stop()

    mock_collector.aclose.assert_awaited_once()


async def test_stop_interrupts_in_flight_turn(
    mock_native: MagicMock,
):
    started = threading.Event()
    release = threading.Event()
    invoke = mock_native.invoke_runtime.side_effect

    def blocking_invoke(*args: Any) -> str:
        started.set()
        assert release.wait(timeout=5)
        return invoke(*args)

    mock_native.invoke_runtime.side_effect = blocking_invoke
    runtime = _runtime_wrapper(mock_native)
    turn = asyncio.create_task(runtime.invoke(input="hello"))
    assert await _wait_for(started)

    stop_result = mock_native.stop_runtime.return_value

    def interrupt(*args):
        release.set()
        return stop_result

    mock_native.stop_runtime.side_effect = interrupt
    await asyncio.wait_for(runtime.stop(), 2)
    await turn
    assert runtime.status is RuntimeStatus.STOPPED


async def test_concurrent_invokes_are_rejected(
    mock_native: MagicMock,
):
    started = threading.Event()
    release = threading.Event()
    invoke = mock_native.invoke_runtime.side_effect

    def blocking_invoke(*args: Any) -> str:
        started.set()
        assert release.wait(timeout=5)
        return invoke(*args)

    mock_native.invoke_runtime.side_effect = blocking_invoke
    runtime = _runtime_wrapper(mock_native)
    first = asyncio.create_task(runtime.invoke(input="one"))
    assert await _wait_for(started)

    with pytest.raises(FabricStateError, match="already running"):
        await runtime.invoke(input="two")

    release.set()
    await first


async def test_independent_runtimes_can_invoke_concurrently(
    mock_native: MagicMock,
):
    both_started = threading.Event()
    release = threading.Event()
    invoke = mock_native.invoke_runtime.side_effect
    lock = threading.Lock()
    started = 0

    def blocking_invoke(*args: Any) -> str:
        nonlocal started
        with lock:
            started += 1
            if started == 2:
                both_started.set()
        assert release.wait(timeout=5)
        return invoke(*args)

    mock_native.invoke_runtime.side_effect = blocking_invoke
    first_runtime = _runtime_wrapper(mock_native)
    second_runtime = _runtime_wrapper(mock_native, runtime_id="runtime-2")

    first = asyncio.create_task(first_runtime.invoke(input="one"))
    second = asyncio.create_task(second_runtime.invoke(input="two"))
    assert await _wait_for(both_started)

    assert not first.done()
    assert not second.done()
    release.set()
    first_result, second_result = await asyncio.gather(first, second)
    assert {first_result.runtime_id, second_result.runtime_id} == {
        "runtime-1",
        "runtime-2",
    }


async def test_blocking_native_calls_run_off_the_event_loop():
    event_loop_thread = threading.get_ident()

    worker_thread = await runtime_mod._call_blocking(threading.get_ident)

    assert worker_thread != event_loop_thread


async def test_cancelling_invoke_waits_for_native_work_and_stops_runtime(
    mock_native: MagicMock,
):
    started = threading.Event()
    release = threading.Event()
    invoke = mock_native.invoke_runtime.side_effect

    def blocking_invoke(*args: Any) -> str:
        started.set()
        assert release.wait(timeout=5)
        return invoke(*args)

    mock_native.invoke_runtime.side_effect = blocking_invoke
    runtime = _runtime_wrapper(mock_native)
    turn = asyncio.create_task(runtime.invoke(input="hello"))
    assert await _wait_for(started)

    turn.cancel()
    await asyncio.sleep(0)
    assert not turn.done()
    turn.cancel()
    await asyncio.sleep(0)
    assert not turn.done()

    release.set()
    with pytest.raises(asyncio.CancelledError):
        await turn

    assert runtime.status is RuntimeStatus.STOPPED
    mock_native.stop_runtime.assert_called_once()


async def test_cancelling_start_stops_the_completed_native_runtime(
    native_client: Fabric,
    mock_native: MagicMock,
):
    started = threading.Event()
    release = threading.Event()

    def blocking_start(*args: Any) -> str:
        started.set()
        assert release.wait(timeout=5)
        return json.dumps(_runtime())

    mock_native.start_runtime.side_effect = blocking_start
    start = asyncio.create_task(native_client.start_runtime(_config()))
    assert await _wait_for(started)

    start.cancel()
    await asyncio.sleep(0)
    assert not start.done()

    release.set()
    with pytest.raises(asyncio.CancelledError):
        await start

    mock_native.stop_runtime.assert_called_once()


async def test_cancelling_one_shot_run_waits_for_stop(
    native_client: Fabric,
    mock_native: MagicMock,
):
    started = threading.Event()
    release = threading.Event()
    invoke = mock_native.invoke_runtime.side_effect

    def blocking_invoke(*args: Any) -> str:
        started.set()
        assert release.wait(timeout=5)
        return invoke(*args)

    mock_native.invoke_runtime.side_effect = blocking_invoke
    run = asyncio.create_task(native_client.run(_config(), input="hello"))
    assert await _wait_for(started)

    run.cancel()
    await asyncio.sleep(0)
    assert not run.done()

    release.set()
    with pytest.raises(asyncio.CancelledError):
        await run

    mock_native.stop_runtime.assert_called_once()


async def test_run_stops_runtime_after_success_and_failure(
    native_client: Fabric,
    mock_native: MagicMock,
):
    result = await native_client.run(_config(), input="hello")
    assert result.status == "succeeded"
    assert mock_native.stop_runtime.call_count == 1

    mock_native.invoke_runtime.side_effect = RuntimeError("invoke failed")
    with pytest.raises(FabricRuntimeError, match="invoke failed"):
        await native_client.run(_config(), input="hello")
    assert mock_native.stop_runtime.call_count == 2


async def test_async_lifecycle_methods_resolve_plans(
    native_client: Fabric,
    monkeypatch: pytest.MonkeyPatch,
):
    planning_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    original_plan = native_client.plan

    def record_plan(*args: Any, **kwargs: Any):
        planning_calls.append((args, kwargs))
        return original_plan(*args, **kwargs)

    monkeypatch.setattr(native_client, "plan", record_plan)

    await native_client.run(_config(), input="hello")
    runtime = await native_client.start_runtime(_config())
    await runtime.stop()

    assert len(planning_calls) == 2


@pytest.mark.parametrize(
    ("stop_error", "expected_message"),
    [
        (RuntimeError("stop failed"), "stop failed"),
        (RuntimeError(), "runtime shutdown failed"),
    ],
)
async def test_run_surfaces_cleanup_failure_after_success(
    native_client: Fabric,
    mock_native: MagicMock,
    stop_error: RuntimeError,
    expected_message: str,
):
    mock_native.stop_runtime.side_effect = stop_error

    result = await native_client.run(_config(), input="hello")

    assert result.status == "failed"
    assert result.output["messages"][-1]["content"] == "reply-1"
    assert result.error is not None
    assert result.error.stage == "stop"
    assert result.error.code == "runtime_stop_failed"
    assert result.error.message == expected_message
    assert mock_native.stop_runtime.call_count == 1


async def test_context_manager_stops_runtime(mock_native: MagicMock):
    runtime = _runtime_wrapper(mock_native)

    async with runtime:
        await runtime.invoke(input="hello")

    assert runtime.status is RuntimeStatus.STOPPED


async def test_native_unavailable_uses_typed_error(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(client_mod, "_native", None)

    with pytest.raises(FabricNativeUnavailableError, match="native extension"):
        Fabric().plan(_config())


async def test_native_deadline_details_survive_sdk_and_cleanup(
    native_client, mock_native
):
    native_error = TimeoutError("host invocation exceeded 300 seconds")
    native_error.details = {
        "owner": "fabric_runtime",
        "timeout_seconds": 300,
        "cause_code": "host_timeout",
    }
    mock_native.invoke_runtime.side_effect = native_error
    with pytest.raises(FabricRuntimeError) as caught:
        await native_client.run(_config(), input="test")
    for name, value in native_error.details.items():
        assert caught.value.details[name] == value
    assert caught.value.details["runtime_evidence"]["runtime_id"] == "runtime-1"
    assert caught.value.details["runtime_evidence"]["cleanup"] == "completed"
    assert caught.value.__cause__ is native_error
    mock_native.stop_runtime.assert_called_once()


@pytest.mark.parametrize("state", [RuntimeStatus.ACTIVE, RuntimeStatus.FAILED])
async def test_runtime_status_reads_owned_state_without_native_work(
    native_client, mock_native, state
):
    runtime = await native_client.start_runtime(_config())
    runtime._status = state
    before = list(mock_native.mock_calls)
    report = await native_client.runtime_status(
        runtime_id=runtime.runtime_id, agent_name="demo"
    )
    assert report.runtime_id == runtime.runtime_id
    assert report.agent_name == "demo"
    assert report.status == state
    assert report.handle.runtime_id == runtime.runtime_id
    assert report.server_state is None
    assert mock_native.mock_calls == before
    with pytest.raises(AttributeError):
        report.status = "stopped"


async def test_runtime_status_does_not_disclose_environment_secrets(
    native_client, mock_native, tmp_path
):
    handle = _runtime()
    handle["environment"].update(
        {
            "env": {"API_KEY": "TEST_ONLY_ENV_SECRET"},
            "connection": {"token": "TEST_ONLY_CONNECTION_SECRET"},
            "metadata": {"token": "TEST_ONLY_METADATA_SECRET"},
        }
    )
    workspace = str(tmp_path / "workspace")
    artifacts = str(tmp_path / "artifacts")
    handle["environment"]["workspace"] = workspace
    handle["environment"]["artifacts"] = artifacts
    handle["service_id"] = "service-1"
    handle["unknown_token"] = "TEST_ONLY_EXTENSION_SECRET"
    mock_native.start_runtime.return_value = json.dumps(handle)
    runtime = await native_client.start_runtime(_config())
    report = await native_client.runtime_status(
        runtime_id=runtime.runtime_id, agent_name="demo"
    )
    serialized = report.to_mapping()
    assert "TEST_ONLY_" not in json.dumps(serialized)
    assert serialized["handle"]["runtime_binding"] == handle["runtime_binding"]
    assert serialized["handle"]["environment"]["environment_id"] == "environment-1"
    assert serialized["handle"]["service_id"] == "service-1"
    assert serialized["handle"]["environment"]["workspace"] == workspace
    assert serialized["handle"]["environment"]["artifacts"] == artifacts
    assert runtime.handle.environment["env"]["API_KEY"] == "TEST_ONLY_ENV_SECRET"


async def test_runtime_status_is_scoped_to_sdk_owner_agent_and_environment(
    native_client, mock_native
):
    from nemo_fabric import EnvironmentHandle

    runtime = await native_client.start_runtime(_config())
    environment = EnvironmentHandle.from_mapping(runtime.handle.environment)
    report = await native_client.runtime_status(
        runtime_id=runtime.runtime_id, agent_name="demo", environment=environment
    )
    assert report.status == "active"
    for fabric, runtime_id, agent_name, selected_environment in (
        (Fabric(), runtime.runtime_id, "demo", None),
        (native_client, "missing", "demo", None),
        (native_client, runtime.runtime_id, "other", None),
        (
            native_client,
            runtime.runtime_id,
            "demo",
            EnvironmentHandle.from_mapping(
                {**environment.to_mapping(), "environment_id": "different"}
            ),
        ),
    ):
        with pytest.raises(FabricStateError) as caught:
            await fabric.runtime_status(
                runtime_id=runtime_id,
                agent_name=agent_name,
                environment=selected_environment,
            )
        assert caught.value.code in {"runtime_unavailable", "wrong_agent"}
    await runtime.stop()


async def test_runtime_status_after_stop_has_no_live_handle_and_survives_drop(
    native_client, mock_native
):
    import gc
    import weakref

    runtime = await native_client.start_runtime(_config())
    runtime_id = runtime.runtime_id
    reference = weakref.ref(runtime)
    await runtime.stop()
    del runtime
    # The executor can publish a result before releasing its finished work item.
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 5
    while reference() is not None and loop.time() < deadline:
        await asyncio.sleep(0.01)
        gc.collect()
    assert reference() is None
    report = await native_client.runtime_status(
        runtime_id=runtime_id, agent_name="demo"
    )
    assert report.status == "stopped"
    assert report.handle is None


@pytest.mark.parametrize("field", ["runtime_id", "agent_name"])
@pytest.mark.parametrize("value", [None, "", " ", "\x00", 4])
async def test_runtime_status_rejects_invalid_targets_before_native_work(
    native_client, mock_native, field, value
):
    arguments = {"runtime_id": "runtime-1", "agent_name": "demo", field: value}
    before = list(mock_native.mock_calls)
    with pytest.raises(FabricConfigError):
        await native_client.runtime_status(**arguments)
    assert mock_native.mock_calls == before


async def test_runtime_status_preserves_live_runtime_after_caller_drops_reference(
    native_client,
):
    import gc
    import weakref

    runtime = await native_client.start_runtime(_config())
    runtime_id = runtime.runtime_id
    reference = weakref.ref(runtime)
    del runtime
    gc.collect()
    report = await native_client.runtime_status(
        runtime_id=runtime_id, agent_name="demo"
    )
    assert report.status == "active"
    assert reference() is not None
    await reference().stop()


async def test_runtime_status_stopped_records_are_bounded(
    native_client, mock_native, monkeypatch
):
    monkeypatch.setattr(client_mod, "_MAX_RUNTIME_RECORDS", 2)
    for index in range(3):
        mock_native.start_runtime.return_value = json.dumps(
            _runtime(f"runtime-{index}")
        )
        runtime = await native_client.start_runtime(_config())
        await runtime.stop()
    with pytest.raises(FabricStateError, match="unavailable"):
        await native_client.runtime_status(runtime_id="runtime-0", agent_name="demo")
    for runtime_id in ("runtime-1", "runtime-2"):
        report = await native_client.runtime_status(
            runtime_id=runtime_id, agent_name="demo"
        )
        assert report.status == "stopped"
        assert report.handle is None


@pytest.mark.parametrize("state", ["active", "failed"])
async def test_runtime_limit_preserves_owners_and_rejects_before_native_work(
    native_client, mock_native, monkeypatch, state
):
    monkeypatch.setattr(client_mod, "_MAX_RUNTIME_RECORDS", 2)
    runtimes = []
    for index in range(2):
        mock_native.start_runtime.return_value = json.dumps(
            _runtime(f"runtime-{index}")
        )
        runtime = await native_client.start_runtime(_config())
        runtimes.append(runtime)
        if state == "failed":
            mock_native.stop_runtime.side_effect = RuntimeError("TEST_ONLY_PRIVATE")
            with pytest.raises(FabricRuntimeError):
                await runtime.stop()
    before = list(mock_native.mock_calls)
    with pytest.raises(FabricStateError) as caught:
        await native_client.start_runtime(_config())
    assert caught.value.code == "runtime_limit_reached"
    assert caught.value.stage == "start"
    assert mock_native.mock_calls == before
    assert "TEST_ONLY_PRIVATE" not in str(caught.value)
    mock_native.stop_runtime.side_effect = None
    for runtime in runtimes:
        report = await native_client.runtime_status(
            runtime_id=runtime.runtime_id, agent_name="demo"
        )
        assert report.status == state
        await runtime.stop()


async def test_runtime_limit_evicts_stopped_records_before_active_and_failed_owners(
    native_client, mock_native, monkeypatch
):
    monkeypatch.setattr(client_mod, "_MAX_RUNTIME_RECORDS", 3)
    stopped = await native_client.start_runtime(_config())
    await stopped.stop()
    mock_native.start_runtime.return_value = json.dumps(_runtime("failed"))
    failed = await native_client.start_runtime(_config())
    mock_native.stop_runtime.side_effect = RuntimeError("stop failed")
    with pytest.raises(FabricRuntimeError):
        await failed.stop()
    mock_native.stop_runtime.side_effect = None
    mock_native.start_runtime.return_value = json.dumps(_runtime("active"))
    active = await native_client.start_runtime(_config())
    mock_native.start_runtime.return_value = json.dumps(_runtime("new"))
    new = await native_client.start_runtime(_config())
    with pytest.raises(FabricStateError) as caught:
        await native_client.runtime_status(
            runtime_id=stopped.runtime_id, agent_name="demo"
        )
    assert caught.value.code == "runtime_unavailable"
    for runtime, status in [(failed, "failed"), (active, "active"), (new, "active")]:
        report = await native_client.runtime_status(
            runtime_id=runtime.runtime_id, agent_name="demo"
        )
        assert report.status == status
        await runtime.stop()


@pytest.mark.parametrize("failure", ["validation", "planning", "start"])
async def test_failed_start_releases_runtime_capacity(
    native_client, mock_native, monkeypatch, failure
):
    monkeypatch.setattr(client_mod, "_MAX_RUNTIME_RECORDS", 1)
    plan = mock_native.plan_config.side_effect
    if failure == "planning":
        mock_native.plan_config.side_effect = RuntimeError("planning failed")
    if failure == "start":
        mock_native.start_runtime.side_effect = RuntimeError("start failed")
    with pytest.raises(FabricError):
        await native_client.start_runtime(
            _config(), launch_collector=True if failure == "validation" else None
        )
    mock_native.plan_config.side_effect = plan
    mock_native.start_runtime.side_effect = None
    runtime = await native_client.start_runtime(_config())
    await runtime.stop()


async def test_pending_start_uses_capacity_and_cancellation_releases_the_reservation(
    native_client, mock_native, monkeypatch
):
    monkeypatch.setattr(client_mod, "_MAX_RUNTIME_RECORDS", 1)
    entered, release = threading.Event(), threading.Event()
    plan = mock_native.plan_config.side_effect

    def delayed_plan(*arguments):
        entered.set()
        assert release.wait(3)
        return plan(*arguments)

    mock_native.plan_config.side_effect = delayed_plan
    pending = asyncio.create_task(native_client.start_runtime(_config()))
    try:
        assert await _wait_for(entered)
        with pytest.raises(FabricStateError) as caught:
            await native_client.start_runtime(_config())
        assert caught.value.code == "runtime_limit_reached"
        mock_native.start_runtime.assert_not_called()
        pending.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
    finally:
        release.set()
        await asyncio.gather(pending, return_exceptions=True)
    mock_native.plan_config.side_effect = plan
    runtime = await native_client.start_runtime(_config())
    await runtime.stop()


async def test_runtime_capacity_is_scoped_to_each_client(native_client, monkeypatch):
    monkeypatch.setattr(client_mod, "_MAX_RUNTIME_RECORDS", 1)
    first = await native_client.start_runtime(_config())
    second = await Fabric().start_runtime(_config())
    await first.stop()
    await second.stop()


@pytest.mark.parametrize("state", ["active", "failed", "stopped"])
@pytest.mark.parametrize(
    "server_state", [None, "running", "stopping", "stopped", "unknown"]
)
async def test_runtime_status_output_matches_the_published_schema(
    native_client, mock_native, runtime_status_validator, state, server_state
):
    runtime = await native_client.start_runtime(_config())
    if state == "failed":
        mock_native.stop_runtime.side_effect = RuntimeError("stop failed")
        with pytest.raises(FabricRuntimeError):
            await runtime.stop()
        mock_native.stop_runtime.side_effect = None
    if state == "stopped":
        await runtime.stop()
    report = (
        await native_client.runtime_status(
            runtime_id=runtime.runtime_id, agent_name="demo"
        )
    ).to_mapping()
    report["server_state"] = server_state
    runtime_status_validator.validate(report)
    await runtime.stop()


@pytest.mark.parametrize(
    "field", ["runtime_id", "agent_name", "status", "handle", "server_state"]
)
async def test_runtime_status_schema_requires_every_field(
    native_client, runtime_status_validator, field
):
    runtime = await native_client.start_runtime(_config())
    report = (
        await native_client.runtime_status(
            runtime_id=runtime.runtime_id, agent_name="demo"
        )
    ).to_mapping()
    del report[field]
    assert not runtime_status_validator.is_valid(report)
    await runtime.stop()


@pytest.mark.parametrize(
    "mutation",
    [
        "null_handle",
        "stopped_handle",
        "invalid_status",
        "invalid_server_state",
        "extra_field",
        "extra_handle_field",
        "env",
        "connection",
        "metadata",
    ],
)
async def test_runtime_status_schema_rejects_invalid_shapes_and_private_environment_fields(
    native_client, runtime_status_validator, mutation
):
    runtime = await native_client.start_runtime(_config())
    report = (
        await native_client.runtime_status(
            runtime_id=runtime.runtime_id, agent_name="demo"
        )
    ).to_mapping()
    if mutation == "null_handle":
        report["handle"] = None
    elif mutation == "stopped_handle":
        report["status"] = "stopped"
    elif mutation == "invalid_status":
        report["status"] = "running"
    elif mutation == "invalid_server_state":
        report["server_state"] = "responding"
    elif mutation == "extra_field":
        report["private"] = "TEST_ONLY_PRIVATE"
    elif mutation == "extra_handle_field":
        report["handle"]["private"] = "TEST_ONLY_PRIVATE"
    else:
        report["handle"]["environment"][mutation] = {"private": "TEST_ONLY_PRIVATE"}
    assert not runtime_status_validator.is_valid(report)
    await runtime.stop()


async def test_runtime_status_stopping_one_runtime_preserves_another(
    native_client, mock_native
):
    original = await native_client.start_runtime(_config())
    mock_native.start_runtime.return_value = json.dumps(_runtime("runtime-2"))
    replacement = await native_client.start_runtime(_config())
    await original.stop()
    report = await native_client.runtime_status(
        runtime_id=replacement.runtime_id, agent_name="demo"
    )
    assert report.status == "active"
    await replacement.stop()


async def test_runtime_status_after_failed_stop_preserves_failure_without_retry(
    native_client, mock_native
):
    runtime = await native_client.start_runtime(_config())
    mock_native.stop_runtime.side_effect = RuntimeError("TEST_ONLY_PRIVATE")
    with pytest.raises(FabricRuntimeError):
        await runtime.stop()
    before = list(mock_native.mock_calls)
    report = await native_client.runtime_status(
        runtime_id=runtime.runtime_id, agent_name="demo"
    )
    assert report.status == "failed"
    assert report.handle.runtime_id == runtime.runtime_id
    assert mock_native.mock_calls == before
    assert "TEST_ONLY_PRIVATE" not in json.dumps(report.to_mapping())
    mock_native.stop_runtime.side_effect = None
    await runtime.stop()


async def test_runtime_status_cancelled_invocation_releases_live_index(
    native_client, mock_native
):
    import gc
    import weakref

    entered, release = threading.Event(), threading.Event()
    invoke = mock_native.invoke_runtime.side_effect

    def wait_then_invoke(*arguments):
        entered.set()
        assert release.wait(3)
        return invoke(*arguments)

    mock_native.invoke_runtime.side_effect = wait_then_invoke
    runtime = await native_client.start_runtime(_config())
    reference = weakref.ref(runtime)
    task = asyncio.create_task(runtime.invoke(input="work"))
    assert await _wait_for(entered)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert runtime.status == "stopped"
    report = await native_client.runtime_status(
        runtime_id=runtime.runtime_id, agent_name="demo"
    )
    assert report.status == "stopped"
    assert report.handle is None
    assert runtime.runtime_id not in native_client._runtimes
    del task
    del runtime
    # Executor threads can briefly retain completed work after waking the loop.
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 2
    while reference() is not None and loop.time() < deadline:
        gc.collect()
        await asyncio.sleep(0.01)
    assert reference() is None


async def test_runtime_status_duplicate_start_preserves_the_original_owner(
    native_client, mock_native
):
    original = await native_client.start_runtime(_config())
    duplicate = {**_runtime(), "runtime_binding": "replacement-binding"}
    mock_native.start_runtime.return_value = json.dumps(duplicate)
    with pytest.raises(FabricStateError) as caught:
        await native_client.start_runtime(_config())
    assert caught.value.code == "runtime_id_conflict"
    mock_native.stop_runtime.assert_not_called()
    original._status = RuntimeStatus.FAILED
    report = await native_client.runtime_status(
        runtime_id=original.runtime_id, agent_name="demo"
    )
    assert report.status == "failed"
    assert report.handle.runtime_binding == original.handle.runtime_binding
    await original.stop()
    report = await native_client.runtime_status(
        runtime_id=original.runtime_id, agent_name="demo"
    )
    assert report.status == "stopped"
    assert report.handle is None


async def test_runtime_status_server_collision_preserves_original_state(
    native_client, mock_native, tmp_path
):
    from nemo_fabric.runtime_server.state import RuntimeServer

    host = RuntimeServer(directory=tmp_path, fabric=native_client)
    request = {
        "interface_version": 2,
        "operation": "start",
        "agent": "demo",
        "config": _config().to_mapping(),
    }
    first = await host.handle(request)
    assert first["status"] == "succeeded", first
    original = host.runtimes["runtime-1"].runtime
    mock_native.start_runtime.return_value = json.dumps(
        {**_runtime(), "runtime_binding": "replacement-binding"}
    )
    duplicate = await host.handle(request)
    assert duplicate["error"]["code"] == "runtime_id_conflict"
    original._status = RuntimeStatus.FAILED
    selected = {
        "interface_version": 2,
        "operation": "status",
        "agent": "demo",
        "runtime_id": "runtime-1",
    }
    failed = await host.handle(selected)
    assert failed["result"]["status"] == "failed"
    assert (
        failed["result"]["handle"]["runtime_binding"]
        == first["result"]["runtime_binding"]
    )
    assert (await host.handle({**selected, "operation": "stop"}))[
        "status"
    ] == "succeeded"
    stopped = await host.handle(selected)
    assert stopped["result"]["status"] == "stopped"
    assert stopped["result"]["handle"] is None


async def test_runtime_status_duplicate_start_cannot_replace_a_stopped_record(
    native_client, mock_native
):
    runtime = await native_client.start_runtime(_config())
    await runtime.stop()
    mock_native.start_runtime.return_value = json.dumps(
        {**_runtime(), "runtime_binding": "replacement-binding"}
    )
    with pytest.raises(FabricStateError) as caught:
        await native_client.start_runtime(_config())
    assert caught.value.code == "runtime_id_conflict"
    report = await native_client.runtime_status(
        runtime_id=runtime.runtime_id, agent_name="demo"
    )
    assert report.status == "stopped"
    assert report.handle is None
    mock_native.stop_runtime.assert_called_once()


@pytest.mark.parametrize("access", ["attribute", "mapping"])
async def test_runtime_status_handle_mutation_cannot_change_shared_report(
    native_client, access
):
    runtime = await native_client.start_runtime(_config())
    report = await native_client.runtime_status(
        runtime_id=runtime.runtime_id, agent_name="demo"
    )
    original = report.to_mapping()
    snapshot = report.handle if access == "attribute" else report["handle"]
    snapshot.runtime_id = "other-runtime"
    snapshot.environment = {"env": {"API_KEY": "TEST_ONLY_MUTATION_SECRET"}}
    assert report.handle.runtime_id == runtime.runtime_id
    assert report["handle"].runtime_id == runtime.runtime_id
    assert report.handle.environment == original["handle"]["environment"]
    assert report.to_mapping() == original
    await runtime.stop()


async def test_stop_waits_for_invocation_not_the_callers_remaining_work(mock_native):
    entered, release = threading.Event(), threading.Event()
    later_work = asyncio.Event()
    completed = asyncio.Event()
    invoke = mock_native.invoke_runtime.side_effect
    stop_result = mock_native.stop_runtime.return_value

    def blocking(*args):
        entered.set()
        assert release.wait(5)
        return invoke(*args)

    def interrupt(*args):
        release.set()
        return stop_result

    mock_native.invoke_runtime.side_effect = blocking
    mock_native.stop_runtime.side_effect = interrupt
    runtime = _runtime_wrapper(mock_native)

    async def caller():
        await runtime.invoke(input="hello")
        completed.set()
        await later_work.wait()

    task = asyncio.create_task(caller())
    assert await _wait_for(entered)
    stopping = asyncio.create_task(runtime.stop())
    try:
        await asyncio.wait_for(completed.wait(), 2)
        await asyncio.wait_for(asyncio.shield(stopping), 0.5)
        assert not task.done()
        assert runtime.status is RuntimeStatus.STOPPED
    finally:
        release.set()
        later_work.set()
        await task
        await stopping


@pytest.mark.parametrize("entry", ["start_runtime", "run", "prepare_service"])
@pytest.mark.parametrize("cancel_start", [False, True])
async def test_failed_start_preserves_private_cleanup_runtime(
    native_client, mock_native, entry, cancel_start
):
    entered, release = threading.Event(), threading.Event()
    handle = _runtime()
    handle["environment"]["env"] = {"TEST_STARTUP_SECRET": "private-startup-value"}

    def start(*args):
        entered.set()
        assert release.wait(5)
        error = RuntimeError("cleanup unconfirmed")
        error.code = "cleanup_unconfirmed"
        error._fabric_cleanup_runtime_handle = handle
        raise error

    method = "prepare_service" if entry == "prepare_service" else "start_runtime"
    getattr(mock_native, method).side_effect = start
    task = asyncio.create_task(getattr(native_client, entry)(_config()))
    try:
        async with asyncio.timeout(2):
            while not entered.is_set():
                await asyncio.sleep(0.01)
        if cancel_start:
            task.cancel()
        release.set()
        expected = asyncio.CancelledError if cancel_start else FabricRuntimeError
        with pytest.raises(expected) as caught:
            await task
        recovery = caught.value.cleanup_runtime
        assert isinstance(recovery, Runtime)
        assert recovery.runtime_id == handle["runtime_id"]
        assert "private-startup-value" not in repr(caught.value)
        if isinstance(caught.value, FabricRuntimeError):
            assert "private-startup-value" not in json.dumps(caught.value.details)
        await recovery.stop()
        assert recovery.status is RuntimeStatus.STOPPED
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


async def test_failed_result_finalization_retains_runtime_evidence(mock_native):
    mock_native.invoke_runtime.side_effect = FabricRuntimeError(
        "synthetic invocation failure", stage="invoke", code="host_crashed"
    )
    mock_native._finish_failed_run_result.side_effect = RuntimeError(
        "synthetic storage failure"
    )
    with pytest.raises(FabricRuntimeError) as caught:
        await runtime_mod._run_native_lifecycle(
            mock_native, _plan(), {"request_id": "failed-request", "input": "synthetic"}
        )
    assert caught.value.code == "result_storage_failed"
    assert caught.value.stage == "result"
    assert caught.value.details["runtime_evidence"]["runtime_id"] == "runtime-1"
    assert caught.value.details["runtime_evidence"]["request_id"] == "failed-request"


def test_cleanup_runtime_retains_the_replacement_binding_plan(native_client):
    plan = _plan()
    reference = {
        "schema_version": "fabric.session_ref/v1alpha1",
        "adapter_id": "test.fabric.shim",
        "session_id": "restored",
    }
    resumed = {**plan, "session_ref": reference}
    failure = FabricRuntimeError("cleanup unconfirmed", code="cleanup_unconfirmed")
    failure._fabric_cleanup_runtime_handle = _runtime("runtime-2")
    failure._fabric_cleanup_runtime_plan = resumed
    native_client._attach_cleanup_runtime(
        failure, runtime_mod.RunPlan.from_mapping(plan)
    )
    assert failure.cleanup_runtime._plan.session_ref.session_id == "restored"
    assert not hasattr(failure, "_fabric_cleanup_runtime_plan")


def test_replacement_keeps_the_admission_slot_locked(
    native_client, mock_native, monkeypatch
):
    runtime = _runtime_wrapper(mock_native)
    runtime._client = native_client
    native_client._runtimes[runtime.runtime_id] = runtime
    original = native_client._record_stopped_runtime

    def can_acquire():
        acquired = native_client._runtime_records_lock.acquire(blocking=False)
        if acquired:
            native_client._runtime_records_lock.release()
        return acquired

    def record(*args, **kwargs):
        original(*args, **kwargs)
        with ThreadPoolExecutor(max_workers=1) as executor:
            assert not executor.submit(can_acquire).result(timeout=2), (
                "admission slot released during replacement"
            )

    monkeypatch.setattr(native_client, "_record_stopped_runtime", record)
    runtime._adopt_plugin_runtime(_plan(), _runtime("runtime-2"))


async def test_status_snapshots_are_captured_under_the_registry_lock(
    native_client, mock_native, monkeypatch
):
    runtime = await native_client.start_runtime(_config())
    original_id = runtime.runtime_id
    lock = native_client._runtime_records_lock
    entries = dict(native_client._runtimes)
    registry = MagicMock(wraps=entries)

    def can_acquire():
        acquired = lock.acquire(blocking=False)
        if acquired:
            lock.release()
        return acquired

    def get(identifier):
        with ThreadPoolExecutor(max_workers=1) as executor:
            assert not executor.submit(can_acquire).result(timeout=2), (
                "status read can race with replacement"
            )
        return entries.get(identifier)

    class ReplaceOnUnlock:
        def __enter__(self):
            lock.acquire()

        def __exit__(self, *_):
            lock.release()
            if runtime.runtime_id == original_id:
                monkeypatch.setattr(native_client, "_runtime_records_lock", lock)
                runtime._adopt_plugin_runtime(_plan(), _runtime("replacement"))

    registry.get.side_effect = get
    monkeypatch.setattr(native_client, "_runtimes", registry)
    monkeypatch.setattr(native_client, "_runtime_records_lock", ReplaceOnUnlock())
    report = await native_client.runtime_status(
        runtime_id=original_id, agent_name="demo"
    )
    assert report.runtime_id == report.handle.runtime_id == original_id
    assert runtime.runtime_id == "replacement"


def test_replacements_evict_only_stopped_records_and_preserve_pending_slots(
    native_client, mock_native, monkeypatch
):
    monkeypatch.setattr(client_mod, "_MAX_RUNTIME_RECORDS", 3)
    owner = Runtime(client=native_client, plan=_plan(), runtime=_runtime())
    other = Runtime(client=native_client, plan=_plan(), runtime=_runtime("other"))
    native_client._runtimes.update({owner.runtime_id: owner, other.runtime_id: other})
    reservation = object()
    native_client._pending_runtime_starts.add(reservation)
    for index in range(5):
        previous = owner.runtime_id
        owner._adopt_plugin_runtime(_plan(), _runtime(f"replacement-{index}"))
        assert native_client._runtimes[owner.runtime_id] is owner
        assert previous not in native_client._runtimes
        assert (
            len(native_client._runtimes)
            + len(native_client._stopped_status)
            + len(native_client._pending_runtime_starts)
            <= 3
        )
        assert native_client._runtimes["other"] is other
        assert reservation in native_client._pending_runtime_starts


@pytest.fixture(name="plugin_runtime")
def plugin_runtime_fixture(native_client, mock_native):
    plan = _plan()
    plan["config"]["runtime"] = {"keep_state": True, "artifacts": "/artifacts"}
    plan["capabilities"]["session_resume"] = True
    plan["adapter_descriptor"]["descriptor"]["adapter_id"] = "nvidia.fabric.hermes"
    ref = {
        "schema_version": "fabric.session_ref/v1alpha1",
        "adapter_id": "nvidia.fabric.hermes",
        "session_id": "native-1",
    }
    handle = {**_runtime(), "adapter_id": "nvidia.fabric.hermes", "session_ref": ref}
    original = mock_native.invoke_runtime.side_effect

    def invoke(*args):
        result = json.loads(original(*args))
        result.update(
            adapter_id="nvidia.fabric.hermes",
            session_ref=ref,
            status="failed",
            error={
                "stage": "invoke",
                "code": "hermes_plugin_restart_required",
                "message": "restart",
            },
            output={
                "plugin_restart": {"fingerprint": "a" * 64, "before_invocation": False}
            },
        )
        return json.dumps(result)

    mock_native.invoke_runtime.side_effect = invoke
    mock_native.start_runtime_in.side_effect = None
    mock_native.start_runtime_in.return_value = json.dumps(
        {**handle, "runtime_id": "runtime-2"}
    )
    runtime = Runtime(client=native_client, plan=plan, runtime=handle)
    native_client._runtimes[runtime.runtime_id] = runtime
    return runtime


@pytest.mark.parametrize("phase", ["invoke", "start"])
async def test_cancelled_plugin_turn_never_dispatches_a_continuation(
    plugin_runtime, mock_native, phase
):
    runtime = plugin_runtime
    entered, release = threading.Event(), threading.Event()
    selected = (
        mock_native.invoke_runtime
        if phase == "invoke"
        else mock_native.start_runtime_in
    )
    original = (
        selected.side_effect
        if phase == "invoke"
        else lambda *args: selected.return_value
    )

    def block(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)

    selected.side_effect = block
    task = asyncio.create_task(runtime.invoke(input="install plugin"))
    try:
        assert await _wait_for(entered)
        task.cancel()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    mock_native.invoke_runtime.assert_called_once()
    assert mock_native.start_runtime_in.call_count == (phase == "start")
    assert json.loads(mock_native.stop_runtime.call_args.args[1])["runtime_id"] == (
        "runtime-2" if phase == "start" else "runtime-1"
    )
    assert runtime.status is RuntimeStatus.STOPPED


async def test_historical_read_failure_does_not_fail_the_current_runtime(
    plugin_runtime, mock_native
):
    runtime = plugin_runtime

    def complete(plan, handle, request):
        handle, request = json.loads(handle), json.loads(request)
        return json.dumps(
            {
                "agent_name": "demo",
                "harness": "hermes",
                "adapter_kind": "python",
                "adapter_id": "nvidia.fabric.hermes",
                "runtime_id": handle["runtime_id"],
                "session_ref": handle["session_ref"],
                "invocation_id": "invocation-" + request["request_id"],
                "request_id": request["request_id"],
                "status": "succeeded",
                "output": "done",
            }
        )

    mock_native.invoke_runtime.side_effect = complete
    request = RunRequest(request_id="older-request", input="completed work")
    await runtime.invoke(request=request)
    plan = runtime._plan.to_mapping()
    plan["session_ref"] = runtime.session_ref.to_mapping()
    runtime._adopt_plugin_runtime(
        plan, {**runtime.handle.to_mapping(), "runtime_id": "runtime-2"}
    )
    mock_native.invocation_result.side_effect = FabricRuntimeError(
        "storage unavailable", stage="result", code="result_storage_failed"
    )
    with pytest.raises(FabricRuntimeError) as caught:
        await runtime.invoke(request=request)
    assert caught.value.code == "result_unavailable"
    assert runtime.status is RuntimeStatus.ACTIVE
    assert mock_native.invoke_runtime.call_count == 1
    assert (await runtime.invoke(input="new turn")).status == "succeeded"
    assert mock_native.invoke_runtime.call_count == 2


@pytest.mark.parametrize("adapter_id", ["nvidia.fabric.hermes", "example.custom"])
@pytest.mark.parametrize("previous_stream", [False, True])
async def test_disconnected_cancellable_waiter_preserves_runtime_and_result(
    mock_native, previous_stream, adapter_id
):
    from nemo_fabric.types import RunPlan, RuntimeHandle

    runtime = _runtime_wrapper(mock_native)
    plan = runtime._plan.to_mapping()
    plan["capabilities"]["cancellation"] = True
    runtime._plan = RunPlan.from_mapping(plan)
    handle = runtime._runtime.to_mapping()
    handle["adapter_id"] = adapter_id
    runtime._runtime = RuntimeHandle.from_mapping(handle)
    if previous_stream:
        previous_task = asyncio.get_running_loop().create_future()
        previous_task.set_result(None)
        runtime._current_stream = MagicMock(_finalized=True, _task=previous_task)
    entered, release = threading.Event(), threading.Event()
    original = mock_native.invoke_runtime.side_effect

    def invoke(*args):
        entered.set()
        assert release.wait(5)
        value = json.loads(original(*args))
        value["status"] = "cancelled"
        return json.dumps(value)

    mock_native.invoke_runtime.side_effect = invoke
    waiter = asyncio.create_task(
        runtime.invoke(request=RunRequest(input="Monday", request_id="q"))
    )
    try:
        assert await _wait_for(entered)
        waiter.cancel()
        await asyncio.sleep(0.02)
        assert not waiter.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        mock_native.stop_runtime.assert_not_called()
        assert runtime.status == RuntimeStatus.ACTIVE
        assert runtime.invocations[0]["request_id"] == "q"
    finally:
        release.set()
        await asyncio.gather(waiter, return_exceptions=True)
