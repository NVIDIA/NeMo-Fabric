# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for runtime resource snapshots."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import nemo_fabric._native as native
import pytest
from nemo_fabric import Fabric
from nemo_fabric import FabricConfig
from nemo_fabric import FabricConfigError
from nemo_fabric import FabricRuntimeError
from nemo_fabric import InvocationSystemStats
from nemo_fabric import ResourceObservation
from nemo_fabric import ResourceObservationUnavailableError
from nemo_fabric import ResourceObservationUnsupportedError
from nemo_fabric import RunRequest
from nemo_fabric import RunResult
from nemo_fabric import Runtime
from nemo_fabric import RuntimeResourceSnapshot

_SNAPSHOT = {
    "runtime_id": "runtime-1",
    "started_at": "2026-10-15T09:00:00.000Z",
    "observed_at": "2026-10-15T09:00:05.250Z",
    "resident_memory_bytes": 52_428_800,
    "process_count": 3,
    "cpu_time_seconds": 1.25,
}
_SUPPORTED_PLATFORM = sys.platform in {"linux", "darwin"}


def _shim_config() -> FabricConfig:
    return FabricConfig.from_mapping(
        {
            "metadata": {"name": "resource-snapshot-probe"},
            "harness": {
                "adapter_id": "test.fabric.hermes_shim",
                "resolution": "preinstalled",
            },
            "discovery": {"local_paths": ["adapters"]},
        }
    )


def _runtime_with_native(native_module: Any) -> Runtime:
    client = Fabric()
    client._native_module = lambda: native_module  # type: ignore[method-assign]
    return Runtime(
        client=client,
        plan={
            "agent_name": "demo",
            "base_dir": ".",
            "config": {
                "metadata": {"name": "demo"},
                "harness": {"adapter_id": "test.fabric.shim"},
            },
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
        },
        runtime={
            "runtime_id": "runtime-1",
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
        },
    )


def test_runtime_resource_snapshot_round_trips_and_rejects_invalid_fields():
    snapshot = RuntimeResourceSnapshot.from_mapping(_SNAPSHOT)
    assert snapshot.cpu_time_seconds == 1.25
    assert snapshot.to_mapping() == _SNAPSHOT

    for field, value in (
        ("resident_memory_bytes", -1),
        ("process_count", True),
        ("cpu_time_seconds", float("nan")),
        ("observed_at", ""),
    ):
        with pytest.raises(FabricConfigError):
            RuntimeResourceSnapshot.from_mapping({**_SNAPSHOT, field: value})


@pytest.mark.parametrize("field", ["started_at", "observed_at"])
def test_runtime_resource_snapshot_timestamps_accept_core_utc_format(field):
    snapshot = RuntimeResourceSnapshot.from_mapping(
        {**_SNAPSHOT, field: "2026-10-14T18:01:10.205Z"}
    )

    assert getattr(snapshot, field) == "2026-10-14T18:01:10.205Z"


@pytest.mark.parametrize("field", ["started_at", "observed_at"])
@pytest.mark.parametrize(
    "value",
    [
        "yesterday",
        "2026-10-14",
        "2026-10-14T18:01:10+02:00",
        "2026-10-14T180110Z",
    ],
)
def test_runtime_resource_snapshot_timestamps_reject_non_rfc3339_utc(field, value):
    with pytest.raises(FabricConfigError, match="RFC 3339 UTC timestamp"):
        RuntimeResourceSnapshot.from_mapping({**_SNAPSHOT, field: value})


def test_run_result_resource_snapshot_is_typed_or_none():
    base = {
        "agent_name": "demo",
        "harness": "hermes",
        "adapter_kind": "python",
        "runtime_id": "runtime-1",
        "invocation_id": "invocation-1",
        "request_id": "request-1",
        "status": "succeeded",
    }

    with_snapshot = RunResult.from_mapping({**base, "resource_snapshot": _SNAPSHOT})
    without_snapshot = RunResult.from_mapping(base)

    assert isinstance(with_snapshot.resource_snapshot, RuntimeResourceSnapshot)
    assert with_snapshot.resource_snapshot.process_count == 3
    assert without_snapshot.resource_snapshot is None
    assert without_snapshot.system_stats is None


@pytest.mark.parametrize("status", ["unavailable", "unsupported"])
def test_system_stats_preserve_missing_readings_without_inventing_zero(status):
    stats = InvocationSystemStats.from_mapping(
        {
            "elapsed_seconds": 2.5,
            "before": {"status": "available", "snapshot": _SNAPSHOT},
            "after": {"status": status, "reason": "no process reader"},
        }
    )
    assert isinstance(stats.before, ResourceObservation)
    assert stats.before.snapshot.cpu_time_seconds == 1.25
    assert stats.before.reason is None
    assert stats.after.snapshot is None
    assert stats.after.reason == "no process reader"
    assert stats.cpu_time_seconds_estimate is None
    assert stats.to_mapping()["after"] == {
        "status": status,
        "reason": "no process reader",
    }


@pytest.mark.parametrize(
    "observation",
    [
        {"status": "available"},
        {"status": "available", "snapshot": _SNAPSHOT, "reason": "contradiction"},
        {"status": "unavailable", "reason": "missing", "snapshot": _SNAPSHOT},
        {"status": "unsupported", "reason": ""},
        {"status": "unknown"},
    ],
)
def test_resource_observation_rejects_invalid_states(observation):
    with pytest.raises(FabricConfigError):
        ResourceObservation.from_mapping(observation)


@pytest.mark.parametrize("field", ["elapsed_seconds", "cpu_time_seconds_estimate"])
@pytest.mark.parametrize("value", [-1, True, float("nan"), float("inf")])
def test_system_stats_reject_invalid_measurements(field, value):
    with pytest.raises(FabricConfigError):
        InvocationSystemStats.from_mapping(
            {
                "elapsed_seconds": 2.5,
                "before": {"status": "available", "snapshot": _SNAPSHOT},
                "after": {"status": "available", "snapshot": _SNAPSHOT},
                field: value,
            }
        )


@pytest.mark.parametrize(
    ("native_name", "sdk_type", "code"),
    [
        (
            "ResourceObservationUnavailableError",
            ResourceObservationUnavailableError,
            "resource_observation_unavailable",
        ),
        (
            "ResourceObservationUnsupportedError",
            ResourceObservationUnsupportedError,
            "resource_observation_unsupported",
        ),
    ],
)
async def test_resource_snapshot_native_error_maps_to_typed_sdk_error(
    native_name, sdk_type, code
):
    native_error = getattr(native, native_name)
    fake_native = MagicMock()
    fake_native.ResourceObservationUnavailableError = (
        native.ResourceObservationUnavailableError
    )
    fake_native.ResourceObservationUnsupportedError = (
        native.ResourceObservationUnsupportedError
    )
    fake_native.runtime_resource_snapshot.side_effect = native_error("no reader")
    runtime = _runtime_with_native(fake_native)

    with pytest.raises(sdk_type) as caught:
        await runtime.resource_snapshot()

    assert isinstance(caught.value, FabricRuntimeError)
    assert caught.value.code == code
    assert caught.value.stage == "resource_snapshot"


@pytest.mark.skipif(not _SUPPORTED_PLATFORM, reason="needs a process reader")
async def test_resource_snapshot_reads_active_runtime_and_final_result(
    hermes_shim_agent_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("ADAPTER_PYTHON", sys.executable)
    runtime = await Fabric().start_runtime(
        _shim_config(), base_dir=hermes_shim_agent_dir
    )
    try:
        invocation = asyncio.create_task(
            runtime.invoke(
                request=RunRequest(input="slow", context={"delay_seconds": 2})
            )
        )
        await asyncio.sleep(0.3)
        live = await runtime.resource_snapshot()
        assert not invocation.done(), "snapshot waited for the invocation"
        result = await invocation
    finally:
        await runtime.stop()

    assert live.runtime_id == runtime.runtime_id
    assert live.process_count >= 1
    assert live.resident_memory_bytes > 0
    assert isinstance(result.resource_snapshot, RuntimeResourceSnapshot)
    assert result.resource_snapshot.runtime_id == runtime.runtime_id
    assert result.resource_snapshot.started_at == live.started_at
    stats = result.system_stats
    assert isinstance(stats, InvocationSystemStats)
    assert stats.elapsed_seconds >= 2
    assert stats.before.snapshot.runtime_id == runtime.runtime_id
    assert stats.after.snapshot == result.resource_snapshot
    serialized = result.to_mapping()
    assert (
        serialized["system_stats"]["after"]["snapshot"]
        == serialized["resource_snapshot"]
    )
    assert RunResult.from_mapping(serialized).system_stats == stats
    with pytest.raises(ResourceObservationUnavailableError):
        await runtime.resource_snapshot()


@pytest.mark.skipif(_SUPPORTED_PLATFORM, reason="platform has a process reader")
async def test_resource_snapshot_on_unsupported_platform_raises_unsupported(
    hermes_shim_agent_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("ADAPTER_PYTHON", sys.executable)
    runtime = await Fabric().start_runtime(
        _shim_config(), base_dir=hermes_shim_agent_dir
    )
    try:
        with pytest.raises(ResourceObservationUnsupportedError):
            await runtime.resource_snapshot()
        result = await runtime.invoke(input="hello")
    finally:
        await runtime.stop()

    assert result.resource_snapshot is None
    assert result.system_stats.before.status == "unsupported"
    assert result.system_stats.after.status == "unsupported"
    assert result.system_stats.cpu_time_seconds_estimate is None


async def test_snapshot_captures_one_generation_under_the_registry_lock(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import json

    module = MagicMock()
    runtime = _runtime_with_native(module)
    lock = runtime._client._runtime_records_lock

    def can_acquire():
        acquired = lock.acquire(blocking=False)
        if acquired:
            lock.release()
        return acquired

    original_plan = type(runtime._plan).to_mapping
    original_handle = type(runtime.handle).to_mapping
    expected_plan, expected_handle = (
        original_plan(runtime._plan),
        original_handle(runtime.handle),
    )
    next_plan = {**expected_plan, "base_dir": "./replacement"}
    next_handle = {
        **expected_handle,
        "runtime_id": "runtime-2",
        "runtime_binding": "binding-2",
    }

    def capture(original):
        def mapping(value):
            with ThreadPoolExecutor(max_workers=1) as executor:
                assert not executor.submit(can_acquire).result(timeout=2)
            return original(value)

        return mapping

    monkeypatch.setattr(type(runtime._plan), "to_mapping", capture(original_plan))
    monkeypatch.setattr(type(runtime.handle), "to_mapping", capture(original_handle))

    class ReplaceOnUnlock:
        def __enter__(self):
            lock.acquire()

        def __exit__(self, *_):
            lock.release()
            if runtime.runtime_id == expected_handle["runtime_id"]:
                monkeypatch.setattr(runtime._client, "_runtime_records_lock", lock)
                runtime._adopt_plugin_runtime(next_plan, next_handle)

    monkeypatch.setattr(runtime._client, "_runtime_records_lock", ReplaceOnUnlock())

    def snapshot(plan, handle):
        with ThreadPoolExecutor(max_workers=1) as executor:
            assert executor.submit(can_acquire).result(timeout=2)
        assert json.loads(plan) == expected_plan
        assert json.loads(handle) == expected_handle
        return json.dumps(_SNAPSHOT)

    module.runtime_resource_snapshot.side_effect = snapshot
    assert (await runtime.resource_snapshot()).runtime_id == "runtime-1"
    assert runtime.runtime_id == "runtime-2"
