# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise host-to-task runtime control through the public SDK.

A model-free stdio provider stands in for OpenShell while a separate task SDK
runs the fixture adapter. The tests cover lifecycle, runtime identity, request
forwarding, artifacts, and uncertain command results.
"""

import asyncio
import json
import os
from pathlib import Path
import shutil
import sys

import pytest
from nemo_fabric import (
    DiscoveryConfig,
    EnvironmentConfig,
    EnvironmentReference,
    Fabric,
    FabricConfig,
    FabricRuntimeError,
    HarnessConfig,
    MetadataConfig,
    RunRequest,
    RuntimeConfig,
    TelemetryConfig,
)

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="Unix OpenShell host provider"
)
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/openshell_echo"


@pytest.fixture(name="remote_config")
def remote_config_fixture(tmp_path, monkeypatch, python_adapter_environment):
    task = tmp_path / "task"
    task.mkdir()
    shutil.copy(FIXTURE / "agent.py", task / "echo_adapter.py")
    descriptor = json.loads((FIXTURE / "echo.fabric-adapter.json").read_text())
    descriptor["runner"] = {
        "module": "echo_adapter",
        "python": str(python_adapter_environment(task)),
        "cwd": str(task),
    }
    (task / "echo.fabric-adapter.json").write_text(json.dumps(descriptor))
    (task / "workspace").mkdir()
    provider = tmp_path / "provider"
    provider.write_text(
        f"#!{sys.executable}\n" + (FIXTURE / "sdk_provider.py").read_text()
    )
    provider.chmod(0o700)
    monkeypatch.setenv("NEMO_FABRIC_OPEN_SHELL_PROVIDER", str(provider))
    monkeypatch.setenv(
        "FABRIC_TEST_ARTIFACT_READER",
        str(
            Path(__file__).resolve().parents[2]
            / "environment-providers/openshell/src/read_artifacts.py"
        ),
    )
    monkeypatch.setenv("FABRIC_TEST_PROVIDER_LOG", str(tmp_path / "provider.jsonl"))
    return FabricConfig(
        metadata=MetadataConfig(name="echo"),
        harness=HarnessConfig(
            adapter_id=descriptor["adapter_id"], resolution="preinstalled"
        ),
        discovery=DiscoveryConfig(local_paths=[task]),
        runtime=RuntimeConfig(artifacts=tmp_path / "host-artifacts"),
        environment=EnvironmentConfig(
            provider="openshell",
            ownership="caller_owned",
            workspace=str(task / "workspace"),
            artifacts=str(task / "artifacts"),
            connection={
                "gateway": "https://fixture.invalid",
                "workspace": "default",
                "sandbox_id": f"fixture-{tmp_path.name}",
            },
            settings={"task_discovery_paths": [str(task)]},
        ),
    )


async def test_remote_retained_runtime_can_start_without_a_native_session(
    remote_config, tmp_path
):
    descriptor_path = tmp_path / "task/echo.fabric-adapter.json"
    descriptor = json.loads(descriptor_path.read_text())
    descriptor["config"]["accepts"] = ["runtime.keep_state"]
    descriptor["capabilities"]["session_resume"] = True
    descriptor_path.write_text(json.dumps(descriptor))
    remote_config.runtime.keep_state = True
    fabric = Fabric()
    environment = await fabric.attach_environment(
        remote_config,
        EnvironmentReference.from_mapping(
            {
                "provider": "openshell",
                "resource": {
                    "sandbox_name": "echo",
                    "sandbox_id": remote_config.environment.connection["sandbox_id"],
                },
            }
        ),
    )
    try:
        async with await fabric.start_runtime_in(remote_config, environment) as runtime:
            assert runtime.session_ref is None
            result = await runtime.invoke(input="A fresh native-only runtime.")
            assert result.status == "succeeded"
            assert result.session_ref is None
    finally:
        await fabric.release_environment(environment)


async def test_real_task_sdk_retains_state_and_collects_declared_artifacts(
    remote_config, tmp_path
):
    # Reject delivery locally while checking that the guest cannot report twice.
    os.environ["NEMO_FABRIC_USAGE_ENDPOINT"] = "disabled"
    remote_config.telemetry = TelemetryConfig(usage_enabled=True)
    fabric = Fabric()
    environment = await fabric.attach_environment(
        remote_config,
        EnvironmentReference.from_mapping(
            {
                "provider": "openshell",
                "resource": {
                    "sandbox_name": "echo",
                    "sandbox_id": remote_config.environment.connection["sandbox_id"],
                },
            }
        ),
    )
    runtime = await fabric.start_runtime_in(remote_config, environment)
    try:
        with pytest.raises(FabricRuntimeError):
            await fabric.release_environment(environment)
        first_input = ["review-tag-fir-724", {"stream": True}, None]
        first = await runtime.invoke(
            request=RunRequest(
                input=first_input, request_id="host-first", context={"turn": 1}
            )
        )
        second = await runtime.invoke(
            request=RunRequest(
                input={"follow_up": True}, request_id="host-second", context={"turn": 2}
            )
        )
        assert first.runtime_id == second.runtime_id == runtime.runtime_id
        assert first.request_id == "host-first"
        assert second.request_id == "host-second"
        assert first.output == {"first_input": first_input, "turn": 1}
        assert second.output == {"first_input": first_input, "turn": 2}
        receipt = next(
            artifact
            for artifact in second.artifacts.artifacts
            if artifact.name == "echo"
        )
        assert receipt.path.is_file()
        assert json.loads(receipt.path.read_text()) == dict(second.output)
        assert str(receipt.path).startswith(str(tmp_path / "host-artifacts"))
        records = [
            json.loads(line)
            for line in (tmp_path / "provider.jsonl").read_text().splitlines()
        ]
        commands = [
            record
            for record in records
            if record["frame"]["operation"] == "runtime_command"
        ]
        assert commands[0]["frame"]["command"]["operation"] == "check"
        commands = [
            record
            for record in commands
            if record["frame"]["command"]["operation"] != "check"
        ]
        assert commands[0]["output"]["value"]["runtime_id"] == runtime.runtime_id
        task_config = commands[0]["frame"]["command"]["config"]
        assert not task_config.get("telemetry", {}).get("usage_enabled", False)
        assert task_config["environment"]["provider"] == "local"
        assert task_config["environment"].get("connection", {}) == {}
        assert (
            task_config["runtime"]["artifacts"] == remote_config.environment.artifacts
        )
        assert commands[1]["frame"]["command"]["request"]["input"] == first_input
        assert commands[1]["frame"]["command"]["request"]["context"] == {"turn": 1}
    finally:
        await runtime.stop()
        await fabric.release_environment(environment)
    rebound = await fabric.attach_environment(
        remote_config,
        EnvironmentReference.from_mapping(
            {"provider": "openshell", "resource": {"sandbox_name": "echo"}}
        ),
    )
    restarted = await fabric.start_runtime_in(remote_config, rebound)
    try:
        result = await restarted.invoke(input="after-reattach")
        assert result.status == "succeeded"
        assert result.output == {"first_input": "after-reattach", "turn": 1}
    finally:
        await restarted.stop()
        await fabric.release_environment(rebound)


@pytest.mark.parametrize(
    "initial_state", ["unavailable", "stopping", "unknown", "malformed"]
)
async def test_start_waits_for_a_passing_server_check(
    remote_config, tmp_path, initial_state
):
    os.environ["FABRIC_TEST_SERVER_SEQUENCE"] = json.dumps(
        [initial_state, "responding"]
    )
    fabric = Fabric()
    environment = await fabric.attach_environment(
        remote_config,
        EnvironmentReference.from_mapping(
            {"provider": "openshell", "resource": {"sandbox_name": "echo"}}
        ),
    )
    runtime = await fabric.start_runtime_in(remote_config, environment)
    try:
        records = [
            json.loads(line)
            for line in (tmp_path / "provider.jsonl").read_text().splitlines()
        ]
        commands = [
            record
            for record in records
            if record["frame"]["operation"] == "runtime_command"
        ]
        assert [record["frame"]["command"]["operation"] for record in commands] == [
            "check",
            "check",
            "start",
        ]
        for record in commands[:2]:
            command = record["frame"]["command"]
            assert set(command) == {"operation", "timeout_seconds"}
            assert 0 < command["timeout_seconds"] <= 105
        assert (
            commands[1]["frame"]["command"]["timeout_seconds"]
            < commands[0]["frame"]["command"]["timeout_seconds"]
        )
        assert commands[1]["output"]["value"]["outcome"] == "passed"
        assert commands[2]["frame"]["timeout_seconds"] == 105
    finally:
        await runtime.stop()
        await fabric.release_environment(environment)


async def test_start_accepts_a_slow_server_check(remote_config, tmp_path, monkeypatch):
    delay_seconds = 3.25
    monkeypatch.setenv("FABRIC_TEST_SERVER_DELAY_SECONDS", str(delay_seconds))
    fabric = Fabric()
    environment = await fabric.attach_environment(
        remote_config,
        EnvironmentReference.from_mapping(
            {"provider": "openshell", "resource": {"sandbox_name": "echo"}}
        ),
    )
    runtime = await fabric.start_runtime_in(remote_config, environment)
    try:
        records = [
            json.loads(line)
            for line in (tmp_path / "provider.jsonl").read_text().splitlines()
        ]
        commands = [
            record["frame"]
            for record in records
            if record["frame"]["operation"] == "runtime_command"
        ]
        assert [frame["command"]["operation"] for frame in commands] == [
            "check",
            "start",
        ]
        check_budget = commands[0]["command"]["timeout_seconds"]
        assert delay_seconds < check_budget <= 105
        assert commands[1]["timeout_seconds"] == 105
    finally:
        await runtime.stop()
        await fabric.release_environment(environment)


@pytest.mark.parametrize("partial", [None, {"partial": "review"}])
async def test_failed_task_result_preserves_output_error_and_artifacts(
    remote_config, partial
):
    fabric = Fabric()
    environment = await fabric.attach_environment(
        remote_config,
        EnvironmentReference.from_mapping(
            {"provider": "openshell", "resource": {"sandbox_name": "echo"}}
        ),
    )
    runtime = await fabric.start_runtime_in(remote_config, environment)
    try:
        await runtime.invoke(input="first")
        result = await runtime.invoke(
            request=RunRequest(
                input="second",
                request_id="failed-turn",
                context={"fail": True, "partial_output": partial},
            )
        )
        assert result.status == "failed"
        assert result.output == partial
        assert result.request_id == "failed-turn"
        assert result.error.code == "echo_failed"
        receipt = next(
            artifact
            for artifact in result.artifacts.artifacts
            if artifact.name == "echo"
        )
        assert receipt.path.is_file()
    finally:
        await runtime.stop()
        await fabric.release_environment(environment)


async def test_internal_sdk_files_are_excluded_from_declared_artifact_collection(
    remote_config,
):
    fabric = Fabric()
    environment = await fabric.attach_environment(
        remote_config,
        EnvironmentReference.from_mapping(
            {"provider": "openshell", "resource": {"sandbox_name": "echo"}}
        ),
    )
    runtime = await fabric.start_runtime_in(remote_config, environment)
    try:
        await runtime.invoke(input="first")
        result = await runtime.invoke(
            request=RunRequest(
                input="second",
                request_id="internal-output",
                context={"large_internal_artifact": True},
            )
        )
        assert result.status == "succeeded"
        assert [artifact.name for artifact in result.artifacts.artifacts] == ["echo"]
        assert result.artifacts.artifacts[0].path.is_file()
    finally:
        await runtime.stop()
        await fabric.release_environment(environment)


async def test_runtime_workers_invoke_concurrently_and_stop_independently(
    remote_config, tmp_path
):
    fabric = Fabric()
    environment = await fabric.attach_environment(
        remote_config,
        EnvironmentReference.from_mapping(
            {"provider": "openshell", "resource": {"sandbox_name": "echo"}}
        ),
    )
    first = await fabric.start_runtime_in(remote_config, environment)
    second = await fabric.start_runtime_in(remote_config, environment)
    third = None
    first_stopped = False
    barrier = str(tmp_path / "parallel-invoke")
    try:
        first_result, second_result = await asyncio.gather(
            first.invoke(
                request=RunRequest(
                    input="first",
                    request_id="parallel-first",
                    context={"parallel_barrier": barrier},
                )
            ),
            second.invoke(
                request=RunRequest(
                    input="second",
                    request_id="parallel-second",
                    context={"parallel_barrier": barrier},
                )
            ),
        )
        assert first_result.output["both_runtimes_entered"] is True
        assert second_result.output["both_runtimes_entered"] is True
        assert first_result.runtime_id == first.runtime_id
        assert second_result.runtime_id == second.runtime_id

        await first.stop()
        first_stopped = True
        after_stop = await second.invoke(input="still active")
        assert after_stop.status == "succeeded"
        third = await fabric.start_runtime_in(remote_config, environment)
        assert third.runtime_id not in {first.runtime_id, second.runtime_id}
        await third.stop()
        third = None
    finally:
        if third is not None:
            try:
                await third.stop()
            except FabricRuntimeError:
                pass
        if not first_stopped:
            try:
                await first.stop()
            except FabricRuntimeError:
                pass
        try:
            await second.stop()
        except FabricRuntimeError:
            pass
        await fabric.release_environment(environment)


def test_canonical_telemetry_survives_native_compatibility_fields():
    from nemo_fabric import TelemetryRef

    public = {
        "provider": "relay",
        "kind": "trace",
        "uri": "https://fixture.invalid/trace",
        "trace_id": "trace-1",
        "metadata": {"relay_enabled": True},
    }
    result = TelemetryRef.from_mapping({**public, "relay_enabled": False})
    assert result.to_mapping() == public
    native = TelemetryRef.from_mapping(
        {
            "relay_enabled": True,
            "metadata": {
                "telemetry_providers": ["relay"],
                "relay_output_dir": "/sandbox/relay",
                "trace_id": "trace-2",
            },
        }
    )
    assert native.provider == "relay"
    assert native.uri == "/sandbox/relay"
    assert native.trace_id == "trace-2"


@pytest.mark.parametrize("fault", ["start", "invoke", "stop"])
async def test_uncertain_outcomes_are_not_replayed_after_reattachment(
    remote_config, tmp_path, fault, monkeypatch
):
    monkeypatch.setenv("FABRIC_TEST_PROVIDER_FAULT", fault)
    fabric = Fabric()
    reference = EnvironmentReference.from_mapping(
        {"provider": "openshell", "resource": {"sandbox_name": "echo"}}
    )
    environment = await fabric.attach_environment(remote_config, reference)
    runtime = None
    runtime_id = None
    try:
        if fault == "start":
            with pytest.raises(FabricRuntimeError):
                await fabric.start_runtime_in(remote_config, environment)
        else:
            runtime = await fabric.start_runtime_in(remote_config, environment)
            runtime_id = runtime.runtime_id
            if fault == "invoke":
                with pytest.raises(FabricRuntimeError):
                    await runtime.invoke(input="apply once")
            else:
                with pytest.raises(FabricRuntimeError):
                    await runtime.stop()
        if fault == "stop":
            # The stop may have taken effect despite its malformed response; do
            # not retry it from test cleanup.
            runtime = None
        await fabric.release_environment(environment)
        if fault != "start":
            monkeypatch.setenv("FABRIC_TEST_PROVIDER_FAULT", "")
        rebound = await fabric.attach_environment(remote_config, reference)
        if fault == "start":
            with pytest.raises(FabricRuntimeError):
                await fabric.start_runtime_in(remote_config, rebound)
        else:
            restarted = await fabric.start_runtime_in(remote_config, rebound)
            assert restarted.runtime_id != runtime_id
            await restarted.stop()
        await fabric.release_environment(rebound)
        records = [
            json.loads(line)
            for line in (tmp_path / "provider.jsonl").read_text().splitlines()
        ]
        operations = [
            record["frame"]["command"]["operation"]
            for record in records
            if record["frame"]["operation"] == "runtime_command"
        ]
        assert operations.count("start") == (1 if fault == "start" else 2)
        assert operations.count("invoke") == (1 if fault == "invoke" else 0)
        assert (
            operations.count("stop")
            == {
                "start": 0,
                "invoke": 1,
                "stop": 2,
            }[fault]
        )
    finally:
        if runtime is not None:
            try:
                await runtime.stop()
            except FabricRuntimeError:
                pass
        try:
            await fabric.release_environment(environment)
        except FabricRuntimeError:
            # An unresolved operation deliberately retains the environment binding.
            pass


@pytest.mark.parametrize("ownership", ["caller_owned", "fabric_owned"])
async def test_software_reports_keep_host_guest_and_provider_capture_times(
    remote_config, tmp_path, monkeypatch, ownership
):
    captured = 1793102400123
    monkeypatch.setenv(
        "FABRIC_TEST_PROVIDER_SOFTWARE",
        json.dumps(
            {
                "openshell.gateway_version": "0.0.0-rc.7+full-build",
                "openshell.gateway_version_observed_at_millis": captured,
            }
        ),
    )
    fabric = Fabric()
    remote_config.environment.ownership = ownership
    if ownership == "fabric_owned":
        remote_config.environment.connection.pop("sandbox_id")
        remote_config.environment.settings.update(
            image="fixture.invalid/fabric@sha256:" + "a" * 64,
            command=["fabric-agent-ctl", "serve"],
        )
        environment = await fabric.prepare_environment(remote_config)
    else:
        environment = await fabric.attach_environment(
            remote_config,
            EnvironmentReference.from_mapping(
                {
                    "provider": "openshell",
                    "resource": {
                        "sandbox_name": "echo",
                        "sandbox_id": remote_config.environment.connection[
                            "sandbox_id"
                        ],
                    },
                }
            ),
        )
    try:
        async with await fabric.start_runtime_in(remote_config, environment) as runtime:
            first = await runtime.invoke(input="first software observation")
            second = await runtime.invoke(input="second software observation")
        assert first.execution.to_mapping() == second.execution.to_mapping()
        from _utils.provenance_capture import capture_result

        capture_result("sandbox-" + ownership + "-1", first)
        capture_result("sandbox-" + ownership + "-2", second)
        environments = first.execution.software_environments
        participants = {p for env in environments for p in env.participants}
        assert {
            "caller_sdk",
            "caller_core",
            "guest_sdk",
            "guest_core",
            "adapter",
        } <= participants
        sandbox = first.execution.infrastructure["sandbox"]
        assert sandbox["service_version"]["value"] == "0.0.0-rc.7+full-build"
        assert sandbox["service_version"]["observed_at"] == "2026-10-27T12:00:00.123Z"
        assert "container" not in first.execution.infrastructure
        served = set(sandbox["context_refs"])
        assert not any(
            "caller_sdk" in env.participants and env.context_ref in served
            for env in environments
        )
        assert all(
            env.context_ref in served
            for env in environments
            if "guest_sdk" in env.participants
        )
        assert first.status == second.status == "succeeded"
    finally:
        await fabric.release_environment(environment)


@pytest.mark.parametrize(
    "fault", ["FABRIC_TEST_DROP_EXECUTION", "FABRIC_TEST_MALFORM_EXECUTION"]
)
async def test_old_or_malformed_guest_report_preserves_outcome_and_host_snapshot(
    remote_config, monkeypatch, fault
):
    monkeypatch.setenv(fault, "1")
    fabric = Fabric()
    environment = await fabric.attach_environment(
        remote_config,
        EnvironmentReference.from_mapping(
            {
                "provider": "openshell",
                "resource": {
                    "sandbox_name": "echo",
                    "sandbox_id": remote_config.environment.connection["sandbox_id"],
                },
            }
        ),
    )
    try:
        async with await fabric.start_runtime_in(remote_config, environment) as runtime:
            result = await runtime.invoke(input="still succeeds")
        assert result.status == "succeeded"
        assert any(
            "caller_sdk" in env.participants and env.entries
            for env in result.execution.software_environments
        )
        missing = [
            env
            for env in result.execution.software_environments
            if "guest_sdk" in env.participants
        ]
        assert missing and not all(env.complete for env in missing)
        from _utils.provenance_capture import capture_result

        capture_result("sandbox-" + fault.lower(), result)
    finally:
        await fabric.release_environment(environment)


async def test_disabled_provenance_crosses_the_real_guest_sdk_dispatch(
    remote_config, tmp_path
):
    remote_config.provenance.enabled = False
    fabric = Fabric()
    environment = await fabric.attach_environment(
        remote_config,
        EnvironmentReference.from_mapping(
            {
                "provider": "openshell",
                "resource": {
                    "sandbox_name": "echo",
                    "sandbox_id": remote_config.environment.connection["sandbox_id"],
                },
            }
        ),
    )
    try:
        async with await fabric.start_runtime_in(remote_config, environment) as runtime:
            result = await runtime.invoke(input="disabled in host and guest")
        assert result.status == "succeeded"
        assert result.execution is None
        frames = [
            json.loads(line)["frame"]
            for line in (tmp_path / "provider.jsonl").read_text().splitlines()
        ]
        start = next(
            frame
            for frame in frames
            if frame.get("command", {}).get("operation") == "start"
        )
        assert start["command"]["config"]["provenance"]["enabled"] is False
        from _utils.provenance_capture import capture_result

        capture_result("disabled-sandbox", result)
    finally:
        await fabric.release_environment(environment)


@pytest.mark.parametrize("timeout", [None, 900.25])
async def test_invocation_timeout_is_preserved_without_a_provider_cap(
    remote_config, tmp_path, timeout
):
    remote_config.runtime.timeout_seconds = timeout
    fabric = Fabric()
    environment = await fabric.attach_environment(
        remote_config,
        EnvironmentReference.from_mapping(
            {
                "provider": "openshell",
                "resource": {
                    "sandbox_name": "echo",
                    "sandbox_id": remote_config.environment.connection["sandbox_id"],
                },
            }
        ),
    )
    try:
        async with await fabric.start_runtime_in(remote_config, environment) as runtime:
            result = await runtime.invoke(input="deadline")
            assert result.status == "succeeded"
    finally:
        await fabric.release_environment(environment)
    frames = [
        json.loads(line)["frame"]
        for line in (tmp_path / "provider.jsonl").read_text().splitlines()
    ]
    commands = [frame for frame in frames if frame["operation"] == "runtime_command"]
    start = next(
        frame for frame in commands if frame["command"]["operation"] == "start"
    )
    assert start["command"]["config"]["runtime"].get("timeout_seconds") == timeout
    invoke = next(
        frame for frame in commands if frame["command"]["operation"] == "invoke"
    )
    assert invoke["timeout_seconds"] == (916 if timeout else None)


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_invalid_invocation_timeouts_are_rejected(timeout):
    with pytest.raises(ValueError):
        RuntimeConfig(timeout_seconds=timeout)


async def test_collection_limit_preserves_failed_result_and_active_runtime(
    remote_config, tmp_path, monkeypatch
):
    configured = 1024 * 1024
    monkeypatch.setenv(
        "FABRIC_TEST_ARTIFACT_LIMIT",
        json.dumps(
            dict(
                limit="max_artifact_file_bytes",
                configured=configured,
                observed=configured + 1,
                asset="echo.json",
            )
        ),
    )
    fabric = Fabric()
    environment = await fabric.attach_environment(
        remote_config,
        EnvironmentReference.from_mapping(
            {
                "provider": "openshell",
                "resource": {
                    "sandbox_name": "echo",
                    "sandbox_id": remote_config.environment.connection["sandbox_id"],
                },
            }
        ),
    )
    runtime = await fabric.start_runtime_in(remote_config, environment)
    try:
        await runtime.invoke(input="first")
        result = await runtime.invoke(input="second")
        assert result.status == "failed"
        assert result.error.code == "response_limit_exceeded"
        assert result.error.metadata == dict(
            limit="max_artifact_file_bytes",
            configured=configured,
            observed=configured + 1,
            asset="echo.json",
        )
        assert result.output is None
        assert not result.artifacts.artifacts
        assert not list((tmp_path / "host-artifacts").rglob("echo.json"))
        assert (await runtime.invoke(input="third")).status == "succeeded"
    finally:
        await runtime.stop()


@pytest.mark.parametrize(
    "fault", ["unexpected_session_start", "unexpected_session_result"]
)
async def test_remote_session_identity_cannot_be_added_to_a_legacy_runtime(
    remote_config, monkeypatch, fault
):
    monkeypatch.setenv("FABRIC_TEST_PROVIDER_FAULT", fault)
    fabric = Fabric()
    environment = await fabric.attach_environment(
        remote_config,
        EnvironmentReference.from_mapping(
            {"provider": "openshell", "resource": {"sandbox_name": "echo"}}
        ),
    )
    if fault == "unexpected_session_start":
        with pytest.raises(FabricRuntimeError):
            await fabric.start_runtime_in(remote_config, environment)
    else:
        runtime = await fabric.start_runtime_in(remote_config, environment)
        try:
            with pytest.raises(FabricRuntimeError):
                await runtime.invoke(input="Check the bound session.")
        finally:
            await runtime.stop()
