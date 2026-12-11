# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public steer operations keep the selected invocation's identity."""

import asyncio
import json
from unittest.mock import MagicMock

import pytest
from test_runtime import _plan, _runtime, _runtime_wrapper
from nemo_fabric.runtime_server import cli, protocol


def test_steer_command_targets_original_request():
    command = cli.parse_command(
        [
            "steer",
            "--agent",
            "demo",
            "--runtime-id",
            "runtime-1",
            "--request-id",
            "venue-1",
            "--message",
            "Check Tuesday instead.",
            "--timeout-seconds",
            "1",
        ]
    )
    assert command["request_id"] == "venue-1"
    assert command["runtime_id"] == "runtime-1"
    assert command["timeout_seconds"] == 1
    protocol.validate_request(command)


async def test_steer_sdk_bypasses_invoke_and_preserves_target():
    from nemo_fabric import SteerReport

    native = MagicMock()
    result = dict(
        agent_name="demo",
        runtime_id="runtime-1",
        request_id="venue-1",
        invocation_id="invocation-1",
        reason_code=None,
        outcome="accepted",
    )
    native.steer_runtime.return_value = json.dumps(result)
    runtime = _runtime_wrapper(native)
    response = await runtime.steer(
        request_id="venue-1", message="Check Tuesday instead.", timeout_seconds=1
    )
    assert isinstance(response, SteerReport)
    assert response.to_mapping() == result
    native.invoke_runtime.assert_not_called()
    native.stop_runtime.assert_not_called()
    args = native.steer_runtime.call_args.args
    assert json.loads(args[2])["request_id"] == "venue-1"


@pytest.mark.parametrize("replace_during", ["serialization", "reply", "unconfirmed"])
async def test_steer_keeps_target_when_hermes_replaces_runtime(
    monkeypatch, replace_during
):
    from nemo_fabric import runtime as runtime_module

    native = MagicMock()
    runtime = _runtime_wrapper(native)
    expected_plan = runtime._plan.to_mapping()
    expected_handle = runtime.handle.to_mapping()
    replacement_plan = {**expected_plan, "base_dir": "./replacement"}
    replacement_handle = _runtime("runtime-2")

    def replace():
        runtime._adopt_plugin_runtime(replacement_plan, replacement_handle)

    if replace_during == "serialization":

        def serialize():
            replace()
            return expected_plan

        monkeypatch.setattr(runtime._plan, "to_mapping", serialize)

    def steer(plan_json, handle_json, *_):
        assert json.loads(plan_json) == expected_plan
        assert json.loads(handle_json) == expected_handle
        if replace_during != "serialization":
            replace()
        return json.dumps(
            dict(
                agent_name="demo",
                runtime_id="runtime-1",
                request_id="q",
                invocation_id="i",
                outcome="accepted",
                reason_code=None,
            )
        )

    if replace_during == "unconfirmed":

        async def drop_reply(dispatch, **_):
            dispatch()
            return None

        monkeypatch.setattr(runtime_module, "_call_control", drop_reply)

    native.steer_runtime.side_effect = steer
    report = await runtime.steer(request_id="q", message="Check Tuesday instead.")
    assert runtime.runtime_id == "runtime-2"
    assert report.runtime_id == "runtime-1"
    assert report.request_id == "q"
    if replace_during == "unconfirmed":
        assert report.reason_code == "control_unconfirmed"
    else:
        assert report.outcome == "accepted"


@pytest.mark.parametrize("owner", ["runtime-1", "runtime-2", None])
async def test_steer_routes_original_request_to_current_hermes_continuation(
    owner, monkeypatch
):
    from nemo_fabric import runtime as runtime_module

    native = MagicMock()
    runtime = _runtime_wrapper(native)
    handle = _runtime("runtime-2")
    handle["adapter_id"] = "nvidia.fabric.hermes"
    handle["session_ref"] = {
        "schema_version": "fabric.session_ref/v1alpha1",
        "adapter_id": "nvidia.fabric.hermes",
        "session_id": "session-1",
    }
    runtime._adopt_plugin_runtime(_plan(), handle)
    private_request_id = "continuation-id"
    assert runtime.runtime_id == "runtime-2"

    async def dispatch_after_publication(dispatch, **_):
        if owner is not None:
            runtime._plugin_logical_requests[("session-1", "q")] = {
                "runtime_id": owner,
                "request_id": private_request_id,
            }
        return dispatch()

    monkeypatch.setattr(runtime_module, "_call_control", dispatch_after_publication)
    expected = private_request_id if owner == "runtime-2" else "q"

    def steer(_plan_json, handle_json, request_json, _deadline):
        assert json.loads(handle_json)["runtime_id"] == "runtime-2"
        assert json.loads(request_json)["request_id"] == expected
        return json.dumps(
            dict(
                agent_name="demo",
                runtime_id="runtime-2",
                request_id=expected,
                invocation_id="i",
                outcome="applied",
                reason_code=None,
            )
        )

    native.steer_runtime.side_effect = steer
    report = await runtime.steer(request_id="q", message="Check Tuesday instead.")
    assert report.request_id == "q"
    assert report.runtime_id == "runtime-2"
    assert report.invocation_id == "i"
    assert report.outcome == "applied"


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
async def test_steer_rejects_invalid_deadline_before_native(timeout):
    from nemo_fabric import FabricConfigError

    native = MagicMock()
    runtime = _runtime_wrapper(native)
    with pytest.raises(FabricConfigError):
        await runtime.steer(
            request_id="venue-1",
            message="Check Tuesday instead.",
            timeout_seconds=timeout,
        )
    native.steer_runtime.assert_not_called()


def test_steer_report_rejects_unresolved_success():
    from nemo_fabric import SteerReport

    with pytest.raises(ValueError):
        SteerReport.from_mapping(
            dict(
                agent_name="demo",
                runtime_id="r",
                request_id="q",
                invocation_id=None,
                reason_code=None,
                outcome="accepted",
            )
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"invocation_id": ""},
        {"reason_code": "private error details"},
        {"unexpected": True},
        {"invocation_id": None},
    ],
)
def test_steer_schema_and_python_report_reject_invalid_evidence(repo_root, changes):
    from jsonschema import Draft202012Validator
    from nemo_fabric import SteerReport

    value = dict(
        agent_name="demo",
        runtime_id="r",
        request_id="q",
        invocation_id="i",
        reason_code=None,
        outcome="accepted",
    )
    value.update(changes)
    schema = json.loads(
        (repo_root / "schemas/sdk/steer-report.schema.json").read_text()
    )
    assert not Draft202012Validator(schema).is_valid(value)
    with pytest.raises(ValueError):
        SteerReport.from_mapping(value)


def test_steer_command_accepts_message_starting_with_dashes():
    command = cli.parse_command(
        [
            "steer",
            "--agent",
            "demo",
            "--runtime-id",
            "runtime-1",
            "--request-id",
            "venue-1",
            "--message",
            "--verbose is required.",
        ]
    )
    assert command["message"] == "--verbose is required."
    protocol.validate_request(command)


async def test_steer_bypasses_saturated_default_executor(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from nemo_fabric import runtime as runtime_module

    native = MagicMock()
    runtime = _runtime_wrapper(native)
    loop = asyncio.get_running_loop()
    previous = loop._default_executor
    executor = ThreadPoolExecutor(max_workers=1)
    entered, dispatched = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    monkeypatch.setattr(
        runtime_module,
        "time",
        SimpleNamespace(monotonic=lambda: 100.0, time=lambda: 1000.0),
    )

    def occupy():
        loop.call_soon_threadsafe(entered.set)
        release.wait()

    def steer(*args):
        loop.call_soon_threadsafe(dispatched.set)
        return json.dumps(
            dict(
                agent_name="demo",
                runtime_id="runtime-1",
                request_id="q",
                invocation_id="i",
                reason_code=None,
                outcome="accepted",
            )
        )

    native.steer_runtime.side_effect = steer
    loop.set_default_executor(executor)
    occupied = loop.run_in_executor(None, occupy)
    task = None
    try:
        async with asyncio.timeout(5):
            await entered.wait()
            task = asyncio.create_task(
                runtime.steer(request_id="q", message="Tuesday", timeout_seconds=5.0)
            )
            await dispatched.wait()
            assert not occupied.done(), "the default executor must remain occupied"
            assert (await task).outcome == "accepted"
    finally:
        release.set()
        try:
            await asyncio.gather(
                occupied, *([task] if task else []), return_exceptions=True
            )
        finally:
            loop._default_executor = previous
            executor.shutdown()


async def test_steer_does_not_dispatch_after_local_deadline(monkeypatch):
    from nemo_fabric import runtime as runtime_module

    native = MagicMock()
    runtime = _runtime_wrapper(native)

    async def delayed_dispatch(func, **kwargs):
        await asyncio.sleep(0.03)
        return func()

    monkeypatch.setattr(runtime_module, "_call_control", delayed_dispatch)
    report = await runtime.steer(
        request_id="q", message="Tuesday", timeout_seconds=0.01
    )
    assert report.outcome == "unknown"
    native.steer_runtime.assert_not_called()


def test_steer_command_accepts_private_stdin_payload(monkeypatch):
    from io import TextIOWrapper, BytesIO

    monkeypatch.setattr(
        "sys.stdin", TextIOWrapper(BytesIO(b'{"message":"private correction"}'))
    )
    command = cli.parse_command(
        [
            "steer",
            "--agent",
            "demo",
            "--runtime-id",
            "r",
            "--request-id",
            "q",
            "--request",
            "-",
        ]
    )
    assert command["message"] == "private correction"
    protocol.validate_request(command)


@pytest.mark.parametrize(
    "request_id, valid",
    [
        (" ", False),
        ("\x1c", True),
        ("\x85", False),
        ("\x00", False),
        ("a\x00b", False),
        ("界", True),
        ("界" * 1024, True),
        pytest.param("界" * 1025, True, id="long-unicode"),
        pytest.param("q" * 131073, True, id="long-ascii"),
    ],
)
def test_steer_request_schema_matches_identifier_validation(request_id, valid):
    import jsonschema
    from pathlib import Path

    schema = json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "schemas/sdk/steer-request.schema.json"
        ).read_text()
    )
    request = {"request_id": request_id, "timeout_seconds": 3.0, "message": "Tuesday"}
    if valid:
        jsonschema.validate(request, schema)
        from nemo_fabric.steer import SteerRequest

        assert SteerRequest(**request).request_id == request_id
    else:
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(request, schema)
        from pydantic import ValidationError
        from nemo_fabric.steer import SteerRequest

        with pytest.raises(ValidationError):
            SteerRequest(**request)


@pytest.mark.parametrize("flag_id", [None, "different"])
def test_steer_command_accepts_original_id_in_stdin(monkeypatch, flag_id):
    from io import TextIOWrapper, BytesIO
    from nemo_fabric.runtime_server.protocol import ProtocolError

    request_id = "q" * 131073
    payload = {"request_id": request_id, "message": "Tuesday"}
    monkeypatch.setattr(
        "sys.stdin", TextIOWrapper(BytesIO(json.dumps(payload).encode()))
    )
    arguments = ["steer", "--agent", "demo", "--runtime-id", "r", "--request", "-"]
    if flag_id is not None:
        with pytest.raises(ProtocolError):
            cli.parse_command(arguments + ["--request-id", flag_id])
    else:
        command = cli.parse_command(arguments)
        protocol.validate_request(command)
        assert command["request_id"] == request_id


async def test_steer_sdk_sends_absolute_expiry_across_native_handoff(monkeypatch):
    from types import SimpleNamespace
    from nemo_fabric import runtime as runtime_module

    clock = SimpleNamespace(now=100.0)
    native = MagicMock()
    native.steer_runtime.return_value = json.dumps(
        dict(
            agent_name="demo",
            runtime_id="runtime-1",
            request_id="q",
            invocation_id="i",
            outcome="accepted",
            reason_code=None,
        )
    )
    runtime = _runtime_wrapper(native)
    monkeypatch.setattr(
        runtime_module,
        "time",
        SimpleNamespace(
            monotonic=lambda: clock.now,
            time=lambda: 1000.0 + clock.now,
        ),
    )
    original = runtime._plan.to_mapping

    def paused_serialization():
        clock.now = 102.0
        return original()

    monkeypatch.setattr(runtime._plan, "to_mapping", paused_serialization)
    await runtime.steer(request_id="q", message="Tuesday", timeout_seconds=1.0)
    assert native.steer_runtime.call_args.args[3] == 1101000


def test_steer_public_return_type_resolves():
    from typing import get_type_hints
    from nemo_fabric import Runtime, SteerReport

    assert get_type_hints(Runtime.steer)["return"] is SteerReport


@pytest.mark.parametrize(
    "message,valid",
    [
        (" ", False),
        ("\t\n", False),
        ("\u2003", False),
        ("\x1c", False),
        ("\x85", False),
        (" Tuesday ", True),
    ],
)
def test_steer_message_schema_and_sdk_agree(repo_root, message, valid):
    from jsonschema import Draft202012Validator
    from nemo_fabric.steer import SteerRequest

    request = dict(request_id="q", message=message, timeout_seconds=3.0)
    schema = json.loads(
        (repo_root / "schemas/sdk/steer-request.schema.json").read_text()
    )
    assert Draft202012Validator(schema).is_valid(request) is valid
    if valid:
        assert SteerRequest(**request).message == message
    else:
        with pytest.raises(ValueError):
            SteerRequest(**request)


@pytest.mark.parametrize("message", [" ", "\t\n", "\u2003", "\x1c", "\x85"])
async def test_steer_rejects_blank_message_before_native(message):
    from nemo_fabric import FabricConfigError

    native = MagicMock()
    runtime = _runtime_wrapper(native)
    with pytest.raises(FabricConfigError):
        await runtime.steer(request_id="q", message=message)
    native.steer_runtime.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
def test_steering_is_a_typed_runtime_capability(enabled):
    from nemo_fabric.types import RuntimeCapabilities

    capabilities = RuntimeCapabilities.from_mapping({"steering": enabled})
    assert capabilities.steering is enabled
    assert capabilities.to_mapping()["steering"] is enabled


def test_hermes_descriptor_advertises_typed_steering():
    from nemo_fabric import Fabric, FabricConfig, HarnessConfig, MetadataConfig

    plan = Fabric().plan(
        FabricConfig(
            metadata=MetadataConfig(name="steer"),
            harness=HarnessConfig(adapter_id="nvidia.fabric.hermes"),
        )
    )
    assert plan.capabilities.steering is True
    assert "steering" not in plan.capabilities.metadata


async def test_steer_sdk_deadline_does_not_join_blocked_native_worker(monkeypatch):
    import threading
    from types import SimpleNamespace
    from nemo_fabric import runtime as runtime_module

    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    native = MagicMock()

    def blocked(*args):
        entered.set()
        try:
            assert release.wait(10)
            raise RuntimeError("TEST_ONLY_PRIVATE_LATE_FAILURE")
        finally:
            finished.set()

    async def expire_after_dispatch(futures, *, timeout):
        async with asyncio.timeout(5):
            while not entered.is_set():
                await asyncio.sleep(0.001)
        return set(), set(futures)

    controlled_asyncio = SimpleNamespace(**vars(asyncio))
    controlled_asyncio.wait = expire_after_dispatch
    monkeypatch.setattr(runtime_module, "asyncio", controlled_asyncio)
    native.steer_runtime.side_effect = blocked
    runtime = _runtime_wrapper(native)
    task = asyncio.create_task(
        runtime.steer(request_id="q", timeout_seconds=5, message="Tuesday")
    )
    try:
        report = await asyncio.wait_for(task, 5)
        assert entered.is_set()
        assert report.outcome == "unknown"
        assert report.reason_code == "control_unconfirmed"
        assert report.request_id == "q"
        assert not finished.is_set()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        assert await asyncio.to_thread(finished.wait, 5)


def test_steer_schema_rejects_long_nul_id_without_backtracking(repo_root):
    import subprocess, sys

    script = "import json,re,sys; s=json.load(open(sys.argv[1])); assert re.search(s['properties']['request_id']['pattern'], 'q'*150000+'\\0') is None"
    subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(repo_root / "schemas/sdk/steer-request.schema.json"),
        ],
        check=True,
        timeout=5,
    )
