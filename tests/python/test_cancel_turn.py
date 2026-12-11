# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public cancel operations keep the selected invocation's identity."""

import asyncio
import json
from unittest.mock import MagicMock

import pytest
from test_runtime import _runtime_wrapper
from nemo_fabric.runtime_server import cli, protocol


def test_cancel_command_targets_original_request():
    command = cli.parse_command(
        [
            "cancel",
            "--agent",
            "demo",
            "--runtime-id",
            "runtime-1",
            "--request-id",
            "venue-1",
            "--timeout-seconds",
            "1",
        ]
    )
    assert command["request_id"] == "venue-1"
    assert command["runtime_id"] == "runtime-1"
    assert command["timeout_seconds"] == 1
    protocol.validate_request(command)


async def test_cancel_sdk_bypasses_invoke_and_preserves_target():
    from nemo_fabric import CancelReport

    native = MagicMock()
    result = dict(
        agent_name="demo",
        runtime_id="runtime-1",
        request_id="venue-1",
        invocation_id="invocation-1",
        reason_code=None,
        outcome="cancelled",
        session_readiness="ready",
        tool_effects="unknown",
    )
    native.cancel_runtime.return_value = json.dumps(result)
    runtime = _runtime_wrapper(native)
    response = await runtime.cancel(request_id="venue-1", timeout_seconds=1)
    assert isinstance(response, CancelReport)
    assert response.to_mapping() == result
    native.invoke_runtime.assert_not_called()
    native.stop_runtime.assert_not_called()
    args = native.cancel_runtime.call_args.args
    assert json.loads(args[2])["request_id"] == "venue-1"


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
async def test_cancel_rejects_invalid_deadline_before_native(timeout):
    from nemo_fabric import FabricConfigError

    native = MagicMock()
    runtime = _runtime_wrapper(native)
    with pytest.raises(FabricConfigError):
        await runtime.cancel(request_id="venue-1", timeout_seconds=timeout)
    native.cancel_runtime.assert_not_called()


def test_cancel_report_rejects_unresolved_success():
    from nemo_fabric import CancelReport

    with pytest.raises(ValueError):
        CancelReport.from_mapping(
            dict(
                agent_name="demo",
                runtime_id="r",
                request_id="q",
                invocation_id=None,
                reason_code=None,
                outcome="cancelled",
                session_readiness="ready",
                tool_effects="unknown",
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
def test_cancel_schema_and_python_report_reject_invalid_evidence(repo_root, changes):
    from jsonschema import Draft202012Validator
    from nemo_fabric import CancelReport

    value = dict(
        agent_name="demo",
        runtime_id="r",
        request_id="q",
        invocation_id="i",
        reason_code=None,
        outcome="cancelled",
        session_readiness="ready",
        tool_effects="unknown",
    )
    value.update(changes)
    schema = json.loads(
        (repo_root / "schemas/sdk/cancel-report.schema.json").read_text()
    )
    assert not Draft202012Validator(schema).is_valid(value)
    with pytest.raises(ValueError):
        CancelReport.from_mapping(value)


async def test_cancel_bypasses_saturated_default_executor():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    native = MagicMock()
    native.cancel_runtime.return_value = json.dumps(
        dict(
            agent_name="demo",
            runtime_id="runtime-1",
            request_id="q",
            invocation_id="i",
            reason_code=None,
            outcome="cancelled",
            session_readiness="ready",
            tool_effects="unknown",
        )
    )
    runtime = _runtime_wrapper(native)
    loop = asyncio.get_running_loop()
    previous = loop._default_executor
    executor = ThreadPoolExecutor(max_workers=1)
    entered, release = threading.Event(), threading.Event()

    def occupy():
        entered.set()
        release.wait(5)

    loop.set_default_executor(executor)
    occupied = loop.run_in_executor(None, occupy)
    while not entered.is_set():
        await asyncio.sleep(0.001)
    task = asyncio.create_task(runtime.cancel(request_id="q", timeout_seconds=3))
    try:
        result = await asyncio.wait_for(asyncio.shield(task), 2)
        assert not release.is_set(), "canceling must bypass the shared executor"
        assert result.outcome == "cancelled"
    finally:
        release.set()
        try:
            await asyncio.gather(occupied, task, return_exceptions=True)
        finally:
            loop._default_executor = previous
            executor.shutdown()


async def test_cancel_does_not_dispatch_after_local_deadline(monkeypatch):
    from nemo_fabric import runtime as runtime_module

    native = MagicMock()
    runtime = _runtime_wrapper(native)

    async def delayed_dispatch(func, **kwargs):
        await asyncio.sleep(0.03)
        return func()

    monkeypatch.setattr(runtime_module, "_call_control", delayed_dispatch)
    report = await runtime.cancel(request_id="q", timeout_seconds=0.01)
    assert report.outcome == "unknown"
    native.cancel_runtime.assert_not_called()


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
def test_cancel_request_schema_matches_identifier_validation(request_id, valid):
    import jsonschema
    from pathlib import Path

    schema = json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "schemas/sdk/cancel-request.schema.json"
        ).read_text()
    )
    request = {"request_id": request_id, "timeout_seconds": 3.0}
    if valid:
        jsonschema.validate(request, schema)
        from nemo_fabric.cancel import CancelRequest

        assert CancelRequest(**request).request_id == request_id
    else:
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(request, schema)
        from pydantic import ValidationError
        from nemo_fabric.cancel import CancelRequest

        with pytest.raises(ValidationError):
            CancelRequest(**request)


@pytest.mark.parametrize("flag_id", [None, "different"])
def test_cancel_command_accepts_original_id_in_stdin(monkeypatch, flag_id):
    from io import TextIOWrapper, BytesIO
    from nemo_fabric.runtime_server.protocol import ProtocolError

    request_id = "q" * 131073
    payload = {"request_id": request_id}
    monkeypatch.setattr(
        "sys.stdin", TextIOWrapper(BytesIO(json.dumps(payload).encode()))
    )
    arguments = ["cancel", "--agent", "demo", "--runtime-id", "r", "--request", "-"]
    if flag_id is not None:
        with pytest.raises(ProtocolError):
            cli.parse_command(arguments + ["--request-id", flag_id])
    else:
        command = cli.parse_command(arguments)
        protocol.validate_request(command)
        assert command["request_id"] == request_id


async def test_cancel_preserves_absolute_deadline_through_serialization(monkeypatch):
    from nemo_fabric import runtime as runtime_module
    from types import SimpleNamespace

    clock = [100.0]
    monkeypatch.setattr(
        runtime_module,
        "time",
        SimpleNamespace(
            monotonic=lambda: clock[0], time=lambda: 1000.0 + clock[0] - 100.0
        ),
    )
    native = MagicMock()
    native.cancel_runtime.return_value = json.dumps(
        dict(
            agent_name="demo",
            runtime_id="runtime-1",
            request_id="q",
            invocation_id=None,
            outcome="unknown",
            reason_code="control_timeout",
            session_readiness="unknown",
            tool_effects="unknown",
        )
    )
    runtime = _runtime_wrapper(native)
    original = runtime._plan.to_mapping

    def delayed_serialization():
        clock[0] += 0.2
        return original()

    monkeypatch.setattr(runtime._plan, "to_mapping", delayed_serialization)
    await runtime.cancel(request_id="q", timeout_seconds=1)
    args = native.cancel_runtime.call_args.args
    assert len(args) == 4
    assert 1000999 <= args[3] <= 1001000


async def test_cancel_sdk_deadline_does_not_join_blocked_native_worker(monkeypatch):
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
    native.cancel_runtime.side_effect = blocked
    runtime = _runtime_wrapper(native)
    task = asyncio.create_task(runtime.cancel(request_id="q", timeout_seconds=5))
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


def test_cancel_public_return_type_resolves():
    from typing import get_type_hints
    from nemo_fabric import Runtime, CancelReport

    assert get_type_hints(Runtime.cancel)["return"] is CancelReport


def test_cancel_schema_rejects_long_nul_id_without_backtracking(repo_root):
    import subprocess, sys

    script = "import json,re,sys; s=json.load(open(sys.argv[1])); assert re.search(s['properties']['request_id']['pattern'], 'q'*150000+'\\0') is None"
    subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(repo_root / "schemas/sdk/cancel-request.schema.json"),
        ],
        check=True,
        timeout=5,
    )
