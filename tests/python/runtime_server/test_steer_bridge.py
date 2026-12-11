# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from unittest.mock import AsyncMock

import pytest
from nemo_fabric import SteerReport
from nemo_fabric.runtime_server import transport


@pytest.mark.parametrize("outcome", ["accepted", "applied"])
async def test_steer_bridge_does_not_wait_for_invocation_lock(
    host, host_request, mock_runtime, outcome
):
    await host.handle(host_request("start"))
    report = SteerReport.from_mapping(
        dict(
            agent_name="researcher",
            runtime_id="runtime-1",
            request_id="q",
            invocation_id="i",
            reason_code=None,
            outcome=outcome,
        )
    )
    mock_runtime._steer = AsyncMock(return_value=report)
    async with host.runtimes["runtime-1"].lock:
        response = await asyncio.wait_for(
            host.handle(
                host_request(
                    "steer", runtime_id="runtime-1", request_id="q", message="Tuesday"
                )
            ),
            0.5,
        )
    assert response["status"] == "succeeded"
    assert response["result"] == report.to_mapping()
    mock_runtime.invoke.assert_not_awaited()
    mock_runtime.stop.assert_not_awaited()


@pytest.mark.skipif(transport.fcntl is None, reason="Unix socket transport")
async def test_steer_deadline_includes_socket_connection(monkeypatch, socket_path):
    async def connect(*args, **kwargs):
        await asyncio.sleep(0.2)
        raise AssertionError("connection should have timed out")

    monkeypatch.setattr(asyncio, "open_unix_connection", connect)
    response = await transport.client(
        dict(
            interface_version=2,
            operation="steer",
            agent="demo",
            runtime_id="r",
            request_id="q",
            timeout_seconds=0.01,
            message="Tuesday",
        ),
        socket_path=socket_path,
    )
    assert response["status"] == "failed"
    assert response["error"]["effects"] == "none"


async def test_steer_failure_after_dispatch_keeps_effects_uncertain(
    host, host_request, mock_runtime
):
    from nemo_fabric.errors import FabricRuntimeError

    await host.handle(host_request("start"))
    mock_runtime._steer = AsyncMock(
        side_effect=FabricRuntimeError(
            "TEST_ONLY_PRIVATE", stage="steer", code="steer_failed"
        )
    )
    response = await host.handle(
        host_request("steer", runtime_id="runtime-1", request_id="q", message="Tuesday")
    )
    assert response["error"]["effects"] == "unknown"
    assert response["changed"] is None
    assert "TEST_ONLY_PRIVATE" not in str(response)


async def test_steer_bridge_rejects_new_control_during_shutdown(
    host, host_request, mock_runtime
):
    await host.handle(host_request("start"))
    mock_runtime._steer = AsyncMock()
    host.shutting_down = True
    async with host.runtimes["runtime-1"].lock:
        response = await asyncio.wait_for(
            host.handle(
                host_request(
                    "steer", runtime_id="runtime-1", request_id="q", message="Tuesday"
                )
            ),
            0.5,
        )
    assert response["status"] == "failed"
    assert response["error"]["code"] == "host_stopping"
    assert response["error"]["effects"] == "none"
    mock_runtime._steer.assert_not_awaited()
    mock_runtime.stop.assert_not_awaited()


async def test_steer_bridge_rejects_control_expired_before_receipt(
    host, host_request, mock_runtime
):
    import time

    await host.handle(host_request("start"))
    mock_runtime._steer = AsyncMock()
    response = await host.handle(
        host_request(
            "steer",
            runtime_id="runtime-1",
            request_id="q",
            timeout_seconds=3.0,
            deadline_monotonic=time.monotonic() - 1,
            message="Tuesday",
        )
    )
    assert response["status"] == "failed"
    assert response["error"]["code"] == "steer_failed"
    assert response["error"]["effects"] == "none"
    mock_runtime._steer.assert_not_awaited()


@pytest.mark.skipif(transport.fcntl is None, reason="Unix socket transport")
async def test_steer_bridge_preserves_expiry_when_server_reads_late(
    host, host_request, mock_runtime, socket_path
):
    import json

    await host.handle(host_request("start"))
    mock_runtime._steer = AsyncMock()
    finished = asyncio.Event()
    received = []

    async def handle(reader, writer):
        try:
            request = json.loads(await reader.readline())
            await asyncio.sleep(0.1)
            received.append(await host.handle(request))
        finally:
            writer.close()
            await writer.wait_closed()
            finished.set()

    server = await asyncio.start_unix_server(handle, path=socket_path)
    try:
        response = await transport.client(
            host_request(
                "steer",
                runtime_id="runtime-1",
                request_id="q",
                timeout_seconds=0.05,
                message="Tuesday",
            ),
            socket_path=socket_path,
        )
        await asyncio.wait_for(finished.wait(), 2)
        assert response["status"] == "failed"
        assert received[0]["error"]["code"] == "steer_failed"
        assert received[0]["error"]["effects"] == "none"
        mock_runtime._steer.assert_not_awaited()
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.parametrize(
    "deadline",
    [True, -1, float("nan"), float("inf"), pytest.param(10**400, id="huge-integer")],
)
async def test_steer_bridge_rejects_invalid_expiry(
    host, host_request, mock_runtime, deadline
):
    await host.handle(host_request("start"))
    mock_runtime._steer = AsyncMock()
    response = await host.handle(
        host_request(
            "steer",
            runtime_id="runtime-1",
            request_id="q",
            deadline_monotonic=deadline,
            message="Tuesday",
        )
    )
    assert response["error"]["code"] == "invalid_request"
    mock_runtime._steer.assert_not_awaited()


async def test_steer_bridge_preserves_deadline_during_native_lookup(
    host, host_request, monkeypatch
):
    import json
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from test_runtime import _runtime_wrapper
    from nemo_fabric import runtime as runtime_module
    from nemo_fabric.runtime_server import state as state_module

    await host.handle(host_request("start"))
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
    host.runtimes["runtime-1"].runtime = runtime
    monkeypatch.setattr(
        state_module, "time", SimpleNamespace(monotonic=lambda: clock.now)
    )
    monkeypatch.setattr(
        runtime_module,
        "time",
        SimpleNamespace(monotonic=lambda: clock.now, time=lambda: 1000.0 + clock.now),
    )

    def require_native(operation):
        clock.now = 102.0
        return native

    monkeypatch.setattr(runtime._client, "_require_native_module", require_native)
    response = await host.handle(
        host_request(
            "steer",
            runtime_id="runtime-1",
            request_id="q",
            message="Tuesday",
            timeout_seconds=3.0,
            deadline_monotonic=101.0,
        )
    )
    assert response["result"]["outcome"] == "unknown"
    assert response["result"]["reason_code"] == "control_timeout"
    native.steer_runtime.assert_not_called()


@pytest.mark.skipif(transport.fcntl is None, reason="Unix socket transport")
async def test_steer_expired_before_connect_has_no_effects(monkeypatch, socket_path):
    import time

    connect = AsyncMock()
    monkeypatch.setattr(asyncio, "open_unix_connection", connect)
    response = await transport.client(
        dict(
            interface_version=2,
            operation="steer",
            agent="demo",
            runtime_id="r",
            request_id="q",
            timeout_seconds=1,
            deadline_monotonic=time.monotonic() - 1,
            message="Tuesday",
        ),
        socket_path=socket_path,
    )
    assert response["error"]["code"] == "control_timeout"
    assert response["error"]["effects"] == "none"
    connect.assert_not_awaited()


@pytest.mark.skipif(transport.fcntl is None, reason="Unix socket transport")
async def test_steer_decode_cannot_confirm_after_deadline(monkeypatch, socket_path):
    import json
    import time
    from nemo_fabric.runtime_server import protocol

    response = protocol.envelope(
        "steer",
        dict(
            agent_name="demo",
            runtime_id="r",
            request_id="q",
            invocation_id="i",
            outcome="accepted",
            reason_code=None,
        ),
        changed=None,
    )

    async def handle(reader, writer):
        try:
            await reader.readline()
            writer.write(json.dumps(response).encode() + b"\n")
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    validate = transport.validate_response

    def slow_validate(*args, **kwargs):
        result = validate(*args, **kwargs)
        time.sleep(0.15)
        return result

    server = await asyncio.start_unix_server(handle, path=socket_path)
    try:
        monkeypatch.setattr(transport, "validate_response", slow_validate)
        result = await transport.client(
            dict(
                interface_version=2,
                operation="steer",
                agent="demo",
                runtime_id="r",
                request_id="q",
                timeout_seconds=0.1,
                message="Tuesday",
            ),
            socket_path=socket_path,
        )
        assert result["status"] == "failed"
        assert result["error"]["code"] == "control_timeout"
        assert result["error"]["effects"] == "unknown"
    finally:
        server.close()
        await server.wait_closed()


def test_steer_frame_preserves_admitted_request_id_capacity():
    import json
    from nemo_fabric.runtime_server import protocol, cli
    import time

    invoke = dict(
        interface_version=2,
        operation="invoke",
        agent="demo",
        runtime_id="r",
        request={"request_id": "q", "input": "x"},
    )
    length = protocol.REQUEST_LIMIT - len(protocol.encode_request(invoke))
    request_id = "q" * length
    invoke["request"]["request_id"] = request_id
    assert len(protocol.encode_request(invoke)) <= protocol.REQUEST_LIMIT
    control = dict(
        interface_version=2,
        operation="steer",
        agent="demo",
        runtime_id="r",
        request_id=request_id,
        timeout_seconds=3.0,
        deadline_monotonic=time.monotonic() + 3,
        message="\x01" * 2048,
    )
    encoded = protocol.encode_request(control)
    assert len(encoded) > protocol.REQUEST_LIMIT
    assert json.loads(encoded)["request_id"] == request_id


@pytest.mark.skipif(transport.fcntl is None, reason="Unix socket transport")
async def test_steer_timeout_aborts_buffered_transport(monkeypatch):
    from unittest.mock import MagicMock

    reader = MagicMock(spec=asyncio.StreamReader)
    writer = MagicMock(spec=asyncio.StreamWriter)
    writer.drain = AsyncMock(side_effect=TimeoutError)
    writer.wait_closed = AsyncMock()
    monkeypatch.setattr(
        asyncio, "open_unix_connection", AsyncMock(return_value=(reader, writer))
    )
    response = await transport.client(
        dict(
            interface_version=2,
            operation="steer",
            agent="demo",
            runtime_id="r",
            request_id="q",
            timeout_seconds=1,
            message="Tuesday",
        )
    )
    assert response["error"]["code"] == "control_timeout"
    writer.transport.abort.assert_called_once()
    writer.wait_closed.assert_not_awaited()


@pytest.mark.parametrize("operation", ["invoke", "steer"])
async def test_request_reader_preserves_per_operation_limit(operation):
    import json
    from nemo_fabric.runtime_server import protocol

    request = dict(
        interface_version=2,
        operation=operation,
        agent="demo",
        runtime_id="r",
        request_id="q",
    )
    encoded = json.dumps(request).encode() + b" " * protocol.REQUEST_LIMIT + b"\n"
    reader = asyncio.StreamReader(limit=protocol.REQUEST_LIMIT + 16384)
    reader.feed_data(encoded)
    reader.feed_eof()
    if operation == "invoke":
        with pytest.raises(protocol.ProtocolError):
            await transport.read_message(
                reader, protocol.REQUEST_LIMIT + 16384, request=True
            )
    else:
        assert (
            await transport.read_message(
                reader, protocol.REQUEST_LIMIT + 16384, request=True
            )
            == request
        )


def test_steer_cli_preserves_large_control_input(tmp_path):
    import json
    from nemo_fabric.runtime_server import cli, protocol

    payload = {
        "request_id": "q" * (protocol.REQUEST_LIMIT - 180),
        "message": "\x01" * 2048,
    }
    path = tmp_path / "control.json"
    path.write_text(json.dumps(payload))
    request = cli.parse_command(
        ["steer", "--agent", "demo", "--runtime-id", "r", "--request", str(path)]
    )
    assert request["request_id"] == payload["request_id"]
    assert protocol.encode_request(request)


@pytest.mark.skipif(transport.fcntl is None, reason="Unix socket transport")
async def test_steer_large_id_crosses_actual_bridge(
    host, host_request, mock_runtime, socket_path
):
    request_id = "q" * (512 * 1024 - 180)
    report = SteerReport.from_mapping(
        dict(
            agent_name="researcher",
            runtime_id="runtime-1",
            request_id=request_id,
            invocation_id="i",
            reason_code=None,
            outcome="applied",
        )
    )
    await host.handle(host_request("start"))
    mock_runtime._steer = AsyncMock(return_value=report)
    ready, stop = asyncio.Event(), asyncio.Event()
    server = asyncio.create_task(
        transport.serve(
            host, socket_path=socket_path, ready_event=ready, stop_event=stop
        )
    )
    try:
        await asyncio.wait_for(ready.wait(), 5)
        response = await transport.client(
            host_request(
                "steer",
                runtime_id="runtime-1",
                request_id=request_id,
                timeout_seconds=3,
                message="\x01" * 2048,
            ),
            socket_path=socket_path,
        )
        assert response["status"] == "succeeded"
        assert response["result"]["request_id"] == request_id
    finally:
        stop.set()
        await asyncio.wait_for(server, 5)


@pytest.mark.parametrize("changed", [True, False])
def test_steer_response_rejects_change_marker(changed):
    from nemo_fabric.runtime_server import protocol

    report = dict(
        agent_name="a",
        runtime_id="r",
        request_id="q",
        invocation_id="i",
        outcome="applied",
        reason_code=None,
    )
    response = protocol.envelope("steer", report, changed=changed)
    with pytest.raises(protocol.ProtocolError):
        protocol.validate_response(response, "steer")


def test_failed_control_response_rejects_unverified_result():
    from nemo_fabric.runtime_server import protocol

    response = protocol.envelope(
        "steer", {"runtime_id": "other"}, error=protocol.ProtocolError("steer_failed")
    )
    with pytest.raises(protocol.ProtocolError):
        protocol.validate_response(response, "steer")
