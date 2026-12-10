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
        changed=False,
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
