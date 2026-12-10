# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from unittest.mock import AsyncMock

import pytest
from nemo_fabric import CancelReport
from nemo_fabric.runtime_server import transport


async def test_cancel_bridge_does_not_wait_for_invocation_lock(
    host, host_request, mock_runtime
):
    await host.handle(host_request("start"))
    report = CancelReport.from_mapping(
        dict(
            agent_name="researcher",
            runtime_id="runtime-1",
            request_id="q",
            invocation_id="i",
            reason_code=None,
            outcome="cancelled",
            session_readiness="ready",
            tool_effects="unknown",
        )
    )
    mock_runtime._cancel = AsyncMock(return_value=report)
    async with host.runtimes["runtime-1"].lock:
        response = await asyncio.wait_for(
            host.handle(host_request("cancel", runtime_id="runtime-1", request_id="q")),
            0.5,
        )
    assert response["status"] == "succeeded"
    assert response["result"] == report.to_mapping()
    mock_runtime.invoke.assert_not_awaited()
    mock_runtime.stop.assert_not_awaited()


@pytest.mark.skipif(transport.fcntl is None, reason="Unix socket transport")
async def test_cancel_deadline_includes_socket_connection(monkeypatch, socket_path):
    entered, cancelled = asyncio.Event(), asyncio.Event()

    async def connect(*args, **kwargs):
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(asyncio, "open_unix_connection", connect)
    response = await transport.client(
        dict(
            interface_version=2,
            operation="cancel",
            agent="demo",
            runtime_id="r",
            request_id="q",
            timeout_seconds=0.01,
        ),
        socket_path=socket_path,
    )
    assert response["status"] == "failed"
    assert response["error"]["effects"] == "none"
    assert entered.is_set()
    assert cancelled.is_set()


async def test_cancel_failure_after_dispatch_keeps_effects_uncertain(
    host, host_request, mock_runtime
):
    from nemo_fabric.errors import FabricRuntimeError

    await host.handle(host_request("start"))
    mock_runtime._cancel = AsyncMock(
        side_effect=FabricRuntimeError(
            "TEST_ONLY_PRIVATE", stage="cancel", code="cancel_failed"
        )
    )
    response = await host.handle(
        host_request("cancel", runtime_id="runtime-1", request_id="q")
    )
    assert response["error"]["effects"] == "unknown"
    assert response["changed"] is None
    assert "TEST_ONLY_PRIVATE" not in str(response)


async def test_cancel_bridge_rejects_new_control_during_shutdown(
    host, host_request, mock_runtime
):
    await host.handle(host_request("start"))
    mock_runtime._cancel = AsyncMock()
    host.shutting_down = True
    async with host.runtimes["runtime-1"].lock:
        response = await asyncio.wait_for(
            host.handle(host_request("cancel", runtime_id="runtime-1", request_id="q")),
            0.5,
        )
    assert response["status"] == "failed"
    assert response["error"]["code"] == "host_stopping"
    assert response["error"]["effects"] == "none"
    mock_runtime._cancel.assert_not_awaited()
    mock_runtime.stop.assert_not_awaited()


async def test_cancel_bridge_rejects_control_expired_before_receipt(
    host, host_request, mock_runtime
):
    import time

    await host.handle(host_request("start"))
    mock_runtime._cancel = AsyncMock()
    response = await host.handle(
        host_request(
            "cancel",
            runtime_id="runtime-1",
            request_id="q",
            timeout_seconds=3.0,
            deadline_monotonic=time.monotonic() - 1,
        )
    )
    assert response["status"] == "failed"
    assert response["error"]["code"] == "cancel_failed"
    assert response["error"]["effects"] == "none"
    mock_runtime._cancel.assert_not_awaited()


@pytest.mark.skipif(transport.fcntl is None, reason="Unix socket transport")
async def test_cancel_bridge_preserves_expiry_when_server_reads_late(
    host, host_request, mock_runtime, socket_path
):
    import json

    await host.handle(host_request("start"))
    mock_runtime._cancel = AsyncMock()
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
                "cancel", runtime_id="runtime-1", request_id="q", timeout_seconds=0.05
            ),
            socket_path=socket_path,
        )
        await asyncio.wait_for(finished.wait(), 2)
        assert response["status"] == "failed"
        assert received[0]["error"]["code"] == "cancel_failed"
        assert received[0]["error"]["effects"] == "none"
        mock_runtime._cancel.assert_not_awaited()
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.parametrize(
    "deadline",
    [True, -1, float("nan"), float("inf"), pytest.param(10**400, id="huge-integer")],
)
async def test_cancel_bridge_rejects_invalid_expiry(
    host, host_request, mock_runtime, deadline
):
    await host.handle(host_request("start"))
    mock_runtime._cancel = AsyncMock()
    response = await host.handle(
        host_request(
            "cancel",
            runtime_id="runtime-1",
            request_id="q",
            deadline_monotonic=deadline,
        )
    )
    assert response["error"]["code"] == "invalid_request"
    mock_runtime._cancel.assert_not_awaited()


@pytest.mark.skipif(transport.fcntl is None, reason="Unix socket transport")
async def test_cancel_expired_before_connect_has_no_effects(monkeypatch, socket_path):
    import time

    connect = AsyncMock()
    monkeypatch.setattr(asyncio, "open_unix_connection", connect)
    response = await transport.client(
        dict(
            interface_version=2,
            operation="cancel",
            agent="demo",
            runtime_id="r",
            request_id="q",
            timeout_seconds=1,
            deadline_monotonic=time.monotonic() - 1,
        ),
        socket_path=socket_path,
    )
    assert response["error"]["code"] == "control_timeout"
    assert response["error"]["effects"] == "none"
    connect.assert_not_awaited()


@pytest.mark.skipif(transport.fcntl is None, reason="Unix socket transport")
async def test_cancel_decode_cannot_confirm_after_deadline(monkeypatch, socket_path):
    import json
    import time
    from nemo_fabric.runtime_server import protocol

    response = protocol.envelope(
        "cancel",
        dict(
            agent_name="demo",
            runtime_id="r",
            request_id="q",
            invocation_id="i",
            outcome="cancelled",
            reason_code=None,
            session_readiness="unknown",
            tool_effects="unknown",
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
                operation="cancel",
                agent="demo",
                runtime_id="r",
                request_id="q",
                timeout_seconds=0.1,
            ),
            socket_path=socket_path,
        )
        assert result["status"] == "failed"
        assert result["error"]["code"] == "control_timeout"
        assert result["error"]["effects"] == "unknown"
    finally:
        server.close()
        await server.wait_closed()
