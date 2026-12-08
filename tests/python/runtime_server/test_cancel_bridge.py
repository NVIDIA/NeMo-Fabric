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
    mock_runtime.cancel = AsyncMock(return_value=report)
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
    async def connect(*args, **kwargs):
        await asyncio.sleep(0.2)
        raise AssertionError("connection should have timed out")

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


async def test_cancel_failure_after_dispatch_keeps_effects_uncertain(
    host, host_request, mock_runtime
):
    from nemo_fabric.errors import FabricRuntimeError

    await host.handle(host_request("start"))
    mock_runtime.cancel = AsyncMock(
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
    mock_runtime.cancel = AsyncMock()
    host.shutting_down = True
    async with host.runtimes["runtime-1"].lock:
        response = await asyncio.wait_for(
            host.handle(host_request("cancel", runtime_id="runtime-1", request_id="q")),
            0.5,
        )
    assert response["status"] == "failed"
    assert response["error"]["code"] == "host_stopping"
    assert response["error"]["effects"] == "none"
    mock_runtime.cancel.assert_not_awaited()
    mock_runtime.stop.assert_not_awaited()
