# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The command bridge preserves the public SDK's request and result payloads."""

import asyncio
import json
import sys

import pytest
from nemo_fabric import FabricRuntimeError, RunRequest, RuntimeHandle
from nemo_fabric.runtime_server import cli, protocol


async def test_start_returns_the_complete_sdk_runtime_handle(
    host, host_request, mock_runtime
):
    mock_runtime.handle = RuntimeHandle.from_mapping(
        {
            "runtime_id": "runtime-1",
            "runtime_binding": "opaque-binding",
            "agent_name": "researcher",
            "harness": "test",
            "adapter_kind": "local_process",
            "adapter_id": "test.host",
            "environment": {"workspace": "workspace"},
        }
    )
    response = await host.handle(host_request("start"))
    assert response["result"] == mock_runtime.handle.to_mapping()


async def test_invoke_forwards_complete_sdk_request_without_translation(
    host, host_request, mock_runtime
):
    await host.handle(host_request("start"))
    request = RunRequest(
        input=["review", 42],
        request_id="caller-request",
        relay_session_root="caller-session",
        context={"repository": "sample"},
        overrides={"models": {"default": {"temperature": 0.2}}},
        caller_extension={"tag": "review"},
    )
    response = await host.handle(host_request("invoke", request=request.to_mapping()))
    assert response["status"] == "succeeded"
    forwarded = mock_runtime.invoke.await_args.kwargs
    assert set(forwarded) == {"request"}
    assert isinstance(forwarded["request"], RunRequest)
    assert forwarded["request"].to_mapping() == request.to_mapping()
    assert (
        response["result"] == mock_runtime.invoke.return_value.to_mapping.return_value
    )


async def test_invoke_with_deadline_rejects_expired_requests_before_sdk_work(
    host, host_request, mock_runtime, monkeypatch
):
    from nemo_fabric.runtime_server import state

    monkeypatch.setattr(state.time, "time_ns", lambda: 10_000_000_000)
    await host.handle(host_request("start"))
    response = await host.handle(
        host_request("invoke", input="review", deadline_millis=9_999)
    )
    assert response["error"]["code"] == "invocation_deadline_elapsed"
    assert response["error"]["effects"] == "none"
    assert response["changed"] is False
    assert response["error"]["details"] == {
        "owner": "fabric_runtime",
        "deadline_millis": 9_999,
    }
    mock_runtime.invoke.assert_not_awaited()
    mock_runtime._invoke_payload.assert_not_awaited()


async def test_deadline_expires_while_waiting_for_an_active_turn(
    host, host_request, mock_runtime, monkeypatch
):
    from nemo_fabric.runtime_server import state

    monkeypatch.setattr(state.time, "time_ns", lambda: 10_000_000_000)
    await host.handle(host_request("start"))
    entered, release = asyncio.Event(), asyncio.Event()
    original = mock_runtime.invoke.return_value

    async def active_turn(**_kwargs):
        entered.set()
        await release.wait()
        return original

    mock_runtime.invoke.side_effect = active_turn
    active = asyncio.create_task(host.handle(host_request("invoke", input="active")))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        response = await asyncio.wait_for(
            host.handle(host_request("invoke", input="queued", deadline_millis=10_025)),
            0.5,
        )
        assert response["changed"] is False
        assert response["error"]["code"] == "invocation_deadline_elapsed"
        assert response["error"]["effects"] == "none"
        assert response["error"]["details"] == {
            "owner": "fabric_runtime",
            "deadline_millis": 10_025,
        }
        assert not active.done()
        mock_runtime._invoke_payload.assert_not_awaited()
    finally:
        release.set()
        result = await active
    assert result["status"] == "succeeded"


async def test_queued_invocation_deadline_reports_no_effects_and_keeps_runtime_usable(
    host, host_request, mock_runtime, monkeypatch
):
    from nemo_fabric.runtime_server import state

    monkeypatch.setattr(state.time, "time_ns", lambda: 10_000_000_000)
    await host.handle(host_request("start"))
    mock_runtime._invoke_payload.side_effect = FabricRuntimeError(
        "expired before dispatch", stage="invoke", code="invocation_deadline_elapsed"
    )

    response = await host.handle(
        host_request("invoke", input="queued", deadline_millis=10_500)
    )
    mock_runtime._invoke_payload.assert_awaited_once()
    assert mock_runtime._invoke_payload.await_args.kwargs == {"deadline_millis": 10_500}
    assert response["error"]["code"] == "invocation_deadline_elapsed"
    assert response["error"]["effects"] == "none"
    assert response["changed"] is False
    follow_up = await host.handle(host_request("invoke", input="another request"))
    assert follow_up["status"] == "succeeded"


async def test_deadline_can_expire_during_payload_preparation(
    host, host_request, mock_runtime, monkeypatch
):
    from nemo_fabric.runtime_server import state

    now = 10_000_000_000
    original = state._run_request_payload

    def prepare(**kwargs):
        nonlocal now
        now += 15_000_000
        return original(**kwargs)

    monkeypatch.setattr(state.time, "time_ns", lambda: now)
    monkeypatch.setattr(state, "_run_request_payload", prepare)
    await host.handle(host_request("start"))
    response = await host.handle(
        host_request("invoke", input="review", deadline_millis=10_010)
    )

    assert response["error"]["code"] == "invocation_deadline_elapsed"
    assert response["error"]["effects"] == "none"
    mock_runtime._invoke_payload.assert_not_awaited()


def test_invoke_cli_reads_deadline_separately_from_request(tmp_path):
    payload = RunRequest(input="review", request_id="continuation").to_mapping()
    path = tmp_path / "request.json"
    path.write_text(json.dumps(payload))
    command = cli.parse_command(
        [
            "invoke",
            "--agent",
            "researcher",
            "--runtime-id",
            "r",
            "--request",
            str(path),
            "--deadline-millis",
            "45600",
        ]
    )
    assert command["request"] == payload
    assert command["deadline_millis"] == 45_600


@pytest.mark.parametrize(
    "value", ["review", ["review", 42], 42, False, None, {"stream": True}]
)
async def test_input_convenience_has_sdk_json_semantics(
    host, host_request, mock_runtime, value
):
    await host.handle(host_request("start"))
    response = await host.handle(host_request("invoke", input=value))
    assert response["status"] == "succeeded"
    mock_runtime.invoke.assert_awaited_once_with(input=value)


async def test_stop_returns_the_sdk_null_result(host, host_request, mock_runtime):
    await host.handle(host_request("start"))
    response = await host.handle(host_request("stop"))
    assert response["status"] == "succeeded"
    assert response["result"] is None
    assert (await host.handle(host_request("stop")))["result"] is None
    mock_runtime.stop.assert_awaited_once_with()


@pytest.mark.parametrize("output", [None, {"response": "partial"}])
async def test_sdk_failed_results_do_not_become_transport_errors(
    host, host_request, mock_runtime, output
):
    await host.handle(host_request("start"))
    result = {
        **mock_runtime.invoke.return_value.to_mapping.return_value,
        "status": "failed",
        "output": output,
        "error": {"code": "timeout", "message": "Deadline reached"},
        "artifacts": {
            "artifacts": [{"name": "partial", "path": "partial.txt", "kind": "log"}]
        },
    }
    mock_runtime.invoke.return_value.to_mapping.return_value = result
    response = await host.handle(host_request("invoke", input="review"))
    assert response["status"] == "succeeded"
    assert response["error"] is None
    assert response["result"] == result


@pytest.mark.parametrize("output", [None, {"response": "partial"}])
@pytest.mark.skipif(sys.platform == "win32", reason="Unix socket transport")
async def test_failed_sdk_result_survives_socket_validation(
    host, host_request, mock_runtime, socket_path, output
):
    import asyncio
    from nemo_fabric.runtime_server import transport

    result = {
        **mock_runtime.invoke.return_value.to_mapping.return_value,
        "status": "failed",
        "output": output,
        "error": {"code": "timeout", "message": "Deadline reached"},
    }
    mock_runtime.invoke.return_value.to_mapping.return_value = result
    stop, ready = asyncio.Event(), asyncio.Event()
    task = asyncio.create_task(
        transport.serve(
            host, socket_path=socket_path, stop_event=stop, ready_event=ready
        )
    )
    try:
        await asyncio.wait_for(ready.wait(), 1)
        started = await transport.client(host_request("start"), socket_path=socket_path)
        assert started["result"] == mock_runtime.handle.to_mapping()
        invoked = await transport.client(
            host_request("invoke", input="review"), socket_path=socket_path
        )
        assert invoked["status"] == "succeeded"
        assert invoked["error"] is None
        assert invoked["result"] == result
        stopped = await transport.client(host_request("stop"), socket_path=socket_path)
        assert stopped["result"] is None
    finally:
        stop.set()
        await asyncio.wait_for(task, 2)


@pytest.mark.parametrize("value", ["review", [1, 2], 42, False, None])
@pytest.mark.skipif(sys.platform == "win32", reason="Unix command bridge")
def test_cli_input_accepts_all_sdk_json_values(tmp_path, value):
    path = tmp_path / "input.json"
    path.write_text(json.dumps(value))
    request = cli.parse_command(
        ["invoke", "--agent", "researcher", "--runtime-id", "r", "--input", str(path)]
    )
    assert request["input"] == value


@pytest.mark.skipif(sys.platform == "win32", reason="Unix command bridge")
def test_cli_reads_full_run_request(tmp_path):
    payload = RunRequest(
        input="review",
        request_id="caller-id",
        context={"tag": "first"},
        caller_extension=42,
    ).to_mapping()
    path = tmp_path / "request.json"
    path.write_text(json.dumps(payload))
    request = cli.parse_command(
        ["invoke", "--agent", "researcher", "--runtime-id", "r", "--request", str(path)]
    )
    assert request["request"] == payload


async def test_invalid_run_request_rejected_before_sdk_work(
    host, host_request, mock_runtime
):
    await host.handle(host_request("start"))
    response = await host.handle(host_request("invoke", request={"context": []}))
    assert response["error"]["effects"] == "none"
    assert response["changed"] is False
    mock_runtime.invoke.assert_not_awaited()


def test_input_and_request_are_mutually_exclusive(tmp_path):
    path = tmp_path / "input.json"
    path.write_text("{}")
    with pytest.raises(protocol.ProtocolError):
        cli.parse_command(
            [
                "invoke",
                "--agent",
                "researcher",
                "--runtime-id",
                "r",
                "--input",
                str(path),
                "--request",
                str(path),
            ]
        )
