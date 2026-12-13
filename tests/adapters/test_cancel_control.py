# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Control addresses the exact running turn without waiting for invoke's command path."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from nemo_fabric_adapter_contract.models import (
    AgentRunError,
    AgentRunResult,
    AgentRunStatus,
)
from nemo_fabric_adapters.common import lifecycle


@pytest.fixture(name="turn_payload")
def turn_payload_fixture():
    return {
        "request": {"input": "Monday"},
        "runtime_context": {
            "runtime_id": "r",
            "request_id": "q",
            "invocation_id": "i",
            "environment": {
                "environment_id": "e",
                "provider": "local",
                "control_location": "in_env_control",
                "ownership": "caller_owned",
            },
            "artifacts": {},
        },
    }


async def test_cancel_targets_active_invocation_and_preserves_result(
    turn_payload, wait_for_turn_start
):
    turn_payload["runtime_context"]["request_id"] = "q" * 131073
    started, release = asyncio.Event(), asyncio.Event()
    runtime = MagicMock(spec=["invoke", "cancel"])

    async def invoke(request, context):
        started.set()
        await release.wait()
        return AgentRunResult(
            status=AgentRunStatus.CANCELLED,
            output={"messages": [{"role": "user", "content": "Monday"}]},
        )

    async def signal(context):
        release.set()
        return True

    runtime.invoke = AsyncMock(side_effect=invoke)
    runtime.cancel = AsyncMock(side_effect=signal)
    state = lifecycle._HostState(runtime=runtime, runtime_id="r")
    task = asyncio.create_task(lifecycle._handle_invoke(state, runtime, turn_payload))
    try:
        await wait_for_turn_start(started, task)
        bad = await lifecycle._control_invocation(
            state,
            "cancel",
            dict(runtime_id="r", invocation_id="other", timeout_seconds=1),
        )
        assert bad["outcome"] == "rejected"
        runtime.cancel.assert_not_awaited()
        report = await lifecycle._control_invocation(
            state,
            "cancel",
            dict(runtime_id="r", invocation_id="i", timeout_seconds=1),
        )
        assert report["outcome"] == "cancelled"
        result = await task
        assert result["outcome"]["output"]["status"] == "cancelled"
        runtime.cancel.assert_awaited_once()
        late = await lifecycle._control_invocation(
            state,
            "cancel",
            dict(runtime_id="r", invocation_id="i", timeout_seconds=1),
        )
        assert late["outcome"] == "rejected"
        assert runtime.cancel.await_count == 1
    finally:
        release.set()
        await task


@pytest.mark.parametrize(
    "case",
    ["wrong_runtime", "extra_field", "invalid_deadline", "invalid_timeout", "replay"],
)
async def test_cancel_channel_rejects_invalid_or_replayed_requests(
    tmp_path, case, monkeypatch
):
    import time
    import hashlib
    import hmac
    import json
    from nemo_fabric_adapters.common import health
    from types import SimpleNamespace

    now = time.time()
    monkeypatch.setattr(health, "time", SimpleNamespace(time=lambda: now))
    control = AsyncMock(return_value={"outcome": "pending", "reason_code": None})
    server = await health.serve_health("r", tmp_path, AsyncMock(), control=control)
    try:
        endpoint = json.loads((tmp_path / "health.endpoint.json").read_text())
        payload = dict(
            operation="cancel",
            deadline_millis=int((now + 1) * 1000),
            runtime_id="r",
            invocation_id="i",
            timeout_seconds=1,
        )
        if case == "wrong_runtime":
            payload["runtime_id"] = "other"
        elif case == "extra_field":
            payload["unexpected"] = "private"
        elif case == "invalid_deadline":
            payload["deadline_millis"] = int(now * 1000) - 1
        elif case == "invalid_timeout":
            payload["timeout_seconds"] = True
        nonce = "1" * 64
        body = json.dumps(payload)
        signature = hmac.new(
            endpoint["token"].encode(),
            f"request\n{nonce}\n{body}".encode(),
            hashlib.sha256,
        ).hexdigest()

        async def send():
            reader, writer = await asyncio.open_connection(
                "127.0.0.1", endpoint["port"]
            )
            try:
                writer.write(
                    json.dumps(
                        dict(nonce=nonce, payload=body, proof=signature)
                    ).encode()
                    + b"\n"
                )
                await writer.drain()
                return await asyncio.wait_for(reader.readline(), 2)
            finally:
                writer.close()
                await writer.wait_closed()

        if case == "replay":
            assert await send()
            assert not await send()
            control.assert_awaited_once()
        else:
            assert not await send()
            control.assert_not_awaited()
    finally:
        await server.close()


async def test_cancel_timeout_keeps_original_result_tracking(
    turn_payload, wait_for_turn_start
):
    started, release = asyncio.Event(), asyncio.Event()
    runtime = MagicMock(spec=["invoke", "cancel"])

    async def invoke(request, context):
        started.set()
        await release.wait()
        return AgentRunResult(
            status=AgentRunStatus.CANCELLED, output={"partial": "saved"}
        )

    runtime.invoke = AsyncMock(side_effect=invoke)
    runtime.cancel = AsyncMock(return_value=True)
    state = lifecycle._HostState(runtime=runtime, runtime_id="r")
    task = asyncio.create_task(lifecycle._handle_invoke(state, runtime, turn_payload))
    try:
        await wait_for_turn_start(started, task)
        report = await lifecycle._control_invocation(
            state,
            "cancel",
            dict(runtime_id="r", invocation_id="i", timeout_seconds=0.01),
        )
        assert report["outcome"] == "pending"
        assert not task.done()
        assert not state.active_result.cancelled()
    finally:
        release.set()
        result = await task
    assert result["outcome"]["output"]["status"] == "cancelled"
    assert result["outcome"]["output"]["output"] == {"partial": "saved"}


async def test_cancel_does_not_claim_readiness_without_adapter_evidence(
    turn_payload, wait_for_turn_start
):
    started, release = asyncio.Event(), asyncio.Event()
    runtime = MagicMock(spec=["invoke", "cancel", "cancel_readiness"])

    async def invoke(request, context):
        started.set()
        await release.wait()
        return AgentRunResult(status=AgentRunStatus.CANCELLED, output={})

    async def signal(context):
        release.set()
        return True

    runtime.invoke = AsyncMock(side_effect=invoke)
    runtime.cancel = AsyncMock(side_effect=signal)
    runtime.cancel_readiness = AsyncMock(return_value="blocked")
    state = lifecycle._HostState(runtime=runtime, runtime_id="r")
    task = asyncio.create_task(lifecycle._handle_invoke(state, runtime, turn_payload))
    try:
        await wait_for_turn_start(started, task)
        report = await lifecycle._control_invocation(
            state,
            "cancel",
            dict(runtime_id="r", invocation_id="i", timeout_seconds=1),
        )
        assert report["outcome"] == "cancelled"
        assert report["session_readiness"] == "blocked"
    finally:
        release.set()
        await task


@pytest.mark.parametrize(
    "clock_resolution", [None, 0.04, 0.1], ids=["native", "coarse", "coarser"]
)
async def test_cancel_health_transport_returns_pending_before_deadline(
    tmp_path, turn_payload, monkeypatch, clock_resolution, wait_for_turn_start
):
    import time
    import hashlib
    import hmac
    import json
    from nemo_fabric_adapters.common import health

    if clock_resolution is not None:
        # Windows timers can wake the nested timeouts in the same event-loop tick.
        monkeypatch.setattr(
            asyncio.get_running_loop(), "_clock_resolution", clock_resolution
        )

    started, release = asyncio.Event(), asyncio.Event()
    runtime = MagicMock(spec=["invoke", "cancel"])

    async def invoke(request, context):
        started.set()
        await release.wait()
        return AgentRunResult(status=AgentRunStatus.CANCELLED, output={})

    runtime.invoke = AsyncMock(side_effect=invoke)
    runtime.cancel = AsyncMock(return_value=True)
    state = lifecycle._HostState(runtime=runtime, runtime_id="r")
    task = asyncio.create_task(lifecycle._handle_invoke(state, runtime, turn_payload))
    try:
        await wait_for_turn_start(started, task)
        server = await health.serve_health(
            "r",
            tmp_path,
            AsyncMock(),
            control=lambda request: lifecycle._control_invocation(
                state, "cancel", request
            ),
        )
        try:
            endpoint = json.loads((tmp_path / "health.endpoint.json").read_text())
            nonce = "2" * 64
            body = json.dumps(
                dict(
                    operation="cancel",
                    deadline_millis=int((time.time() + 1) * 1000),
                    runtime_id="r",
                    invocation_id="i",
                    timeout_seconds=0.1,
                )
            )
            signature = hmac.new(
                endpoint["token"].encode(),
                f"request\n{nonce}\n{body}".encode(),
                hashlib.sha256,
            ).hexdigest()
            reader, writer = await asyncio.open_connection(
                "127.0.0.1", endpoint["port"]
            )
            try:
                writer.write(
                    json.dumps(
                        dict(nonce=nonce, payload=body, proof=signature)
                    ).encode()
                    + b"\n"
                )
                await writer.drain()
                line = await asyncio.wait_for(reader.readline(), 0.2)
                assert line, (
                    "accepted cancellation must return pending before the channel expires"
                )
                assert json.loads(json.loads(line)["payload"])["outcome"] == "pending"
                assert not task.done()
                assert not state.active_result.cancelled()
            finally:
                writer.close()
                await writer.wait_closed()
        finally:
            await server.close()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


async def test_slow_readiness_preserves_confirmed_cancelled_outcome(turn_payload):
    started, release = asyncio.Event(), asyncio.Event()
    runtime = MagicMock(spec=["invoke", "cancel", "cancel_readiness"])

    async def invoke(request, context):
        started.set()
        await release.wait()
        return AgentRunResult(status=AgentRunStatus.CANCELLED, output={})

    async def cancel(context):
        release.set()
        return True

    readiness_entered, readiness_cancelled = asyncio.Event(), asyncio.Event()

    async def readiness():
        readiness_entered.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            readiness_cancelled.set()
            raise

    runtime.invoke = AsyncMock(side_effect=invoke)
    runtime.cancel = AsyncMock(side_effect=cancel)
    runtime.cancel_readiness = AsyncMock(side_effect=readiness)
    state = lifecycle._HostState(runtime=runtime, runtime_id="r")
    task = asyncio.create_task(lifecycle._handle_invoke(state, runtime, turn_payload))
    try:
        await asyncio.wait_for(started.wait(), 1)
        report = await asyncio.wait_for(
            lifecycle._control_invocation(
                state,
                "cancel",
                dict(
                    runtime_id="r",
                    invocation_id="i",
                    timeout_seconds=0.1,
                ),
            ),
            0.2,
        )
        assert readiness_entered.is_set()
        assert readiness_cancelled.is_set()
        assert report["outcome"] == "cancelled"
        assert report["session_readiness"] == "unknown"
        assert not state.active_result or not state.active_result.cancelled()
    finally:
        release.set()
        await task


async def test_control_distinguishes_inactive_from_completed(turn_payload):
    runtime = MagicMock(spec=["invoke", "cancel"])
    runtime.invoke = AsyncMock(
        return_value=AgentRunResult(status=AgentRunStatus.SUCCEEDED, output={})
    )
    runtime.cancel = AsyncMock(return_value=True)
    state = lifecycle._HostState(runtime=runtime, runtime_id="r")
    request = dict(
        runtime_id="r",
        invocation_id="i",
        timeout_seconds=1,
    )
    starting = await lifecycle._control_invocation(state, "cancel", request)
    assert starting["outcome"] == "rejected"
    assert starting["reason_code"] == "target_inactive"
    runtime.cancel.assert_not_awaited()
    await lifecycle._handle_invoke(state, runtime, turn_payload)
    completed = await lifecycle._control_invocation(state, "cancel", request)
    assert completed["reason_code"] == "target_completed"
    runtime.cancel.assert_not_awaited()


async def test_control_reports_active_openai_stream_as_unsupported(
    turn_payload, monkeypatch, wait_for_turn_start
):
    started, release = asyncio.Event(), asyncio.Event()
    runtime = MagicMock(spec=["invoke_openai_stream", "cancel"])

    async def stream(*args):
        started.set()
        await release.wait()
        return AgentRunResult(status=AgentRunStatus.SUCCEEDED, output={})

    runtime.invoke_openai_stream = AsyncMock(side_effect=stream)
    runtime.cancel = AsyncMock(return_value=True)
    writer = MagicMock(emit=AsyncMock(), finish=AsyncMock())
    monkeypatch.setattr(
        lifecycle._OpenAIStreamWriter,
        "connect",
        AsyncMock(return_value=(writer, turn_payload)),
    )
    state = lifecycle._HostState(runtime=runtime, runtime_id="r")
    task = asyncio.create_task(
        lifecycle._handle_invoke_openai_stream(state, runtime, turn_payload)
    )
    try:
        await wait_for_turn_start(started, task)
        report = await lifecycle._control_invocation(
            state,
            "cancel",
            dict(
                runtime_id="r",
                invocation_id="i",
                timeout_seconds=1,
            ),
        )
        assert report["outcome"] == "unsupported"
        assert report["reason_code"] == "streaming_unsupported"
        runtime.cancel.assert_not_awaited()
    finally:
        release.set()
        await task


async def test_failed_turn_after_interrupt_reports_failed(
    turn_payload, wait_for_turn_start
):
    started, release = asyncio.Event(), asyncio.Event()
    runtime = MagicMock(spec=["invoke", "cancel"])

    async def invoke(*args):
        started.set()
        await release.wait()
        return AgentRunResult(
            status=AgentRunStatus.FAILED,
            output={},
            error=AgentRunError(code="timeout", message="Invocation deadline expired"),
        )

    async def cancel(context):
        release.set()
        return True

    runtime.invoke = AsyncMock(side_effect=invoke)
    runtime.cancel = AsyncMock(side_effect=cancel)
    state = lifecycle._HostState(runtime=runtime, runtime_id="r")
    task = asyncio.create_task(lifecycle._handle_invoke(state, runtime, turn_payload))
    try:
        await wait_for_turn_start(started, task)
        report = await lifecycle._control_invocation(
            state, "cancel", dict(runtime_id="r", invocation_id="i", timeout_seconds=1)
        )
        assert report["outcome"] == "failed"
        assert report["reason_code"] == "turn_failed"
    finally:
        release.set()
        await task


async def test_control_recognizes_last_completed_target_during_next_invoke(
    turn_payload,
):
    from copy import deepcopy

    entered, release = asyncio.Event(), asyncio.Event()
    runtime = MagicMock(spec=["invoke", "cancel"])
    runtime.invoke = AsyncMock(
        return_value=AgentRunResult(status=AgentRunStatus.SUCCEEDED, output={})
    )
    runtime.cancel = AsyncMock(return_value=True)
    state = lifecycle._HostState(runtime=runtime, runtime_id="r")
    await lifecycle._handle_invoke(state, runtime, turn_payload)
    second = deepcopy(turn_payload)
    second["runtime_context"].update(invocation_id="next", request_id="next")

    async def invoke(request, context):
        entered.set()
        await release.wait()
        return AgentRunResult(status=AgentRunStatus.SUCCEEDED, output={})

    runtime.invoke.side_effect = invoke
    task = asyncio.create_task(lifecycle._handle_invoke(state, runtime, second))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        report = await lifecycle._control_invocation(
            state,
            "cancel",
            dict(
                runtime_id="r",
                invocation_id="i",
                timeout_seconds=1,
            ),
        )
        assert report["reason_code"] == "target_completed"
        runtime.cancel.assert_not_awaited()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("expiry", ["missing", "far_future", "capacity"])
async def test_control_replay_cache_keeps_live_nonces(tmp_path, expiry, monkeypatch):
    import hashlib, hmac, json, time
    from nemo_fabric_adapters.common import health

    from types import SimpleNamespace

    now = time.time()
    monkeypatch.setattr(health, "time", SimpleNamespace(time=lambda: now))
    control = AsyncMock(return_value={"outcome": "accepted", "reason_code": None})
    server = await health.serve_health("r", tmp_path, AsyncMock(), control=control)
    try:
        endpoint = json.loads((tmp_path / "health.endpoint.json").read_text())
        deadline = int((now + (301 if expiry == "far_future" else 60)) * 1000)

        async def send(index):
            nonce = format(index, "064x")
            payload = dict(
                operation="cancel",
                runtime_id="r",
                invocation_id="i",
                timeout_seconds=1,
            )
            if expiry != "missing":
                payload["deadline_millis"] = deadline
            body = json.dumps(payload)
            signature = hmac.new(
                endpoint["token"].encode(),
                f"request\n{nonce}\n{body}".encode(),
                hashlib.sha256,
            ).hexdigest()
            reader, writer = await asyncio.open_connection(
                "127.0.0.1", endpoint["port"]
            )
            try:
                writer.write(
                    json.dumps(
                        dict(nonce=nonce, payload=body, proof=signature)
                    ).encode()
                    + b"\n"
                )
                await writer.drain()
                return await asyncio.wait_for(reader.readline(), 2)
            finally:
                writer.close()
                await writer.wait_closed()

        if expiry == "capacity":
            for index in range(1024):
                assert await send(index)
            assert not await send(1024)
            assert not await send(0)
            assert control.await_count == 1024
        else:
            assert not await send(0)
            control.assert_not_awaited()
    finally:
        await server.close()


async def test_control_callback_timeout_keeps_delivery_uncertain(
    turn_payload, wait_for_turn_start
):
    started, release, entered = asyncio.Event(), asyncio.Event(), asyncio.Event()
    runtime = MagicMock(spec=["invoke", "cancel"])

    async def invoke(request, context):
        started.set()
        await release.wait()
        return AgentRunResult(status=AgentRunStatus.SUCCEEDED, output={})

    async def callback(*args):
        entered.set()
        await asyncio.Event().wait()

    runtime.invoke = AsyncMock(side_effect=invoke)
    runtime.cancel = AsyncMock(side_effect=callback)
    state = lifecycle._HostState(runtime=runtime, runtime_id="r")
    task = asyncio.create_task(lifecycle._handle_invoke(state, runtime, turn_payload))
    try:
        await wait_for_turn_start(started, task)
        report = await asyncio.wait_for(
            lifecycle._control_invocation(
                state,
                "cancel",
                dict(runtime_id="r", invocation_id="i", timeout_seconds=0.3),
            ),
            2,
        )
        assert entered.is_set()
        assert report["outcome"] == "unknown"
        assert report["reason_code"] == "control_unconfirmed"
        assert not task.done()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
