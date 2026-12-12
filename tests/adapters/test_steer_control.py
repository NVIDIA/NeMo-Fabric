# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Control addresses the exact running turn without waiting for invoke's command path."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from nemo_fabric_adapter_contract.models import AgentRunResult, AgentRunStatus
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


async def test_steer_targets_active_invocation_and_preserves_result(
    turn_payload, wait_for_turn_start
):
    turn_payload["runtime_context"]["request_id"] = "q" * 131073
    started, release = asyncio.Event(), asyncio.Event()
    runtime = MagicMock(spec=["invoke", "steer"])

    async def invoke(request, context):
        started.set()
        await release.wait()
        return AgentRunResult(
            status=AgentRunStatus.SUCCEEDED,
            output={"messages": [{"role": "user", "content": "Monday"}]},
        )

    async def signal(context, message):
        release.set()
        return True

    runtime.invoke = AsyncMock(side_effect=invoke)
    runtime.steer = AsyncMock(side_effect=signal)
    state = lifecycle._HostState(runtime=runtime, runtime_id="r")
    task = asyncio.create_task(lifecycle._handle_invoke(state, runtime, turn_payload))
    try:
        await wait_for_turn_start(started, task)
        bad = await lifecycle._control_invocation(
            state,
            "steer",
            dict(
                runtime_id="r",
                invocation_id="other",
                timeout_seconds=1,
                message="Tuesday",
            ),
        )
        assert bad["outcome"] == "rejected"
        runtime.steer.assert_not_awaited()
        report = await lifecycle._control_invocation(
            state,
            "steer",
            dict(
                runtime_id="r",
                invocation_id="i",
                timeout_seconds=1,
                message="Tuesday",
            ),
        )
        assert report["outcome"] == "accepted"
        result = await task
        assert result["outcome"]["output"]["status"] == "succeeded"
        runtime.steer.assert_awaited_once()
        late = await lifecycle._control_invocation(
            state,
            "steer",
            dict(
                runtime_id="r",
                invocation_id="i",
                timeout_seconds=1,
                message="late",
            ),
        )
        assert late["outcome"] == "rejected"
        assert runtime.steer.await_count == 1
    finally:
        release.set()
        await task


@pytest.mark.parametrize(
    "case",
    [
        "wrong_runtime",
        "extra_field",
        "invalid_deadline",
        "invalid_timeout",
        "replay",
        "max_unicode",
        "max_escaped",
        "frame_at_limit",
        "oversized_frame",
    ],
)
async def test_steer_channel_validates_authenticated_requests(tmp_path, case):
    import time
    import hashlib
    import hmac
    import json
    from nemo_fabric_adapters.common import health

    control = AsyncMock(return_value={"outcome": "accepted", "reason_code": None})
    runtime_id = "😀" * 1024 if case == "max_unicode" else "r"
    server = await health.serve_health(
        runtime_id, tmp_path, AsyncMock(), control=control
    )
    try:
        endpoint = json.loads((tmp_path / "health.endpoint.json").read_text())
        payload = dict(
            operation="steer",
            deadline_millis=int((time.time() + 1) * 1000),
            runtime_id=runtime_id,
            invocation_id="i",
            timeout_seconds=1,
            message="Tuesday",
        )
        if case == "wrong_runtime":
            payload["runtime_id"] = "other"
        elif case == "extra_field":
            payload["unexpected"] = "private"
        elif case == "invalid_deadline":
            payload["deadline_millis"] = int(time.time() * 1000) - 1
        elif case == "invalid_timeout":
            payload["timeout_seconds"] = True
        elif case in ("max_unicode", "max_escaped"):
            char = "😀" if case == "max_unicode" else "\x01"
            payload["invocation_id"] = char * 1024
            payload["message"] = char * 2048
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
                frame = json.dumps(
                    dict(nonce=nonce, payload=body, proof=signature)
                ).encode()
                if case in ("frame_at_limit", "oversized_frame"):
                    size = 128 * 1024 + (case == "oversized_frame")
                    frame += b" " * (size - len(frame) - 1)
                writer.write(frame + b"\n")
                await writer.drain()
                return await asyncio.wait_for(reader.readline(), 2)
            finally:
                writer.close()
                await writer.wait_closed()

        if case in ("max_unicode", "max_escaped", "frame_at_limit"):
            assert await send()
            control.assert_awaited_once_with(payload)
        elif case == "replay":
            assert await send()
            assert not await send()
            control.assert_awaited_once()
        else:
            assert not await send()
            control.assert_not_awaited()
    finally:
        await server.close()


@pytest.mark.parametrize("confirmation", ["applied", "timeout", "error"])
async def test_steer_control_reports_only_observed_application(
    turn_payload, wait_for_turn_start, confirmation
):
    started, release = asyncio.Event(), asyncio.Event()
    runtime = MagicMock(spec=["invoke", "steer", "steer_applied"])

    async def invoke(request, context):
        started.set()
        await release.wait()
        return AgentRunResult(status=AgentRunStatus.SUCCEEDED, output={})

    confirming = asyncio.Event()

    async def confirm(context, message):
        confirming.set()
        if confirmation == "timeout":
            await asyncio.Event().wait()
        if confirmation == "error":
            raise RuntimeError("private native context detail")
        return True

    runtime.invoke = AsyncMock(side_effect=invoke)
    runtime.steer = AsyncMock(return_value=True)
    runtime.steer_applied = AsyncMock(side_effect=confirm)
    state = lifecycle._HostState(runtime=runtime, runtime_id="r")
    invocation = asyncio.create_task(
        lifecycle._handle_invoke(state, runtime, turn_payload)
    )
    await wait_for_turn_start(started, invocation)
    control = None
    try:
        control = asyncio.create_task(
            lifecycle._control_invocation(
                state,
                "steer",
                dict(
                    runtime_id="r",
                    invocation_id="i",
                    timeout_seconds=2,
                    message="Tuesday",
                ),
            )
        )
        await asyncio.wait_for(confirming.wait(), 1)
        report = await asyncio.wait_for(control, 5)
        assert report == {
            "outcome": "applied" if confirmation == "applied" else "accepted",
            "reason_code": None,
        }
        runtime.steer_applied.assert_awaited_once()
        assert not invocation.done()
    finally:
        if control is not None:
            control.cancel()
            await asyncio.gather(control, return_exceptions=True)
        release.set()
        await invocation


async def test_control_distinguishes_inactive_from_completed(turn_payload):
    runtime = MagicMock(spec=["invoke", "steer"])
    runtime.invoke = AsyncMock(
        return_value=AgentRunResult(status=AgentRunStatus.SUCCEEDED, output={})
    )
    runtime.steer = AsyncMock(return_value=True)
    state = lifecycle._HostState(runtime=runtime, runtime_id="r")
    request = dict(
        runtime_id="r", invocation_id="i", timeout_seconds=1, message="Tuesday"
    )
    starting = await lifecycle._control_invocation(state, "steer", request)
    assert starting["outcome"] == "rejected"
    assert starting["reason_code"] == "target_inactive"
    runtime.steer.assert_not_awaited()
    await lifecycle._handle_invoke(state, runtime, turn_payload)
    completed = await lifecycle._control_invocation(state, "steer", request)
    assert completed["reason_code"] == "target_completed"
    runtime.steer.assert_not_awaited()


async def test_control_reports_active_openai_stream_as_unsupported(
    turn_payload, monkeypatch, wait_for_turn_start
):
    started, release = asyncio.Event(), asyncio.Event()
    runtime = MagicMock(spec=["invoke_openai_stream", "steer"])

    async def stream(*args):
        started.set()
        await release.wait()
        return AgentRunResult(status=AgentRunStatus.SUCCEEDED, output={})

    runtime.invoke_openai_stream = AsyncMock(side_effect=stream)
    runtime.steer = AsyncMock(return_value=True)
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
            "steer",
            dict(
                runtime_id="r", invocation_id="i", timeout_seconds=1, message="Tuesday"
            ),
        )
        assert report["outcome"] == "unsupported"
        assert report["reason_code"] == "streaming_unsupported"
        runtime.steer.assert_not_awaited()
    finally:
        release.set()
        await task


async def test_control_does_not_call_an_old_invocation_starting(turn_payload):
    from copy import deepcopy

    runtime = MagicMock(spec=["invoke", "steer"])
    runtime.invoke = AsyncMock(
        return_value=AgentRunResult(status=AgentRunStatus.SUCCEEDED, output={})
    )
    runtime.steer = AsyncMock(return_value=True)
    state = lifecycle._HostState(runtime=runtime, runtime_id="r")
    await lifecycle._handle_invoke(state, runtime, turn_payload)
    second = deepcopy(turn_payload)
    second["runtime_context"].update(request_id="q2", invocation_id="i2")
    await lifecycle._handle_invoke(state, runtime, second)
    report = await lifecycle._control_invocation(
        state,
        "steer",
        dict(runtime_id="r", invocation_id="i", timeout_seconds=1, message="Tuesday"),
    )
    assert report["reason_code"] == "target_inactive"
    runtime.steer.assert_not_awaited()


async def test_control_recognizes_last_completed_target_during_next_invoke(
    turn_payload,
):
    from copy import deepcopy

    entered, release = asyncio.Event(), asyncio.Event()
    runtime = MagicMock(spec=["invoke", "steer"])
    runtime.invoke = AsyncMock(
        return_value=AgentRunResult(status=AgentRunStatus.SUCCEEDED, output={})
    )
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
            "steer",
            dict(
                runtime_id="r", invocation_id="i", timeout_seconds=1, message="Tuesday"
            ),
        )
        assert report["reason_code"] == "target_completed"
        release.set()
        await task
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
                operation="steer",
                runtime_id="r",
                invocation_id="i",
                timeout_seconds=1,
                message="Tuesday",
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
    runtime = MagicMock(spec=["invoke", "steer"])

    async def invoke(request, context):
        started.set()
        await release.wait()
        return AgentRunResult(status=AgentRunStatus.SUCCEEDED, output={})

    async def callback(*args):
        entered.set()
        await asyncio.Event().wait()

    runtime.invoke = AsyncMock(side_effect=invoke)
    runtime.steer = AsyncMock(side_effect=callback)
    state = lifecycle._HostState(runtime=runtime, runtime_id="r")
    task = asyncio.create_task(lifecycle._handle_invoke(state, runtime, turn_payload))
    try:
        await wait_for_turn_start(started, task)
        report = await asyncio.wait_for(
            lifecycle._control_invocation(
                state,
                "steer",
                dict(
                    runtime_id="r",
                    invocation_id="i",
                    timeout_seconds=0.3,
                    message="Tuesday",
                ),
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
