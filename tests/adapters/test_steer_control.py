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


async def test_steer_targets_active_invocation_and_preserves_result(turn_payload):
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
    await started.wait()
    try:
        bad = await lifecycle._control_invocation(
            state,
            "steer",
            dict(
                runtime_id="r",
                request_id="q",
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
                request_id="q",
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
                request_id="q",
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
    "case", ["wrong_runtime", "extra_field", "invalid_deadline", "replay"]
)
async def test_steer_channel_rejects_invalid_or_replayed_requests(tmp_path, case):
    import hashlib
    import hmac
    import json
    from nemo_fabric_adapters.common import health

    control = AsyncMock(return_value={"outcome": "accepted", "reason_code": None})
    server = await health.serve_health("r", tmp_path, AsyncMock(), control=control)
    endpoint = json.loads((tmp_path / "health.endpoint.json").read_text())
    payload = dict(
        operation="steer",
        runtime_id="r",
        request_id="q",
        invocation_id="i",
        timeout_seconds=1,
        message="Tuesday",
    )
    if case == "wrong_runtime":
        payload["runtime_id"] = "other"
    elif case == "extra_field":
        payload["unexpected"] = "private"
    elif case == "invalid_deadline":
        payload["timeout_seconds"] = True
    nonce = "1" * 64
    body = json.dumps(payload)
    signature = hmac.new(
        endpoint["token"].encode(), f"request\n{nonce}\n{body}".encode(), hashlib.sha256
    ).hexdigest()

    async def send():
        reader, writer = await asyncio.open_connection("127.0.0.1", endpoint["port"])
        try:
            writer.write(
                json.dumps(dict(nonce=nonce, payload=body, proof=signature)).encode()
                + b"\n"
            )
            await writer.drain()
            return await asyncio.wait_for(reader.readline(), 2)
        finally:
            writer.close()
            await writer.wait_closed()

    try:
        if case == "replay":
            assert await send()
            assert not await send()
            control.assert_awaited_once()
        else:
            assert not await send()
            control.assert_not_awaited()
    finally:
        await server.close()
