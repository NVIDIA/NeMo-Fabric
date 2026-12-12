# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hermes redirects one invocation and exports the correction as a user step."""

import asyncio
import json
import os
import sys
import threading
from pathlib import Path

import pytest
import pytest_asyncio
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from _utils.mock_api_server import _stream_chat_completion
from .test_hermes_checks import _config
from examples.code_review_agent.config import with_relay
from nemo_fabric import Fabric, RunRequest

pytestmark = pytest.mark.usefixtures("requires_hermes_agent")


@pytest_asyncio.fixture(name="steer_model", loop_scope="function")
async def steer_model_fixture(unused_tcp_port):
    app = FastAPI()
    entered, release = threading.Event(), threading.Event()
    seen = []

    @app.post("/v1/chat/completions")
    async def complete(request: Request):
        payload = await request.json()
        seen.append(payload)
        if len(seen) == 1:
            entered.set()
            await asyncio.to_thread(release.wait, 30)
        answer = "Tuesday" if "Tuesday" in json.dumps(payload["messages"]) else "Monday"
        if payload.get("stream"):
            return StreamingResponse(
                _stream_chat_completion(payload, answer), media_type="text/event-stream"
            )
        return JSONResponse(
            {
                "id": "chatcmpl-steering-test",
                "object": "chat.completion",
                "created": 0,
                "model": "local-health-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": answer},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 1,
                    "total_tokens": 6,
                },
            }
        )

    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=unused_tcp_port,
            log_config=None,
            access_log=False,
            lifespan="off",
            ws="none",
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        async with asyncio.timeout(5):
            while not server.started:
                await asyncio.sleep(0.01)
        yield f"http://127.0.0.1:{unused_tcp_port}/v1", entered, release, seen
    finally:
        release.set()
        server.should_exit = True
        await asyncio.to_thread(thread.join, 5)
        assert not thread.is_alive()


@pytest.mark.parametrize("relay", [False, True])
async def test_steer_native_model_request_and_trajectory(
    steer_model, tmp_path, relay, nemo_relay
):
    endpoint, entered, release, seen = steer_model
    os.environ["ADAPTER_PYTHON"] = sys.executable
    config = _config(endpoint, tmp_path)
    config.runtime.artifacts = str(tmp_path / "artifacts")
    if relay:
        config = with_relay(config)
    async with await Fabric().start_runtime(config, base_dir=tmp_path) as runtime:
        invocation = asyncio.create_task(
            runtime.invoke(
                request=RunRequest(input="Look up Monday.", request_id="venue-1")
            )
        )
        try:
            assert await asyncio.to_thread(entered.wait, 10)
            report = await runtime.steer(
                request_id="venue-1",
                message="Check Tuesday instead.",
                timeout_seconds=5,
            )
            assert report.outcome == "applied"
            release.set()
            result = await asyncio.wait_for(asyncio.shield(invocation), 15)
            assert result.status == "succeeded"
            assert result.invocation_id == report.invocation_id
            assert result.output["response"] == "Tuesday"
            assert len(runtime.invocations) == 1
            assert any(
                m.get("role") == "user"
                and "Check Tuesday instead." in str(m.get("content"))
                for m in result.output["messages"]
            )
            late = await runtime.steer(request_id="venue-1", message="too late")
            assert late.outcome == "rejected"
            if relay:
                paths = [
                    Path(a["path"])
                    for a in result.output["relay_artifacts"]
                    if a["kind"] == "atif"
                ]
                assert paths
                trajectory = json.loads(paths[0].read_text())
                steps = trajectory["steps"]
                assert any(
                    s["source"] == "user" and "Look up Monday." in str(s.get("message"))
                    for s in steps
                )
                assert any(
                    s["source"] == "user"
                    and "Check Tuesday instead." in str(s.get("message"))
                    for s in steps
                )
                assert any(
                    s["source"] == "agent" and "Tuesday" in str(s.get("message"))
                    for s in steps
                )
        finally:
            release.set()
            await asyncio.gather(invocation, return_exceptions=True)


async def test_steer_native_terminal_tool_and_follow_up(api_server, tmp_path):
    import requests
    import shlex

    entered = tmp_path / "tool-entered"
    release = tmp_path / "tool-release"
    script = (
        "from pathlib import Path; import time; "
        f"Path({str(entered)!r}).touch(); "
        f'exec("while not Path({str(release)!r}).exists():\\n time.sleep(0.02)"); '
        "print('LATE_TOOL_RESULT')"
    )
    command = shlex.join([sys.executable, "-c", script])
    requests.post(
        api_server + "/_scenario",
        json={
            "tool_call": {
                "name": "terminal",
                "arguments": {"command": command},
            }
        },
        timeout=5,
    ).raise_for_status()
    os.environ["ADAPTER_PYTHON"] = sys.executable
    config = _config(api_server + "/v1", tmp_path)
    config.tools.enabled = ["terminal"]
    config.runtime.artifacts = str(tmp_path / "artifacts")
    async with await Fabric().start_runtime(config, base_dir=tmp_path) as runtime:
        invocation = asyncio.create_task(
            runtime.invoke(request=RunRequest(input="Monday", request_id="tool-1"))
        )
        try:
            async with asyncio.timeout(15):
                while not entered.exists():
                    if invocation.done():
                        pytest.fail(str((await invocation).to_mapping()))
                    await asyncio.sleep(0.01)
            first = await runtime.steer(request_id="tool-1", message="Tuesday")
            second = await runtime.steer(request_id="tool-1", message="Wednesday")
            assert first.outcome == "applied"
            assert second.outcome in ("accepted", "applied", "rejected")
            result = await asyncio.wait_for(asyncio.shield(invocation), 15)
            assert result.status == "succeeded"
            messages = json.dumps(result.output["messages"])
            assert "Tuesday" in messages
            if second.outcome in ("accepted", "applied"):
                assert messages.index("Tuesday") < messages.index("Wednesday")
            release.touch()
            followup = await runtime.invoke(
                request=RunRequest(input="Follow up", request_id="tool-2")
            )
            assert followup.status == "succeeded"
            assert followup.runtime_id == result.runtime_id
            assert all(
                "LATE_TOOL_RESULT" not in str(m.get("content"))
                for m in followup.output["messages"]
                if m.get("role") == "tool"
            )
        finally:
            release.touch()
            await asyncio.gather(invocation, return_exceptions=True)
