# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native cancellation stops an unfinished request and preserves the session."""

import asyncio
import json
from pathlib import Path
from examples.code_review_agent.config import with_relay
import sys

import pytest
from .test_hermes_checks import health_model_fixture, _config
from nemo_fabric import Fabric, RunRequest, RuntimeStatus

pytestmark = pytest.mark.usefixtures("requires_hermes_agent")


@pytest.mark.parametrize("relay", [False, True])
@pytest.mark.parametrize("keep_state", [False, True])
async def test_cancel_native_model_request_then_follow_up(
    health_model, tmp_path, relay, keep_state, request, monkeypatch
):
    endpoint, entered, release, requests = health_model
    monkeypatch.setenv("ADAPTER_PYTHON", sys.executable)
    config = _config(endpoint, tmp_path)
    config.runtime.artifacts = str(tmp_path / "artifacts")
    config.runtime.keep_state = keep_state
    if relay:
        request.getfixturevalue("nemo_relay")
        config = with_relay(config)
    fabric = Fabric()
    async with await fabric.start_runtime(config, base_dir=tmp_path) as runtime:
        invocation = asyncio.create_task(
            runtime.invoke(request=RunRequest(input="Monday", request_id="venue-1"))
        )
        try:
            assert await asyncio.to_thread(entered.wait, 10)
            report = await runtime.cancel(request_id="venue-1", timeout_seconds=10)
            saved = await fabric.invocation_result(
                agent_name=config.metadata.name,
                runtime_id=runtime.runtime_id,
                request_id="venue-1",
                artifacts=tmp_path / "artifacts",
            )
            assert saved is not None
            assert saved.status == "cancelled"
            result = await asyncio.wait_for(asyncio.shield(invocation), 15)
            assert report.outcome == "cancelled"
            assert report.invocation_id == result.invocation_id
            assert result.status == "cancelled"
            assert result.error.code == "turn_cancelled"
            assert result.error.stage == "invoke"
            assert result.error.metadata["effects"] == "unknown"
            assert result.output["interrupted"] is True
            assert result.output["completed"] is False
            if relay:
                paths = [
                    Path(a["path"])
                    for a in result.output["relay_artifacts"]
                    if a["kind"] == "atif"
                ]
                assert paths
                trajectory = json.loads(paths[0].read_text())
                assert any(
                    s["source"] == "user" and "Monday" in str(s.get("message"))
                    for s in trajectory["steps"]
                )
                assert any(
                    e.get("name") == "hermes.turn"
                    and e.get("scope_category") == "end"
                    and e.get("data", {}).get("outcome") == "cancelled"
                    for e in trajectory["extra"]["observed_events"]
                )
            assert runtime.status == RuntimeStatus.ACTIVE
            repeated = await runtime.cancel(request_id="venue-1")
            assert repeated.outcome == "cancelled"
            release.set()
            follow_up = await runtime.invoke(
                request=RunRequest(input="Continue", request_id="venue-2")
            )
            assert follow_up.status == "succeeded"
            assert follow_up.runtime_id == result.runtime_id
            assert len(follow_up.output["messages"]) > len(result.output["messages"])
        finally:
            release.set()
            await asyncio.gather(invocation, return_exceptions=True)


async def test_cancel_native_terminal_tool_and_follow_up(api_server, tmp_path, monkeypatch):
    import requests
    import shlex

    entered = tmp_path / "tool-entered"
    release = tmp_path / "tool-release"
    script = (
        "from pathlib import Path\nimport time\n"
        f"Path({str(entered)!r}).touch()\n"
        f"while not Path({str(release)!r}).exists():\n    time.sleep(0.02)\n"
        "print('LATE_TOOL_RESULT')\n"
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
    monkeypatch.setenv("ADAPTER_PYTHON", sys.executable)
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
            report = await runtime.cancel(request_id="tool-1", timeout_seconds=10)
            result = await asyncio.wait_for(asyncio.shield(invocation), 15)
            assert report.outcome == "cancelled"
            assert result.status == "cancelled"
            assert result.output["interrupted"] is True
            assert result.output["completed"] is False
            assert not release.exists()
            assert all(
                "LATE_TOOL_RESULT" not in str(m.get("content"))
                for m in result.output["messages"]
                if m.get("role") == "tool"
            )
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


async def test_cancel_isolates_runtimes_and_preserves_a_newer_invocation(
    health_model, tmp_path, monkeypatch
):
    endpoint, entered, release, requests = health_model
    monkeypatch.setenv("ADAPTER_PYTHON", sys.executable)
    other = tmp_path / "other"
    other.mkdir()
    first_config = _config(endpoint, tmp_path)
    second_config = _config(endpoint, other)
    second_config.metadata.name = "other-agent"
    async with (
        await Fabric().start_runtime(first_config, base_dir=tmp_path) as first,
        await Fabric().start_runtime(second_config, base_dir=other) as second,
    ):
        first_call = asyncio.create_task(
            first.invoke(request=RunRequest(input="First", request_id="q"))
        )
        second_call = asyncio.create_task(
            second.invoke(request=RunRequest(input="Second", request_id="q"))
        )
        followup = None
        try:
            async with asyncio.timeout(15):
                while requests.count(("POST", "/v1/chat/completions")) < 2:
                    await asyncio.sleep(0.01)
            assert (
                await first.cancel(request_id="q", timeout_seconds=10)
            ).outcome == "cancelled"
            assert (await first_call).status == "cancelled"
            assert not second_call.done()
            followup = asyncio.create_task(
                first.invoke(request=RunRequest(input="Follow up", request_id="new"))
            )
            async with asyncio.timeout(15):
                while requests.count(("POST", "/v1/chat/completions")) < 3:
                    await asyncio.sleep(0.01)
            assert (await first.cancel(request_id="q")).outcome == "cancelled"
            assert not followup.done()
            assert not second_call.done()
            release.set()
            assert (await followup).status == "succeeded"
            assert (await second_call).status == "succeeded"
        finally:
            release.set()
            await asyncio.gather(
                first_call,
                second_call,
                *([followup] if followup else []),
                return_exceptions=True,
            )
