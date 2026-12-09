# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real Hermes guidance survives concurrent controls and trajectory export."""

import asyncio
import json
import shlex
import sys
from pathlib import Path

import pytest

from .turn_control_live import LIVE_MARKS, PROMPT, live_config, tool_text, wait_for_tool

pytestmark = LIVE_MARKS


@pytest.mark.parametrize("request_id", ["界" * 400], ids=["unicode-request-id"])
async def test_concurrent_real_steering_preserves_user_guidance_in_trajectory(
    tmp_path, nemo_relay, request_id
):
    from nemo_fabric import Fabric, RunRequest

    config, state = live_config(tmp_path, relay=True)
    corrections = [
        "Selected day is Tuesday. Remember reference CONTROL_ALPHA.",
        "Selected day is Wednesday. Remember reference CONTROL_BETA.",
        "Selected day is Thursday. Remember reference CONTROL_GAMMA.",
    ]
    async with await Fabric().start_runtime(config, base_dir=tmp_path) as runtime:
        invocation = asyncio.create_task(
            runtime.invoke(request=RunRequest(input=PROMPT, request_id=request_id))
        )
        try:
            await wait_for_tool(state, invocation)
            reports = await asyncio.gather(
                *[
                    runtime.steer(
                        request_id=request_id, message=text, timeout_seconds=5
                    )
                    for text in corrections
                ]
            )
            final_correction = "The selected day is Friday. Reply with exactly Friday."
            final_report = await runtime.steer(
                request_id=request_id, message=final_correction, timeout_seconds=5
            )
            reports.append(final_report)
            for report in reports:
                if report.outcome == "unknown":
                    assert report.reason_code in (
                        "control_unconfirmed",
                        "control_timeout",
                    )
                else:
                    assert report.outcome in ("accepted", "applied")
            corrections.append(final_correction)
            (state / "release").touch()
            result = await asyncio.wait_for(asyncio.shield(invocation), 75)
            assert result.status == "succeeded"
            assert result.output["response"].strip() == "Friday"
            for report in reports:
                if report.invocation_id is None:
                    assert report.outcome == "unknown"
                else:
                    assert report.invocation_id == result.invocation_id
            assert len(runtime.invocations) == 1
            assert "EARLY_EVIDENCE_ALPHA" in tool_text(result)

            # Delivery is proved by user context, rather than model compliance.
            user_rows = [
                row["content"]
                for row in result.output["messages"]
                if row.get("role") == "user"
            ]
            for correction in corrections:
                assert sum(str(row).count(correction) for row in user_rows) == 1

            paths = [
                Path(artifact["path"])
                for artifact in result.output["relay_artifacts"]
                if artifact["kind"] == "atif"
            ]
            assert paths
            steps = json.loads(paths[0].read_text())["steps"]
            early = [
                index
                for index, step in enumerate(steps)
                if step["source"] == "agent"
                and "EARLY_EVIDENCE_ALPHA" in json.dumps(step)
            ]
            assert early
            guidance = [
                index
                for index, step in enumerate(steps)
                if step["source"] == "user"
                and any(text in str(step.get("message")) for text in corrections)
            ]
            assert guidance
            assert max(early) < min(guidance)
            assert any(step["source"] == "agent" for step in steps[max(guidance) + 1 :])
            for correction in corrections:
                matching = [
                    step
                    for step in steps
                    if step["source"] == "user"
                    and correction in str(step.get("message"))
                ]
                assert matching
                assert all(
                    str(step["message"]).count(correction) == 1 for step in matching
                )
                if len(matching) > 1:
                    # Relay exports each physical retry; the correction still
                    # belongs to one logical model call in the native turn.
                    ancestry = [step["extra"]["ancestry"] for step in matching]
                    assert all(
                        row["parent_name"] == "hermes.logical_llm_call"
                        for row in ancestry
                    )
                    parents = {row["parent_id"] for row in ancestry}
                    attempts = {row["function_id"] for row in ancestry}
                    assert len(parents) == 1 and all(parents)
                    assert len(attempts) == len(matching) and all(attempts)
        finally:
            (state / "release").touch()
            if not invocation.done():
                invocation.cancel()
            await asyncio.gather(invocation, return_exceptions=True)


async def test_real_steering_confirms_application_during_terminal_work(tmp_path):
    from nemo_fabric import Fabric, RunRequest, ToolsConfig

    config, state = live_config(tmp_path, relay=False)
    config.tools = ToolsConfig(enabled=["terminal"])
    entered, release = state / "terminal-entered", state / "terminal-release"
    script = state / "wait_terminal.py"
    script.write_text(
        "from pathlib import Path\nimport time\n"
        f"Path({str(entered)!r}).touch()\n"
        f"while not Path({str(release)!r}).exists():\n    time.sleep(0.02)\n"
        "print('TERMINAL_FINISHED')\n"
    )
    command = shlex.join([sys.executable, str(script)])
    prompt = (
        "The selected day is Monday. Call terminal once with this exact command: "
        f"{command}\nWait for that command, then answer with the selected day. "
        "If a correction arrives, use the correction and finish without more tools."
    )
    async with await Fabric().start_runtime(config, base_dir=tmp_path) as runtime:
        invocation = asyncio.create_task(
            runtime.invoke(request=RunRequest(input=prompt, request_id="terminal-1"))
        )
        try:
            async with asyncio.timeout(75):
                while not entered.exists():
                    if invocation.done():
                        pytest.fail(
                            f"terminal did not start: {(await invocation).status}"
                        )
                    await asyncio.sleep(0.02)
            correction = "The selected day is Tuesday. Reply with exactly Tuesday."
            report = await runtime.steer(
                request_id="terminal-1", message=correction, timeout_seconds=30
            )
            assert report.outcome == "applied"
            result = await asyncio.wait_for(asyncio.shield(invocation), 75)
            assert result.status == "succeeded"
            assert result.invocation_id == report.invocation_id
            assert result.output["response"].strip() == "Tuesday"
            assert any(
                row.get("role") == "user" and correction in str(row.get("content"))
                for row in result.output["messages"]
            )
            assert not release.exists()
        finally:
            release.touch()
            if not invocation.done():
                invocation.cancel()
            await asyncio.gather(invocation, return_exceptions=True)
