# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real Hermes guidance survives concurrent controls and trajectory export."""

import asyncio
import json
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
            assert all(report.outcome in ("accepted", "applied") for report in reports)
            final_correction = "The selected day is Friday. Reply with exactly Friday."
            final_report = await runtime.steer(
                request_id=request_id, message=final_correction, timeout_seconds=5
            )
            assert final_report.outcome in ("accepted", "applied")
            reports.append(final_report)
            corrections.append(final_correction)
            (state / "release").touch()
            result = await asyncio.wait_for(asyncio.shield(invocation), 75)
            assert result.status == "succeeded"
            assert result.output["response"].strip() == "Friday"
            assert all(
                report.invocation_id == result.invocation_id for report in reports
            )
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
                assert (
                    sum(
                        str(step.get("message")).count(correction)
                        for step in steps
                        if step["source"] == "user"
                    )
                    == 1
                )
        finally:
            (state / "release").touch()
            if not invocation.done():
                invocation.cancel()
            await asyncio.gather(invocation, return_exceptions=True)
