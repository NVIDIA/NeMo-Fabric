# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real Hermes cancellation after completed work, with a Unicode request ID."""

import asyncio

import pytest

from .turn_control_live import LIVE_MARKS, PROMPT, live_config, tool_text, wait_for_tool

pytestmark = LIVE_MARKS


@pytest.mark.parametrize("request_id", ["界" * 400], ids=["unicode-request-id"])
async def test_cancel_real_tool_work_preserves_completed_history(tmp_path, request_id):
    from nemo_fabric import Fabric, RunRequest

    config, state = live_config(tmp_path, relay=False)
    async with await Fabric().start_runtime(config, base_dir=tmp_path) as runtime:
        invocation = asyncio.create_task(
            runtime.invoke(request=RunRequest(input=PROMPT, request_id=request_id))
        )
        try:
            await wait_for_tool(state, invocation)
            report = await runtime.cancel(request_id=request_id, timeout_seconds=5)
            result = await asyncio.wait_for(asyncio.shield(invocation), 15)
            assert report.outcome == "cancelled"
            assert report.invocation_id == result.invocation_id
            assert result.status == "cancelled"
            assert result.output["interrupted"] is True
            assert result.output["completed"] is False
            assert "EARLY_EVIDENCE_ALPHA" in tool_text(result)
            assert "LATE_EVIDENCE_BETA" not in tool_text(result)
            assert not (state / "release").exists()
            assert (await runtime.cancel(request_id=request_id)).outcome == "cancelled"

            # Let the external service finish after Hermes has stopped this turn.
            (state / "release").touch()
            async with asyncio.timeout(10):
                while not (state / "late-completed").exists():
                    await asyncio.sleep(0.02)
            followup = await asyncio.wait_for(
                runtime.invoke(
                    request=RunRequest(
                        input="Without tools, repeat the completed first tool's evidence.",
                        request_id="follow-up",
                    )
                ),
                75,
            )
            assert followup.status == "succeeded"
            assert followup.runtime_id == result.runtime_id
            assert "EARLY_EVIDENCE_ALPHA" in tool_text(followup)
            assert "LATE_EVIDENCE_BETA" not in tool_text(followup)
        finally:
            (state / "release").touch()
            if not invocation.done():
                invocation.cancel()
            await asyncio.gather(invocation, return_exceptions=True)
