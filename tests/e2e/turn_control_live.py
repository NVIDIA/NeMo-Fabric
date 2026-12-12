# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared setup for opt-in, real-model turn-control regression tests."""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

LIVE_MARKS = [
    pytest.mark.skipif(
        os.environ.get("RUN_FABRIC_LIVE_TURN_CONTROL_E2E") != "1",
        reason="set RUN_FABRIC_LIVE_TURN_CONTROL_E2E=1 to spend live model tokens",
    ),
    pytest.mark.usefixtures("requires_hermes_agent"),
]
PROMPT = (
    "The selected day is Monday. First call complete_step once. After that tool "
    "returns, call wait_for_release once. Do not call the tools together. Then "
    "answer with the selected day. If a user correction arrives, use the "
    "correction, do not retry tools, and finish your answer."
)


def live_config(tmp_path: Path, *, relay: bool):
    from examples.code_review_agent import hermes_config, with_relay
    from nemo_fabric import (
        EnvironmentConfig,
        InstructionConfig,
        InstructionsConfig,
        ModelConfig,
        RuntimeConfig,
        ToolsConfig,
    )

    model = os.environ.get("FABRIC_LIVE_MODEL")
    base_url = os.environ.get("FABRIC_LIVE_MODEL_BASE_URL")
    if not model or not base_url:
        pytest.skip("set FABRIC_LIVE_MODEL and FABRIC_LIVE_MODEL_BASE_URL")
    os.environ.setdefault("ADAPTER_PYTHON", sys.executable)
    os.environ.setdefault("FABRIC_LIVE_MODEL_API_KEY", "unused")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    state = tmp_path / "control-state"
    state.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    config = hermes_config()
    config.skills = None
    config.models = {
        "default": ModelConfig(
            provider=os.environ.get("FABRIC_LIVE_MODEL_PROVIDER", "custom"),
            model=model,
            base_url=base_url,
            api_key_env="FABRIC_LIVE_MODEL_API_KEY",
        )
    }
    config.harness.settings.update(
        max_tokens=4096,
        reasoning_config={"effort": "none"},
        tools={"tool_search": {"enabled": False}},
    )
    config.instructions = InstructionsConfig(
        system=InstructionConfig(content="Follow the user instructions and use tools.")
    )
    config.tools = ToolsConfig(enabled=["regression"])
    config.environment = EnvironmentConfig(
        provider="local", workspace=workspace, artifacts=tmp_path / "artifacts"
    )
    # Inherit the model key from the test process. Do not serialize a key into config.
    config.environment.env.update(HOME=str(home), HERMES_HOME=str(home / "hermes"))
    config.runtime = RuntimeConfig(
        input_schema="chat",
        output_schema="message",
        artifacts=tmp_path / "artifacts",
        max_turns=8,
        timeout_seconds=120,
    )
    config.add_mcp_server(
        "regression",
        transport="stdio",
        url=os.environ.get("FABRIC_LIVE_MCP_PYTHON", sys.executable),
        args=[
            str(
                Path(__file__).resolve().parents[1] / "fixtures" / "turn_control_mcp.py"
            )
        ],
        env={"FABRIC_TURN_CONTROL_STATE": str(state)},
    )
    return (with_relay(config) if relay else config), state


async def wait_for_tool(state: Path, invocation):
    # A real model chooses the calls; a sentinel proves the second tool started.
    async with asyncio.timeout(75):
        while not (state / "entered").exists():
            if invocation.done():
                result = await invocation
                pytest.fail(
                    f"model did not reach the control boundary; status={result.status}"
                )
            await asyncio.sleep(0.02)
    assert (state / "completed").exists(), "model skipped the first tool"


def tool_text(result) -> str:
    return json.dumps(
        [
            row["content"]
            for row in result.output["messages"]
            if row.get("role") == "tool"
        ]
    )
