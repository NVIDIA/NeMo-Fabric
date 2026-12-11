# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in qualification of NeMo Relay telemetry on the pinned OpenClaw Gateway."""

import json
import os
import sys
from pathlib import Path

import httpx
import pytest
from nemo_fabric import Fabric, FabricConfig

pytestmark = pytest.mark.skipif(
    not (
        os.environ.get("FABRIC_OPENCLAW_TEST_COMMAND")
        and os.environ.get("FABRIC_OPENCLAW_RELAY_PLUGIN")
    ),
    reason=(
        "Set FABRIC_OPENCLAW_TEST_COMMAND to pinned OpenClaw and "
        "FABRIC_OPENCLAW_RELAY_PLUGIN to an installed nemo-relay-openclaw folder"
    ),
)


async def test_relay_records_a_runtime_trajectory(tmp_path, api_server, monkeypatch):
    monkeypatch.setenv("ADAPTER_PYTHON", sys.executable)
    monkeypatch.setenv("FABRIC_TEST_MODEL_KEY", "relay-live-test-key")
    (tmp_path / "source.txt").write_text("FABRIC_RELAY_SOURCE_61204\n")
    config = FabricConfig.from_mapping(
        {
            "metadata": {"name": "openclaw-relay-live"},
            "harness": {
                "adapter_id": "nvidia.fabric.openclaw",
                "settings": {
                    "openclaw_command": os.environ["FABRIC_OPENCLAW_TEST_COMMAND"],
                    "relay_plugin_path": os.environ["FABRIC_OPENCLAW_RELAY_PLUGIN"],
                },
            },
            "models": {
                "default": {
                    "provider": "fabric-test",
                    "model": "fabric-echo",
                    "base_url": f"{api_server}/v1",
                    "api_key_env": "FABRIC_TEST_MODEL_KEY",
                }
            },
            "environment": {
                "provider": "local",
                "workspace": str(tmp_path),
                "artifacts": str(tmp_path / "artifacts"),
            },
        }
    ).enable_relay(
        observability={
            "version": 4,
            "atif": {"enabled": True},
            "atof": {"enabled": True, "sinks": [{"type": "file"}]},
        }
    )
    fabric = Fabric()
    async with await fabric.start_runtime(config, base_dir=tmp_path) as runtime:
        runtime_id = runtime.runtime_id
        async with httpx.AsyncClient(trust_env=False, timeout=30) as client:
            for turn, calls in (
                (1, [{"name": "read", "arguments": {"path": "source.txt"}}]),
                (2, []),
            ):
                response = await client.post(
                    f"{api_server}/_scenario",
                    json={"tool_calls": calls, "response_text": f"relay turn {turn}"},
                )
                response.raise_for_status()
                result = await runtime.invoke(input=f"Relay turn {turn}")
                assert result.status == "succeeded", result.to_mapping()
                # ATIF is written only when the Gateway stops.
                assert {item["kind"] for item in result.output["relay_artifacts"]} == {
                    "atof"
                }
                assert (
                    result.output["relay_runtime"]["emitter"] == "openclaw/nemo-relay"
                )

    output = tmp_path / "artifacts/relay" / runtime_id
    # The SDK's default atif.filename_template names the file.
    trajectories = list(output.glob("nemo-relay-atif-*.json"))
    assert len(trajectories) == 1, sorted(path.name for path in output.iterdir())
    steps = json.loads(trajectories[0].read_text())["steps"]
    users = [step["message"] for step in steps if step["source"] == "user"]
    agents = [step for step in steps if step["source"] == "agent"]
    # Both warm turns are one OpenClaw session, so one trajectory holds them.
    assert [text for text in users if "Relay turn" in str(text)] == [
        "Relay turn 1",
        "Relay turn 2",
    ]
    assert any(step.get("tool_calls") for step in agents)
    assert any("relay turn 2" in str(step.get("message")) for step in agents)
