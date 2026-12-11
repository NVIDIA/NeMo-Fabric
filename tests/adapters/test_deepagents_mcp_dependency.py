# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Deep Agents MCP client stays on an MCP release it can import."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("nemo_fabric_adapters.deepagents")

PROBE_SERVER = Path(__file__).resolve().parents[1] / "_utils" / "probe_mcp_server.py"


async def test_mcp_client_discovers_stdio_server_tools(tmp_path: Path):
    from langchain_mcp_adapters.client import MultiServerMCPClient

    marker = tmp_path / "probe-called"
    client = MultiServerMCPClient(
        {
            "probe": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [
                    str(PROBE_SERVER),
                    "--marker",
                    str(marker),
                    "--token",
                    "probe-token",
                ],
            }
        }
    )

    tools = await client.get_tools()

    assert [tool.name for tool in tools] == ["probe"]
    assert "probe-token" in str(await tools[0].ainvoke({}))
    assert marker.read_text(encoding="utf-8") == "probe-token"
