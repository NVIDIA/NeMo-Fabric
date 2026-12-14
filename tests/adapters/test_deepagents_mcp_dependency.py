# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Deep Agents MCP client stays on an MCP release it can import."""

from __future__ import annotations

import sys
from importlib.metadata import requires
from importlib.metadata import version
from pathlib import Path

import pytest
from packaging.requirements import Requirement

pytest.importorskip("nemo_fabric_adapters.deepagents")

PROBE_SERVER = Path(__file__).resolve().parents[1] / "_utils" / "probe_mcp_server.py"


def test_adapter_requires_an_mcp_release_its_client_supports():
    requirements = [
        Requirement(requirement)
        for requirement in requires("nemo-fabric-adapters-deepagents") or []
    ]
    (mcp,) = [
        requirement
        for requirement in requirements
        if requirement.name == "mcp" and requirement.marker is None
    ]
    # langchain-mcp-adapters imports MCP 1 modules that MCP 2 removed.
    assert not mcp.specifier.contains("2.0.0")
    assert not mcp.specifier.contains("2.3.0")
    assert mcp.specifier.contains(version("mcp"))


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
