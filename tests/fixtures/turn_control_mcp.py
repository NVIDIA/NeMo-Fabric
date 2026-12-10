# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MCP fixture for real-model turn-control tests; stdout is protocol only."""

import asyncio
import os
import time
from pathlib import Path

try:
    from mcp.server import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer

ROOT = Path(os.environ["FABRIC_TURN_CONTROL_STATE"])
server = MCPServer("regression")


@server.tool()
async def complete_step() -> str:
    """Complete the first step and return its evidence."""
    (ROOT / "completed").touch()
    return "EARLY_EVIDENCE_ALPHA"


@server.tool()
async def wait_for_release() -> str:
    """Start the second step and wait for the test to release external work."""
    (ROOT / "entered").touch()
    deadline = time.monotonic() + 90
    while not (ROOT / "release").exists():
        if time.monotonic() > deadline:
            raise TimeoutError("test did not release external work within 90 seconds")
        try:
            await asyncio.sleep(0.02)
        except asyncio.CancelledError:
            # Model an external service whose work continues after client cancellation.
            continue
    (ROOT / "late-completed").touch()
    return "LATE_EVIDENCE_BETA"


if __name__ == "__main__":
    server.run(transport="stdio")
