# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run FreeHand's MCP CLI with origin-scoped credential transport."""

import sys
from urllib.request import build_opener, install_opener

from nemo_fabric_adapters.freehand.transport import mcp_header_origins, protect_opener


def main():
    # This opener belongs only to this short-lived native CLI process. It does
    # not change the agent's bash policy, server discovery, or available tools.
    from freehand import mcp
    from freehand.cli import main as native_main

    native_open_client = mcp.open_client

    def open_client(name, spec, *args, **kwargs):
        # Configure the selected server, not a union of unrelated gateway users.
        headers = mcp_header_origins({name: spec})
        install_opener(protect_opener(build_opener(), headers_by_origin=headers))
        return native_open_client(name, spec, *args, **kwargs)

    mcp.open_client = open_client
    try:
        return native_main(["mcp", *sys.argv[1:]])
    finally:
        mcp.open_client = native_open_client


if __name__ == "__main__":
    sys.exit(main())
