# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run FreeHand's native MCP CLI with credential transport protection.

The adapter advertises this entry point to the model for MCP access through
bash. Discovery and tool calls delegate to FreeHand's existing MCP command;
this wrapper adds no tool filtering or separate MCP client. For HTTP servers,
it prevents cross-origin credential forwarding and sends credentialed local
HTTP requests directly rather than through a proxy.

The wrapper temporarily patches FreeHand's internal Http constructor inside
this CLI process, so it depends on the pinned FreeHand runtime's internal API.
"""

import sys
from urllib.request import build_opener, install_opener

from nemo_fabric_adapters.freehand.transport import mcp_header_origins, protect_opener


def main():
    # This opener belongs only to this short-lived native CLI process. It does
    # not change the agent's bash policy, server discovery, or available tools.
    from freehand import mcp
    from freehand.cli import main as native_main

    native_http_init = mcp.Http.__init__

    def http_init(client, spec):
        native_http_init(client, spec)
        # Cover every native HTTP client, including the CLI's daemon path.
        headers = mcp_header_origins({"selected": spec})
        install_opener(protect_opener(build_opener(), headers_by_origin=headers))

    mcp.Http.__init__ = http_init
    try:
        return native_main(["mcp", *sys.argv[1:]])
    finally:
        mcp.Http.__init__ = native_http_init


if __name__ == "__main__":
    sys.exit(main())
