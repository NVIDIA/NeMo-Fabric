# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run FreeHand's MCP CLI with origin-scoped credential transport."""

import sys
from urllib.request import build_opener, install_opener

from nemo_fabric_adapters.freehand.transport import mcp_header_origins, protect_opener


def main():
    # This opener belongs only to this short-lived native CLI process. It does
    # not change the agent's bash policy, server discovery, or available tools.
    from freehand import mcp, session
    from freehand.cli import main as native_main

    headers = mcp_header_origins(mcp.servers(session.load_settings()))
    install_opener(protect_opener(build_opener(), headers_by_origin=headers))

    return native_main(["mcp", *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
