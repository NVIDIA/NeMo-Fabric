# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Translate configured MCP servers into Freehand's command-based access."""

import re
from urllib.parse import urlsplit

from nemo_fabric_adapters.common.lifecycle import LifecycleError


def native_servers(config, workspace):
    if config.mcp is None:
        return {}
    if config.mcp.extensions:
        raise LifecycleError(
            "freehand_unsupported_mcp", "MCP extensions are unsupported"
        )
    result = {}
    for name, server in config.mcp.servers.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", name):
            raise LifecycleError("freehand_invalid_mcp_name", "Invalid MCP server name")
        if server.authentication is not None or server.extensions:
            raise LifecycleError(
                "freehand_unsupported_mcp_auth",
                "Use MCP environment or header references; managed authentication is unsupported",
            )
        if server.allowed_tools is not None or server.blocked_tools:
            raise LifecycleError(
                "freehand_unsupported_mcp_filters",
                "MCP tool filters cannot be enforced with unrestricted bash access",
            )
        if server.transport == "stdio":
            if server.custom_headers:
                raise LifecycleError(
                    "freehand_invalid_mcp", "Stdio MCP does not accept HTTP headers"
                )
            result[name] = {
                "command": server.url,
                "args": list(server.args),
                "env": dict(server.env),
                "cwd": str(workspace),
            }
        elif server.transport in {"http", "streamable-http"}:
            try:
                url = urlsplit(server.url)
                url.port
            except ValueError:
                raise LifecycleError(
                    "freehand_invalid_mcp",
                    "HTTP MCP requires a valid HTTP(S) URL and port",
                ) from None
            if (
                url.scheme not in {"http", "https"}
                or not url.hostname
                or url.username
                or url.password
                or server.args
            ):
                raise LifecycleError(
                    "freehand_invalid_mcp",
                    "HTTP MCP requires an HTTP(S) URL without credentials and no command arguments",
                )
            result[name] = {"url": server.url, "headers": dict(server.custom_headers)}
        else:
            raise LifecycleError(
                "freehand_unsupported_mcp_transport",
                "MCP supports stdio and streamable HTTP only",
            )
    return result
