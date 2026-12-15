# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from nemo_fabric_adapter_contract import models as contract
from nemo_fabric_adapters.common.lifecycle import LifecycleError
from nemo_fabric_adapters.freehand.mcp import native_servers


def test_native_stdio_configuration(tmp_path):
    server = contract.AgentMcpServerConfig(
        transport="stdio",
        url="python",
        args=["server.py"],
        env={"TOKEN": "${TEST_TOKEN}"},
    )
    config = contract.AgentConfig(mcp=contract.AgentMcpConfig(servers={"test": server}))
    spec = native_servers(config, tmp_path)["test"]
    assert spec == {
        "command": "python",
        "args": ["server.py"],
        "env": {"TOKEN": "${TEST_TOKEN}"},
        "cwd": str(tmp_path),
    }
    assert "persistent" not in spec


@pytest.mark.parametrize("transport", ["streamable-http", "http"])
def test_native_http_configuration(tmp_path, transport):
    server = contract.AgentMcpServerConfig(
        transport=transport,
        url="https://example.invalid/mcp",
        custom_headers={"Authorization": "Bearer ${TEST_TOKEN}"},
    )
    config = contract.AgentConfig(mcp=contract.AgentMcpConfig(servers={"test": server}))
    assert native_servers(config, tmp_path)["test"] == {
        "url": server.url,
        "headers": {"Authorization": "Bearer ${TEST_TOKEN}"},
    }


@pytest.mark.parametrize(
    "options",
    [
        {"transport": "sse"},
        {"allowed_tools": []},
        {"blocked_tools": ["delete"]},
        {"transport": "http", "url": "file:///private"},
        {"transport": "http", "url": "https://user:password@example.invalid"},
        {"custom_headers": {"Authorization": "unsupported-stdio-header"}},
    ],
)
def test_unsupported_mcp_configuration(tmp_path, options):
    server = contract.AgentMcpServerConfig.from_mapping(
        {"transport": "stdio", "url": "python", **options}
    )
    config = contract.AgentConfig(mcp=contract.AgentMcpConfig(servers={"test": server}))
    with pytest.raises(LifecycleError):
        native_servers(config, tmp_path)


@pytest.mark.parametrize(
    "url",
    [
        "http://[invalid/mcp",
        "http://example.test:invalid/mcp",
        "http://example.test:65536/mcp",
    ],
)
def test_malformed_http_url_has_actionable_error(tmp_path, url):
    config = contract.AgentConfig(
        mcp=contract.AgentMcpConfig(
            servers={
                "docs": contract.AgentMcpServerConfig(
                    transport="streamable-http", url=url
                )
            }
        )
    )
    with pytest.raises(LifecycleError) as error:
        native_servers(config, tmp_path)
    assert error.value.code == "freehand_invalid_mcp"


@pytest.mark.parametrize(
    "target,valid",
    [("https://docs.example/mcp", True), ("http://docs.example/mcp", False)],
)
def test_late_bound_http_url_is_checked_after_resolution(tmp_path, target, valid):
    import os

    os.environ["MCP_TEST_URL"] = target
    server = contract.AgentMcpServerConfig(
        transport="streamable-http",
        url="${MCP_TEST_URL}",
        custom_headers={"Authorization": "Bearer ${TEST_TOKEN}"},
    )
    config = contract.AgentConfig(mcp=contract.AgentMcpConfig(servers={"docs": server}))
    if valid:
        assert native_servers(config, tmp_path)["docs"]["url"] == target
    else:
        with pytest.raises(LifecycleError):
            native_servers(config, tmp_path)
