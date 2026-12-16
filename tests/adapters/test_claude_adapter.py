# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import tomllib
from collections.abc import AsyncIterator
from collections.abc import Callable
from pathlib import Path
from typing import Any
from typing import get_args
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import jsonschema
import pytest
from claude_agent_sdk import AssistantMessage
from claude_agent_sdk import ClaudeAgentOptions
from claude_agent_sdk import ClaudeSDKError
from claude_agent_sdk import CLIConnectionError
from claude_agent_sdk import CLIJSONDecodeError
from claude_agent_sdk import CLINotFoundError
from claude_agent_sdk import ConversationResetMessage
from claude_agent_sdk import Message
from claude_agent_sdk import ProcessError
from claude_agent_sdk import ResultMessage
from claude_agent_sdk import SystemMessage
from claude_agent_sdk import TextBlock
from claude_agent_sdk._errors import MessageParseError
from claude_agent_sdk.types import EffortLevel
from nemo_fabric_adapter_contract.models import AgentConfig
from nemo_fabric_adapter_contract.models import AgentRunRequest
from nemo_fabric_adapter_contract.models import AgentRunResult
from nemo_fabric_adapter_contract.models import AgentRunStatus
from nemo_fabric_adapter_contract.models import RuntimeContext
from nemo_fabric_adapters.claude import adapter

ROOT = Path(__file__).resolve().parents[2]
ANTHROPIC_AUTH_ENV_NAMES = {
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_CONFIG_DIR",
    "ANTHROPIC_FEDERATION_RULE_ID",
    "ANTHROPIC_IDENTITY_TOKEN",
    "ANTHROPIC_IDENTITY_TOKEN_FILE",
    "ANTHROPIC_ORGANIZATION_ID",
    "ANTHROPIC_PROFILE",
    "ANTHROPIC_SERVICE_ACCOUNT_ID",
    "ANTHROPIC_WORKSPACE_ID",
}

DETAILED_TOKEN_USAGE_KEY = "nemo_fabric.detailed_token_usage.v1"


def lifecycle_invocation(
    payload: dict[str, Any],
) -> tuple[AgentRunRequest, RuntimeContext]:
    request = {
        key: value for key, value in payload["request"].items() if key != "request_id"
    }
    return AgentRunRequest.from_mapping(request), runtime_context(payload)


def result_view(result: AgentRunResult) -> dict[str, Any]:
    assert isinstance(result, AgentRunResult)
    output = dict(result.output)
    raw_usage = output.get("usage")
    if isinstance(raw_usage, dict) and any(
        name in raw_usage for name in ("input_tokens", "output_tokens", "total_tokens")
    ):
        assert result.usage is not None
    output["failed"] = result.status is AgentRunStatus.FAILED
    output["error"] = None if result.error is None else result.error.to_mapping()
    return output


def agent_config(payload: dict[str, Any]) -> AgentConfig:
    return AgentConfig.from_mapping(payload["config"])


def runtime_context(payload: dict[str, Any]) -> RuntimeContext:
    return RuntimeContext.from_mapping(
        {**payload["runtime_context"], "request_id": payload["request"]["request_id"]}
    )


def build_options(payload: dict[str, Any], *, relay=None) -> ClaudeAgentOptions:
    return adapter.build_options(
        agent_config(payload),
        runtime_context(payload),
        payload["base_dir"],
        relay=relay,
    )


def prepare_claude_relay(payload: dict[str, Any]):
    config = agent_config(payload)
    return adapter.prepare_claude_relay(
        payload["agent_name"],
        adapter._selected_model_config(config),
        runtime_context(payload),
        payload["base_dir"],
        settings=adapter._settings(config),
    )


def lifecycle_start(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        **payload,
        "config": agent_config(payload),
        "runtime_context": {
            **payload["runtime_context"],
            "request_id": (payload.get("request") or {}).get("request_id", "request-1"),
        },
        "request": None,
    }


def install_fake_client(
    monkeypatch: pytest.MonkeyPatch,
    response_factory: Callable[[MagicMock], AsyncIterator[Message]],
) -> list[MagicMock]:
    """Replace ClaudeSDKClient with mocks that stream the given responses."""
    clients: list[MagicMock] = []
    client_type = adapter.ClaudeSDKClient

    def build_client(options: ClaudeAgentOptions) -> MagicMock:
        client = MagicMock(spec=client_type)
        client.options = options
        client.prompts = []
        client.connect = AsyncMock()
        client.query = AsyncMock(side_effect=client.prompts.append)
        client.receive_response.side_effect = lambda: response_factory(client)
        client.disconnect = AsyncMock()
        client.interrupt = AsyncMock()
        client.get_mcp_status = AsyncMock(return_value={"mcpServers": []})
        clients.append(client)
        return client

    monkeypatch.setattr(adapter, "ClaudeSDKClient", build_client)
    return clients


def test_claude_descriptor_is_narrow_and_versioned():
    descriptor_path = (
        ROOT / "adapters" / "python" / "claude" / "claude.fabric-adapter.json"
    )
    descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))

    assert descriptor["settings_schema"]["properties"]["reasoning_effort"][
        "enum"
    ] == list(get_args(EffortLevel))
    assert descriptor == {
        "maintenance": {
            "tier": 0,
            "status": "Maintained",
            "maintainers": [
                {
                    "name": "Ajay Thorve",
                    "email": "athorve@nvidia.com",
                    "github": "AjayThorve",
                }
            ],
        },
        "contract_version": "fabric.adapter/v1alpha2",
        "adapter_id": "nvidia.fabric.claude",
        "adapter_kind": "python",
        "runner": {
            "module": "nemo_fabric_adapters.claude.adapter",
        },
        "model_schema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "provider": {"type": "string", "minLength": 1},
                "model": {"type": "string", "minLength": 1},
                "temperature": {"type": "number"},
                "api_key_env": {"type": "string", "minLength": 1},
                "base_url": {"type": "string", "minLength": 1},
                "settings": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
            "required": ["provider", "model"],
            "if": {
                "properties": {"provider": {"const": "anthropic"}},
                "required": ["provider"],
            },
            "else": {
                "required": ["base_url", "api_key_env"],
            },
            "additionalProperties": False,
        },
        "settings_schema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "insecure_http_model_hosts": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 253,
                        "anyOf": [
                            {
                                "pattern": "^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*\\.?$"
                            },
                            {
                                "pattern": "^[0-9A-Fa-f:.]*:[0-9A-Fa-f:.]*$",
                                "format": "ipv6",
                            },
                        ],
                    },
                    "uniqueItems": True,
                    "description": "Hosts trusted for credential-free HTTP model forwarding through NeMo Relay "
                    ">=0.11.0; no schemes, ports, paths, wildcards, brackets, or zone "
                    "identifiers.",
                },
                "setting_sources": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["user", "project", "local"],
                    },
                    "default": [],
                    "description": "Claude settings scopes to load.",
                },
                "reasoning_effort": {
                    "type": "string",
                    "enum": ["low", "medium", "high", "xhigh", "max"],
                    "description": "Claude reasoning effort. Omit to preserve the harness default.",
                },
                "max_budget_usd": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "description": (
                        "Maximum amount in US dollars that Claude may spend during "
                        "one invocation."
                    ),
                },
                "max_buffer_size": {
                    "type": "integer",
                    "minimum": 1,
                    "description": (
                        "Size limit the Claude Agent SDK applies to one JSON "
                        "message from Claude Code. Omit to use the SDK default."
                    ),
                },
                "permission_mode": {
                    "type": "string",
                    "enum": [
                        "default",
                        "acceptEdits",
                        "bypassPermissions",
                        "plan",
                        "dontAsk",
                        "auto",
                    ],
                    "description": "Claude permission handling mode.",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
        "extension_schemas": {
            "usage": {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": {
                    "nemo_fabric.detailed_token_usage.v1": {
                        "type": "object",
                        "properties": {
                            "input_tokens": {"type": "integer", "minimum": 0},
                            "cached_input_tokens": {"type": "integer", "minimum": 0},
                            "cache_write_input_tokens": {
                                "type": "integer",
                                "minimum": 0,
                            },
                            "input_tokens_include_cache": {"type": "boolean"},
                            "output_tokens": {"type": "integer", "minimum": 0},
                            "output_tokens_include_reasoning": {"type": "boolean"},
                        },
                        "additionalProperties": False,
                    }
                },
                "additionalProperties": False,
            },
            "run_error": {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": {
                    "subtype": {"type": "string"},
                    "api_error_status": {"type": "integer"},
                    "exit_code": {"type": "integer"},
                    "timeout_seconds": {"type": "number", "minimum": 0},
                },
                "additionalProperties": False,
            },
        },
        "config": {
            "accepts": [
                "models",
                "models.base_url",
                "instructions.system",
                "runtime.max_turns",
                "tools.enabled",
                "tools.blocked",
                "mcp",
                "skills",
            ],
            "system_instruction_modes": ["replace", "append"],
        },
        "telemetry": {
            "providers": {
                "relay": {
                    "outputs": ["atif", "otel", "openinference"],
                    "integration_modes": ["hooks", "gateway"],
                }
            }
        },
        "capabilities": {"metadata": {"health_checks": ["live", "active", "ready"]}},
    }


@pytest.fixture(name="claude_payload")
def claude_payload_fixture(tmp_path, deadline_millis) -> dict[str, Any]:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    skill_path = tmp_path / "skills" / "review"
    skill_path.mkdir(parents=True)
    (skill_path / "SKILL.md").write_text("# Review\n", encoding="utf-8")
    return {
        "agent_name": "claude-test",
        "base_dir": str(tmp_path),
        "config": {
            "harness": {
                "settings": {
                    "permission_mode": "dontAsk",
                    "max_budget_usd": 1.5,
                    "max_buffer_size": 33554432,
                    "setting_sources": [],
                },
            },
            "instructions": {
                "system": {"content": "Review carefully.", "mode": "replace"}
            },
            "runtime": {"max_turns": 4},
            "models": {
                "default": {
                    "provider": "anthropic",
                    "model": "anthropic/claude-test-model",
                    "api_key_env": "ANTHROPIC_API_KEY",
                }
            },
            "tools": {"blocked": ["Bash"]},
            "skills": {"paths": [str(skill_path)]},
            "mcp": {
                "servers": {
                    "repo": {
                        "transport": "stdio",
                        "url": "repo-mcp",
                        "args": ["--root", ".", "--config", "repo config.json"],
                        "env": {"REPO_MCP_MODE": "mcp-secret-value"},
                    },
                    "docs": {
                        "transport": "streamable-http",
                        "url": "https://mcp.example.test",
                    },
                }
            },
        },
        "runtime_context": {
            "deadline_millis": deadline_millis,
            "runtime_id": "runtime-claude-1",
            "invocation_id": "invocation-1",
            "environment": {
                "environment_id": "environment-claude-1",
                "provider": "local",
                "control_location": "in_env_control",
                "ownership": "caller_owned",
                "workspace": str(workspace),
                "env": {"ANTHROPIC_API_KEY": "configured-secret"},
            },
            "artifacts": {"root": str(tmp_path / "artifacts"), "artifacts": []},
        },
        "request": {"request_id": "request-1", "input": "Inspect the patch"},
        "capability_plan": {
            "native": {
                "tools_configured": True,
                "mcp_servers": {
                    "repo": {
                        "transport": "stdio",
                        "url": "repo-mcp",
                        "args": ["--root", ".", "--config", "repo config.json"],
                        "env": {"REPO_MCP_MODE": "mcp-secret-value"},
                        "exposure": "harness_native",
                    },
                    "docs": {
                        "transport": "streamable-http",
                        "url": "https://mcp.example.test",
                        "exposure": "harness_native",
                    },
                },
                "skill_paths": [str(skill_path)],
            }
        },
    }


def test_build_options_maps_normalized_capabilities_and_claude_settings(claude_payload):
    options = build_options(claude_payload)
    assert options.cwd == Path(
        claude_payload["runtime_context"]["environment"]["workspace"]
    )
    assert options.model == "claude-test-model"
    assert options.system_prompt == "Review carefully."
    assert options.tools is None
    assert options.allowed_tools == []
    assert options.disallowed_tools == ["Bash"]
    assert options.hooks is not None
    assert options.permission_mode == "dontAsk"
    assert options.max_turns == 4
    assert options.max_budget_usd == 1.5
    assert options.max_buffer_size == 33554432
    assert options.setting_sources == []
    assert options.skills == "all"
    assert len(options.plugins) == 1
    plugin_path = Path(options.plugins[0]["path"])
    assert options.plugins[0]["type"] == "local"
    assert json.loads((plugin_path / ".claude-plugin" / "plugin.json").read_text()) == {
        "description": "Skills provided by NeMo Fabric",
        "name": "nemo-fabric-skills",
        "version": "1.0.0",
    }
    assert (plugin_path / "skills" / "review" / "SKILL.md").read_text() == "# Review\n"
    assert options.strict_mcp_config is True
    assert isinstance(options.mcp_servers, Path)
    if os.name != "nt":
        assert options.mcp_servers.stat().st_mode & 0o777 == 0o600
        assert options.mcp_servers.parent.stat().st_mode & 0o777 == 0o700
    serialized_mcp = options.mcp_servers.read_text(encoding="utf-8")
    assert "mcp-secret-value" not in serialized_mcp
    mcp_config = json.loads(serialized_mcp)
    projected_value = mcp_config["mcpServers"]["repo"]["env"]["REPO_MCP_MODE"]
    assert projected_value.startswith("${NEMO_FABRIC_CLAUDE_MCP_")
    assert projected_value.endswith("}")
    projected_name = projected_value[2:-1]
    assert options.env[projected_name] == "mcp-secret-value"
    assert mcp_config == {
        "mcpServers": {
            "docs": {"type": "http", "url": "https://mcp.example.test"},
            "repo": {
                "type": "stdio",
                "command": "repo-mcp",
                "args": ["--root", ".", "--config", "repo config.json"],
                "env": {"REPO_MCP_MODE": projected_value},
            },
        }
    }
    assert "NEMO_RELAY_GATEWAY_URL" not in options.env
    assert "ANTHROPIC_BASE_URL" not in options.env


def test_build_options_appends_to_claude_preset_system_prompt(claude_payload):
    claude_payload["config"]["instructions"]["system"]["mode"] = "append"

    options = build_options(claude_payload)

    assert options.system_prompt == {
        "type": "preset",
        "preset": "claude_code",
        "append": "Review carefully.",
    }


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
def test_build_options_passes_native_effort(claude_payload, effort):
    claude_payload["config"]["harness"]["settings"]["reasoning_effort"] = effort

    assert build_options(claude_payload).effort == effort


def test_build_options_keeps_harness_effort_default_when_omitted(claude_payload):
    assert build_options(claude_payload).effort is None


@pytest.mark.parametrize("effort", [None, True, 1, [], {}, "", "unknown", "ultra"])
def test_build_options_rejects_effort_before_staging(
    claude_payload, monkeypatch, effort
):
    claude_payload["config"]["harness"]["settings"]["reasoning_effort"] = effort
    stage_skills = MagicMock()
    stage_mcp = MagicMock()
    monkeypatch.setattr(adapter, "_stage_skill_plugin", stage_skills)
    monkeypatch.setattr(adapter, "_stage_mcp_config", stage_mcp)

    with pytest.raises(
        adapter.AdapterConfigError, match="^reasoning_effort is invalid$"
    ) as caught:
        build_options(claude_payload)

    assert caught.value.code == "claude_invalid_configuration"
    stage_skills.assert_not_called()
    stage_mcp.assert_not_called()


def test_build_options_keeps_sdk_buffer_default_when_omitted(claude_payload):
    del claude_payload["config"]["harness"]["settings"]["max_buffer_size"]

    assert build_options(claude_payload).max_buffer_size is None


@pytest.mark.parametrize(
    "authentication",
    [
        {"type": "oauth2"},
        {
            "type": "service_account",
            "client_id": "client",
            "client_secret_env": "CLIENT_SECRET",
            "token_url": "https://auth.example.test/token",
        },
    ],
)
def test_claude_rejects_mcp_authentication(claude_payload, authentication):
    server = claude_payload["config"]["mcp"]["servers"]["docs"]
    server["authentication"] = authentication

    with pytest.raises(
        adapter.AdapterConfigError, match="not supported by Claude"
    ) as caught:
        build_options(claude_payload)

    assert caught.value.code == "claude_invalid_configuration"


def test_claude_maps_mcp_custom_headers(claude_payload, monkeypatch):
    server = claude_payload["config"]["mcp"]["servers"]["docs"]
    server["custom_headers"] = {
        "X-Tenant": "${FABRIC_TEST_MCP_HEADER}",
        "X-Windows": "%FABRIC_TEST_WINDOWS_HEADER%",
    }
    monkeypatch.setenv("FABRIC_TEST_MCP_HEADER", "fabric")
    monkeypatch.setenv("FABRIC_TEST_WINDOWS_HEADER", "windows")

    options = build_options(claude_payload)
    mcp_servers = json.loads(options.mcp_servers.read_text(encoding="utf-8"))[
        "mcpServers"
    ]

    tenant_reference = mcp_servers["docs"]["headers"]["X-Tenant"]
    windows_reference = mcp_servers["docs"]["headers"]["X-Windows"]
    assert tenant_reference.startswith("${NEMO_FABRIC_CLAUDE_MCP_")
    assert windows_reference.startswith("${NEMO_FABRIC_CLAUDE_MCP_")
    assert options.env[tenant_reference[2:-1]] == "fabric"
    assert options.env[windows_reference[2:-1]] == "windows"
    assert options.env["FABRIC_TEST_MCP_HEADER"] == ""
    assert options.env["FABRIC_TEST_WINDOWS_HEADER"] == ""


async def test_claude_invoke_passes_remaining_budget_to_query(
    claude_payload, monkeypatch
):
    """Claude Code invoke passes remaining budget to query."""
    runtime = adapter.ClaudeRuntime()
    runtime._agent_config = agent_config(claude_payload)
    runtime._fabric_runtime_id = claude_payload["runtime_context"]["runtime_id"]
    runtime._client = MagicMock(spec=adapter.ClaudeSDKClient)
    runtime._client.get_mcp_status.return_value = {"mcpServers": []}
    run_query = AsyncMock(return_value={"completed": False})
    monkeypatch.setattr(runtime, "_run_query", run_query)
    remaining_timeout = MagicMock(return_value=7.0)
    monkeypatch.setattr(adapter, "_remaining_timeout", remaining_timeout)
    loop = asyncio.get_running_loop()
    before = loop.time()

    await runtime.invoke(*lifecycle_invocation(claude_payload))

    after = loop.time()
    invocation_deadline = remaining_timeout.call_args.args[0]
    expected_timeout = (
        claude_payload["runtime_context"]["deadline_millis"] / 1000 - time.time()
    )
    assert (
        before + expected_timeout - 0.1
        <= invocation_deadline
        <= after + expected_timeout + 0.1
    )
    # The query and the MCP status read after it share the invocation deadline.
    assert remaining_timeout.call_args_list == [
        ((invocation_deadline,),),
        ((invocation_deadline,),),
    ]
    assert run_query.await_args.args[2] == 7.0


@pytest.mark.parametrize("deadline_expires", [True, False])
async def test_claude_invocation_deadline_interrupts_and_invalidates_client(
    deadline_expires,
):
    runtime = adapter.ClaudeRuntime()
    client = MagicMock(spec=adapter.ClaudeSDKClient)

    async def block(prompt):
        await asyncio.Event().wait()

    # An SDK timeout before Fabric's deadline is not invocation expiry.
    client.query.side_effect = (
        block if deadline_expires else TimeoutError("raw deadline secret")
    )
    runtime._client = client

    output = await runtime._run_query(client, "test", 0.01 if deadline_expires else 60)

    assert output["failed"] is True
    assert output["error"]["code"] == (
        "timeout" if deadline_expires else "claude_timed_out"
    )
    assert runtime._unusable is True
    client.interrupt.assert_awaited_once()
    assert "secret" not in json.dumps(output)


async def test_tool_policy_hooks_gate_built_in_and_mcp_tools(claude_payload):
    claude_payload["config"]["tools"] = {
        "enabled": ["Read", "Edit"],
        "blocked": ["Bash"],
    }

    options = build_options(claude_payload)

    assert options.tools == ["Read", "Edit"]
    assert options.allowed_tools == ["Read", "Edit"]
    assert options.hooks is not None
    hook = options.hooks["PreToolUse"][0].hooks[0]
    for tool_name in ("Read", "Edit"):
        assert await hook({"tool_name": tool_name}, None, {"signal": None}) == {}
    for tool_name in ("Bash", "mcp__repo__search"):
        output = await hook(
            {"tool_name": tool_name},
            None,
            {"signal": None},
        )
        assert output["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_enabled_tools_do_not_populate_allowed_tools_in_default_mode(claude_payload):
    claude_payload["config"]["harness"]["settings"]["permission_mode"] = "default"
    claude_payload["config"]["tools"] = {"enabled": ["Read"], "blocked": []}

    options = build_options(claude_payload)

    assert options.permission_mode == "default"
    assert options.tools == ["Read"]
    assert options.allowed_tools == []


@pytest.fixture(name="relay_payload")
def relay_payload_fixture(claude_payload, tmp_path) -> dict[str, Any]:
    relay_intent_path = tmp_path / "relay-config.json"
    relay_intent_path.write_text(
        json.dumps(
            {
                "relay": {
                    "config": {
                        "version": 4,
                        "atof": {"enabled": True},
                        "atif": {"enabled": True},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    os.environ["FABRIC_RELAY_CONFIG_PATH"] = str(relay_intent_path)
    claude_payload["runtime_context"]["telemetry"] = {
        "relay_enabled": True,
        "metadata": {"telemetry_providers": ["relay"]},
    }
    return claude_payload


def test_prepare_claude_relay_writes_gateway_config_and_complete_hook_plugin(
    relay_payload, monkeypatch, tmp_path
):
    relay_payload["config"]["models"]["default"].update(
        {
            "provider": "acme",
            "base_url": "https://acme.example/v1/",
        }
    )
    executable = tmp_path / "bin" / "nemo-relay"
    executable.parent.mkdir()
    executable.touch()
    monkeypatch.setattr(
        adapter.relay_gateway,
        "resolve_relay_command",
        MagicMock(return_value=executable),
    )
    monkeypatch.setattr(
        adapter.relay_gateway,
        "find_available_tcp_port",
        MagicMock(return_value=43210),
    )
    monkeypatch.setattr(
        adapter.relay_gateway,
        "relay_cli_contract",
        MagicMock(
            return_value=adapter.relay_gateway.RelayCliContract(version=(0, 7, 2))
        ),
    )

    relay = prepare_claude_relay(relay_payload)

    assert relay is not None
    assert relay.gateway.executable == executable
    assert relay.gateway.bind == "127.0.0.1:43210"
    assert relay.gateway.url == "http://127.0.0.1:43210"
    assert relay.gateway.log_path == relay.gateway.config_path.parent / "gateway.log"
    assert relay.gateway.anthropic_base_url == "https://acme.example"
    with relay.gateway.config_path.open("rb") as stream:
        assert tomllib.load(stream) == {"agents": {"claude": {"command": "claude"}}}
    with (relay.gateway.config_path.parent / "plugins.toml").open("rb") as stream:
        plugin_config = tomllib.load(stream)
    assert plugin_config["components"][0]["kind"] == "observability"
    assert plugin_config["components"][0]["config"]["version"] == 4
    assert relay.plugin_config["components"][0]["config"]["version"] == 4

    manifest = json.loads(
        (relay.plugin_path / ".claude-plugin" / "plugin.json").read_text(
            encoding="utf-8"
        )
    )
    hooks = json.loads(
        (relay.plugin_path / "hooks" / "hooks.json").read_text(encoding="utf-8")
    )["hooks"]
    assert manifest["name"] == "nemo-fabric-relay"
    assert set(hooks) == {
        "SessionStart",
        "UserPromptSubmit",
        "UserPromptExpansion",
        "PreToolUse",
        "PostToolUse",
        "PostToolUseFailure",
        "SubagentStart",
        "SubagentStop",
        "Notification",
        "Stop",
        "PreCompact",
        "PostCompact",
        "SessionEnd",
        "StopFailure",
    }
    executable_arg = str(executable)
    if sys.platform == "win32":
        executable_arg = executable_arg.replace("\\", "/")
        executable_arg = f'"{executable_arg}"'
    assert hooks["SessionStart"][0] == {
        "hooks": [
            {
                "type": "command",
                "command": f"{executable_arg} hook-forward claude --fail-open",
                "timeout": 45,
            }
        ]
    }
    assert "PermissionRequest" not in hooks


def test_prepare_claude_relay_rejects_v2_observability_config(
    relay_payload, monkeypatch, tmp_path
):
    relay_intent_path = Path(os.environ["FABRIC_RELAY_CONFIG_PATH"])
    relay_intent_path.write_text(
        json.dumps({"relay": {"config": {"version": 2}}}),
        encoding="utf-8",
    )
    executable = tmp_path / "nemo-relay"
    executable.touch()
    monkeypatch.setattr(
        adapter.relay_gateway,
        "resolve_relay_command",
        MagicMock(return_value=executable),
    )
    monkeypatch.setattr(
        adapter.relay_gateway,
        "relay_cli_contract",
        MagicMock(
            return_value=adapter.relay_gateway.RelayCliContract(version=(0, 7, 2))
        ),
    )

    with pytest.raises(adapter.AdapterRelayError) as caught:
        prepare_claude_relay(relay_payload)

    assert caught.value.code == "claude_relay_configuration_failed"
    assert isinstance(caught.value.__cause__, ValueError)
    assert str(caught.value.__cause__) == (
        "unsupported NeMo Relay observability config version 2; expected version 4"
    )


def test_build_options_adds_relay_plugin_and_gateway_environment(
    relay_payload, monkeypatch, tmp_path
):
    executable = tmp_path / "nemo-relay"
    executable.touch()
    monkeypatch.setattr(
        adapter.relay_gateway,
        "resolve_relay_command",
        MagicMock(return_value=executable),
    )
    monkeypatch.setattr(
        adapter.relay_gateway,
        "find_available_tcp_port",
        MagicMock(return_value=43210),
    )
    monkeypatch.setattr(
        adapter.relay_gateway,
        "relay_cli_contract",
        MagicMock(
            return_value=adapter.relay_gateway.RelayCliContract(version=(0, 7, 2))
        ),
    )
    relay = prepare_claude_relay(relay_payload)

    options = build_options(relay_payload, relay=relay)

    assert options.env["NEMO_RELAY_GATEWAY_URL"] == relay.gateway.url
    assert options.env["ANTHROPIC_BASE_URL"] == relay.gateway.url
    assert len(options.plugins) == 2
    assert Path(options.plugins[1]["path"]) == relay.plugin_path
    assert (
        Path(options.plugins[0]["path"]) / "skills" / "review" / "SKILL.md"
    ).exists()


@pytest.mark.parametrize(
    "logging_environment",
    [
        {
            "NEMO_RELAY_LOG": "debug",
            "NEMO_RELAY_LOG_STDERR": "true",
            "NEMO_RELAY_LOG_STDERR_FORMAT": "jsonl",
        },
        {"NEMO_RELAY_LOG_CONFIG_PATH": "/etc/relay/logging.toml"},
    ],
)
def test_build_options_relay_logging_environment_set_forwards_parent_values(
    relay_payload, tmp_path, logging_environment
):
    # Relay rejects an empty logging variable, so a blanked value makes every
    # Claude hook fail before it reaches the gateway.
    os.environ.update(logging_environment)
    os.environ["NEMO_RELAY_CLIENT_TOKEN"] = "parent-route-token"
    os.environ["FABRIC_UNRELATED_SECRET"] = "do-not-forward"

    options = build_options(relay_payload, relay=relay_settings(tmp_path, {}))

    forwarded_logging_environment = {
        name: options.env[name] for name in logging_environment
    }
    assert forwarded_logging_environment == logging_environment
    assert options.env["NEMO_RELAY_CLIENT_TOKEN"] == ""
    assert options.env["FABRIC_UNRELATED_SECRET"] == ""


def test_build_options_does_not_enable_skills_for_relay_plugin_alone(
    relay_payload, tmp_path
):
    relay_payload["config"]["skills"]["paths"] = []
    relay = adapter.ClaudeRelaySettings(
        gateway=adapter.relay_gateway.RelayGatewayLaunch(
            executable=tmp_path / "nemo-relay",
            config_path=tmp_path / "relay-config" / "config.toml",
            bind="127.0.0.1:43210",
            url="http://127.0.0.1:43210",
            log_path=tmp_path / "relay-config" / "gateway.log",
        ),
        plugin_config={"version": 1, "components": []},
        plugin_path=tmp_path / "relay-plugin",
    )

    options = build_options(relay_payload, relay=relay)

    assert options.tools is None
    assert options.skills is None
    assert options.plugins == [{"type": "local", "path": str(relay.plugin_path)}]


def test_build_options_maps_blocked_tools_to_disallowed_tools(claude_payload):
    claude_payload["config"]["tools"] = {"blocked": ["Bash", "WebFetch"]}

    options = build_options(claude_payload)

    assert options.tools is None
    assert options.disallowed_tools == ["Bash", "WebFetch"]


def test_build_options_rejects_skill_path_without_skill_manifest(claude_payload):
    skill_path = Path(claude_payload["config"]["skills"]["paths"][0])
    (skill_path / "SKILL.md").unlink()

    with pytest.raises(adapter.AdapterConfigError, match=r"SKILL\.md"):
        build_options(claude_payload)


def test_runtime_context_validation_uses_lifecycle_error():
    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        adapter._runtime_context({"runtime_context": {}})

    assert caught.value.code == "claude_invalid_runtime_context"


def test_build_options_maps_custom_provider_to_claude_gateway_environment(
    claude_payload,
):
    model = claude_payload["config"]["models"]["default"]
    model.update(
        {
            "provider": "acme",
            "model": "aws/anthropic/claude-opus-4-5",
            "api_key_env": "ACME_API_KEY",
            "base_url": "https://acme.example/v1/",
        }
    )
    claude_payload["runtime_context"]["environment"]["env"].pop("ANTHROPIC_API_KEY")
    os.environ["ACME_API_KEY"] = "acme-secret"

    options = build_options(claude_payload)

    assert options.model == "aws/anthropic/claude-opus-4-5"
    assert options.env["ANTHROPIC_BASE_URL"] == "https://acme.example"
    assert options.env["ANTHROPIC_API_KEY"] == "acme-secret"
    assert options.env["ANTHROPIC_AUTH_TOKEN"] == ""


def test_build_options_requires_custom_provider_api_key_env(
    claude_payload,
):
    model = claude_payload["config"]["models"]["default"]
    model.update(
        {
            "provider": "acme",
            "model": "aws/anthropic/claude-opus-4-5",
            "base_url": "https://acme.example/v1",
        }
    )
    model.pop("api_key_env")
    claude_payload["runtime_context"]["environment"]["env"].pop("ANTHROPIC_API_KEY")

    with pytest.raises(adapter.AdapterConfigError, match="api_key_env is required"):
        build_options(claude_payload)


def test_build_options_requires_custom_provider_credential(claude_payload):
    model = claude_payload["config"]["models"]["default"]
    model.update(
        {
            "provider": "acme",
            "model": "aws/anthropic/claude-opus-4-5",
            "api_key_env": "ACME_API_KEY",
            "base_url": "https://acme.example/v1",
        }
    )
    os.environ.pop("ACME_API_KEY", None)

    with pytest.raises(adapter.AdapterConfigError, match="ACME_API_KEY is required"):
        build_options(claude_payload)


def test_build_options_requires_custom_provider_endpoint(claude_payload):
    model = claude_payload["config"]["models"]["default"]
    model.update(
        {
            "provider": "acme",
            "model": "aws/anthropic/claude-opus-4-5",
            "api_key_env": "ACME_API_KEY",
        }
    )
    claude_payload["runtime_context"]["environment"]["env"] = {
        "ACME_API_KEY": "acme-secret"
    }

    with pytest.raises(adapter.AdapterConfigError, match="base_url is required"):
        build_options(claude_payload)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("ANTHROPIC_API_KEY", "conflicting-secret"),
        ("ANTHROPIC_AUTH_TOKEN", "conflicting-token"),
        ("ANTHROPIC_BASE_URL", "https://other.example"),
    ],
)
def test_build_options_rejects_model_environment_conflicts(
    claude_payload,
    name,
    value,
):
    claude_payload["config"]["models"]["default"] = {
        "provider": "acme",
        "model": "aws/anthropic/claude-opus-4-5",
        "api_key_env": "ACME_API_KEY",
        "base_url": "https://acme.example/v1",
    }
    claude_payload["runtime_context"]["environment"]["env"] = {
        "ACME_API_KEY": "acme-secret",
        name: value,
    }

    with pytest.raises(
        adapter.AdapterConfigError,
        match=rf"environment\.env\.{name} conflicts",
    ):
        build_options(claude_payload)


def test_selected_model_rejects_empty_provider(claude_payload):
    model = claude_payload["config"]["models"]["default"]
    model["provider"] = ""

    with pytest.raises(Exception, match="non-empty lowercase identifier"):
        adapter.selected_model(
            adapter._selected_model_config(agent_config(claude_payload))
        )


def test_normalize_result_exposes_session_usage_cost_and_buffered_events(
    claude_payload,
):
    messages = [
        SystemMessage(subtype="init", data={"session_id": "claude-session"}),
        AssistantMessage(
            content=[TextBlock(text="done")],
            model="claude-test-model",
            usage={"input_tokens": 10, "output_tokens": 3},
            session_id="claude-session",
        ),
    ]
    result = ResultMessage(
        subtype="success",
        duration_ms=100,
        duration_api_ms=80,
        is_error=False,
        num_turns=1,
        session_id="claude-session",
        total_cost_usd=0.02,
        usage={"input_tokens": 10, "output_tokens": 3},
        result="done",
    )

    output = adapter.normalize_result(messages, result)

    assert output["response"] == "done"
    assert output["session_id"] == "claude-session"
    assert output["usage"] == {"input_tokens": 10, "output_tokens": 3}
    assert output["cost_usd"] == 0.02
    assert output["duration_ms"] == 100
    assert [event["type"] for event in output["events"]] == [
        "SystemMessage",
        "AssistantMessage",
    ]


@pytest.mark.parametrize("cost", [float("nan"), float("inf"), float("-inf")])
def test_agent_run_result_discards_nonfinite_cost(cost):
    result = adapter._agent_run_result({"response": "done", "cost_usd": cost})

    assert result.output["cost_usd"] is None
    assert result.usage is None


def test_agent_run_result_discards_tokens_larger_than_uint64():
    result = adapter._agent_run_result(
        {"response": "done", "usage": {"input_tokens": 1 << 64}}
    )

    assert result.usage is None


def test_agent_run_result_with_cache_counters_reports_detailed_token_usage():
    result = adapter._agent_run_result(
        {
            "response": "done",
            "usage": {
                "input_tokens": 12,
                "cache_read_input_tokens": 3000,
                "cache_creation_input_tokens": 400,
                "output_tokens": 90,
            },
            # Claude Code's model_usage is process-cumulative, so it is not
            # reported as invocation usage.
            "model_usage": {
                "claude-sonnet-4-5": {
                    "inputTokens": 10,
                    "outputTokens": 80,
                    "cacheReadInputTokens": 3000,
                    "cacheCreationInputTokens": 400,
                },
            },
        }
    )

    assert result.usage is not None
    assert result.usage.input_tokens == 12
    assert result.usage.cached_input_tokens is None
    assert result.usage.extensions == {
        DETAILED_TOKEN_USAGE_KEY: {
            "input_tokens": 12,
            "cached_input_tokens": 3000,
            "cache_write_input_tokens": 400,
            "input_tokens_include_cache": False,
            "output_tokens": 90,
            "output_tokens_include_reasoning": True,
        }
    }


def test_agent_run_result_detailed_token_usage_matches_descriptor_schema():
    descriptor = json.loads(
        (
            ROOT / "adapters" / "python" / "claude" / "claude.fabric-adapter.json"
        ).read_text(encoding="utf-8")
    )
    result = adapter._agent_run_result(
        {
            "response": "done",
            "usage": {
                "input_tokens": 1,
                "cache_read_input_tokens": 2,
                "cache_creation_input_tokens": 3,
                "output_tokens": 4,
            },
        }
    )

    assert result.usage is not None
    jsonschema.validate(
        result.usage.extensions, descriptor["extension_schemas"]["usage"]
    )


DETAILED_OUTPUT_ONLY = {"output_tokens": 1, "output_tokens_include_reasoning": True}


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        pytest.param(
            {
                "input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "output_tokens": 0,
            },
            {
                "input_tokens": 0,
                "cached_input_tokens": 0,
                "cache_write_input_tokens": 0,
                "input_tokens_include_cache": False,
                "output_tokens": 0,
                "output_tokens_include_reasoning": True,
            },
            id="explicit-zeros-are-reported",
        ),
        pytest.param(
            {
                "input_tokens": 5,
                "cache_read_input_tokens": 7,
                "cache_creation_input_tokens": 2,
            },
            {
                "input_tokens": 5,
                "cached_input_tokens": 7,
                "cache_write_input_tokens": 2,
                "input_tokens_include_cache": False,
            },
            id="missing-output",
        ),
        pytest.param(
            {"input_tokens": 5, "output_tokens": 1},
            DETAILED_OUTPUT_ONLY,
            id="absent-cache-counters",
        ),
        pytest.param(
            {
                "cache_read_input_tokens": 7,
                "cache_creation_input_tokens": 2,
                "output_tokens": 1,
            },
            DETAILED_OUTPUT_ONLY,
            id="missing-input",
        ),
        pytest.param(
            {"input_tokens": 5, "cache_creation_input_tokens": 2, "output_tokens": 1},
            DETAILED_OUTPUT_ONLY,
            id="missing-cache-read",
        ),
        pytest.param(
            {"input_tokens": 5, "cache_read_input_tokens": 7, "output_tokens": 1},
            DETAILED_OUTPUT_ONLY,
            id="missing-cache-write",
        ),
        *(
            pytest.param(
                {
                    "input_tokens": 5,
                    "cache_read_input_tokens": invalid,
                    "cache_creation_input_tokens": 2,
                    "output_tokens": 1,
                },
                DETAILED_OUTPUT_ONLY,
                id=f"invalid-cache-read-{label}",
            )
            for label, invalid in (
                ("negative", -1),
                ("bool", True),
                ("float", 7.0),
                ("string", "7"),
                ("null", None),
                ("above-uint64", 1 << 64),
            )
        ),
    ],
)
def test_agent_run_result_reports_detailed_input_only_when_complete(usage, expected):
    result = adapter._agent_run_result({"response": "done", "usage": usage})

    assert result.usage is not None
    assert result.usage.extensions == {DETAILED_TOKEN_USAGE_KEY: expected}


def test_failed_agent_run_result_keeps_detailed_token_usage():
    result_message = ResultMessage(
        subtype="error_max_turns",
        duration_ms=100,
        duration_api_ms=80,
        is_error=True,
        num_turns=4,
        session_id="claude-session",
        usage={
            "input_tokens": 12,
            "cache_read_input_tokens": 3000,
            "cache_creation_input_tokens": 400,
            "output_tokens": 90,
        },
    )

    result = adapter._agent_run_result(adapter.normalize_result([], result_message))

    assert result.status is AgentRunStatus.FAILED
    assert result.usage is not None
    assert result.usage.extensions[DETAILED_TOKEN_USAGE_KEY] == {
        "input_tokens": 12,
        "cached_input_tokens": 3000,
        "cache_write_input_tokens": 400,
        "input_tokens_include_cache": False,
        "output_tokens": 90,
        "output_tokens_include_reasoning": True,
    }


def test_agent_run_result_without_usage_reports_no_detailed_token_usage():
    result = adapter._agent_run_result({"response": "done", "cost_usd": 0.5})

    assert result.usage is not None
    assert result.usage.cost_usd == 0.5
    assert result.usage.extensions == {}


async def test_claude_runtime_reuses_one_connected_sdk_client(
    claude_payload, monkeypatch
):
    clients = []

    class FakeClient:
        def __init__(self, options):
            self.options = options
            self.connect_count = 0
            self.disconnect_count = 0
            self.prompts = []
            clients.append(self)

        async def connect(self):
            self.connect_count += 1

        async def query(self, prompt):
            self.prompts.append(prompt)

        async def receive_response(self):
            yield AssistantMessage(
                content=[TextBlock(text="done")], model="claude-test-model"
            )
            yield ResultMessage(
                subtype="success",
                duration_ms=100,
                duration_api_ms=80,
                is_error=False,
                num_turns=1,
                session_id="claude-session",
                total_cost_usd=0.02,
                usage={"input_tokens": 1, "output_tokens": 1},
                result=f"done-{len(self.prompts)}",
            )

        async def disconnect(self):
            self.disconnect_count += 1

        async def interrupt(self):
            raise AssertionError("successful invocation must not be interrupted")

    monkeypatch.setattr(adapter, "ClaudeSDKClient", FakeClient)

    start_payload = dict(claude_payload)
    start_payload.pop("request")
    runtime = adapter.ClaudeRuntime()
    await runtime.start(lifecycle_start(start_payload))
    mcp_config_path = clients[0].options.mcp_servers
    assert isinstance(mcp_config_path, Path)
    assert mcp_config_path.exists()
    first = result_view(await runtime.invoke(*lifecycle_invocation(claude_payload)))
    claude_payload["runtime_context"]["invocation_id"] = "invocation-2"
    claude_payload["request"]["input"] = {"not": "text"}
    invalid = result_view(await runtime.invoke(*lifecycle_invocation(claude_payload)))
    claude_payload["runtime_context"]["invocation_id"] = "invocation-3"
    claude_payload["request"]["input"] = "Inspect the tests"
    second = result_view(await runtime.invoke(*lifecycle_invocation(claude_payload)))
    await runtime.stop()

    assert not mcp_config_path.exists()
    assert len(clients) == 1
    assert clients[0].connect_count == 1
    assert clients[0].disconnect_count == 1
    assert clients[0].prompts == ["Inspect the patch", "Inspect the tests"]
    assert first["response"] == "done-1"
    assert second["response"] == "done-2"
    assert invalid["error"]["code"] == "claude_invalid_request"
    assert first["session_id"] == second["session_id"] == "claude-session"


def running_total_result(
    total_cost_usd: float | None,
    *,
    subtype: str = "success",
    session_id: str = "claude-session",
) -> ResultMessage:
    return ResultMessage(
        subtype=subtype,
        duration_ms=100,
        duration_api_ms=80,
        is_error=subtype != "success",
        num_turns=1,
        session_id=session_id,
        total_cost_usd=total_cost_usd,
        usage={"input_tokens": 1, "output_tokens": 1},
        result="done",
    )


def install_scripted_client(
    monkeypatch: pytest.MonkeyPatch, responses: list[list[Message]]
) -> None:
    remaining = iter(responses)

    async def respond(_client: MagicMock) -> AsyncIterator[Message]:
        for message in next(remaining):
            yield message

    install_fake_client(monkeypatch, respond)


async def invocation_costs(
    claude_payload: dict[str, Any], invocations: int
) -> list[float | None]:
    start_payload = dict(claude_payload)
    start_payload.pop("request")
    runtime = adapter.ClaudeRuntime()
    await runtime.start(lifecycle_start(start_payload))
    costs = []
    for _ in range(invocations):
        result = await runtime.invoke(*lifecycle_invocation(claude_payload))
        assert result.usage is not None
        assert result.output["cost_usd"] == result.usage.cost_usd
        costs.append(result.usage.cost_usd)
    await runtime.stop()
    return costs


@pytest.mark.parametrize(
    ("totals", "expected"),
    [
        pytest.param([0.10, 0.30], [0.10, 0.20], id="running-total"),
        pytest.param([0.10, 0.10], [0.10, 0.0], id="no-new-spend"),
        pytest.param([0.30, 0.10, 0.15], [0.30, None, 0.05], id="decreasing-total"),
        pytest.param(
            [0.10, None, 0.40, 0.50], [0.10, None, None, 0.10], id="missing-total"
        ),
        pytest.param(
            [0.10, -0.20, 0.15, 0.25], [0.10, None, None, 0.10], id="negative-total"
        ),
        pytest.param(
            [0.10, float("nan"), 0.40, 0.50],
            [0.10, None, None, 0.10],
            id="non-finite-total",
        ),
    ],
)
async def test_claude_runtime_reports_cost_per_invocation(
    claude_payload, monkeypatch, totals, expected
):
    install_scripted_client(
        monkeypatch, [[running_total_result(total)] for total in totals]
    )

    assert await invocation_costs(claude_payload, len(totals)) == expected


async def test_claude_runtime_reports_cost_of_failed_invocation(
    claude_payload, monkeypatch
):
    install_scripted_client(
        monkeypatch,
        [
            [running_total_result(0.10)],
            [running_total_result(0.15, subtype="error_during_execution")],
            [running_total_result(0.20)],
        ],
    )

    assert await invocation_costs(claude_payload, 3) == [0.10, 0.05, 0.05]


def conversation_reset(session_id: str) -> ConversationResetMessage:
    return ConversationResetMessage(
        new_conversation_id="conversation-2",
        uuid="reset-1",
        session_id=session_id,
    )


async def test_claude_runtime_leaves_cost_unknown_after_conversation_reset(
    claude_payload, monkeypatch
):
    # Messages after a reset carry a new session id.
    install_scripted_client(
        monkeypatch,
        [
            [
                conversation_reset("claude-session"),
                running_total_result(0.02, session_id="claude-session-2"),
            ],
            [running_total_result(0.05, session_id="claude-session-2")],
        ],
    )

    assert await invocation_costs(claude_payload, 2) == [None, 0.03]


async def test_claude_runtime_rejects_conversation_reset_after_established_session(
    claude_payload, monkeypatch
):
    install_scripted_client(
        monkeypatch,
        [
            [running_total_result(0.10)],
            [
                conversation_reset("claude-session"),
                running_total_result(0.02, session_id="claude-session-2"),
            ],
        ],
    )
    start_payload = dict(claude_payload)
    start_payload.pop("request")
    runtime = adapter.ClaudeRuntime()
    await runtime.start(lifecycle_start(start_payload))

    first = await runtime.invoke(*lifecycle_invocation(claude_payload))
    second = await runtime.invoke(*lifecycle_invocation(claude_payload))
    third = await runtime.invoke(*lifecycle_invocation(claude_payload))
    await runtime.stop()

    assert first.usage.cost_usd == 0.10
    assert second.error.code == "claude_session_mismatch"
    assert third.error.code == "claude_runtime_unavailable"


async def test_claude_runtime_cost_starts_from_zero_for_each_client(
    claude_payload, monkeypatch
):
    install_scripted_client(
        monkeypatch, [[running_total_result(0.10)], [running_total_result(0.10)]]
    )

    assert await invocation_costs(claude_payload, 1) == [0.10]
    assert await invocation_costs(claude_payload, 1) == [0.10]


def mcp_status(**statuses: str) -> dict[str, Any]:
    return {
        "mcpServers": [
            {
                "name": name,
                "status": status,
                "error": "connect to https://user:secret@mcp.example.test failed",
            }
            for name, status in statuses.items()
        ]
    }


def test_unavailable_mcp_servers_maps_native_status(claude_payload):
    """``unavailable_mcp_servers`` maps native status."""
    config = agent_config(claude_payload)

    unavailable = adapter.unavailable_mcp_servers(
        config,
        mcp_status(
            repo="failed",
            docs="needs-auth",
            unconfigured="failed",
        ),
    )

    assert unavailable == [
        {"name": "repo", "transport": "stdio", "reason": "failed"},
        {
            "name": "docs",
            "transport": "streamable-http",
            "reason": "authentication_required",
        },
    ]
    assert "secret" not in json.dumps(unavailable)


@pytest.mark.parametrize("status", ["connected", "pending", "disabled"])
def test_unavailable_mcp_servers_skips_usable_or_unsettled_servers(
    claude_payload, status
):
    """``unavailable_mcp_servers`` skips usable or unsettled servers."""
    assert (
        adapter.unavailable_mcp_servers(
            agent_config(claude_payload), mcp_status(repo=status, docs=status)
        )
        == []
    )


@pytest.mark.parametrize(
    "response", [None, {}, {"mcpServers": None}, {"mcpServers": ["repo"]}]
)
def test_unavailable_mcp_servers_rejects_malformed_status(claude_payload, response):
    """``unavailable_mcp_servers`` rejects malformed status."""
    assert (
        adapter.unavailable_mcp_servers(agent_config(claude_payload), response) is None
    )


async def start_runtime(claude_payload: dict[str, Any]) -> adapter.ClaudeRuntime:
    """Start a Claude Code runtime from a test payload."""
    start_payload = dict(claude_payload)
    start_payload.pop("request")
    runtime = adapter.ClaudeRuntime()
    await runtime.start(lifecycle_start(start_payload))
    return runtime


async def test_claude_runtime_reports_current_unavailable_mcp_servers(
    claude_payload, monkeypatch, capsys
):
    """Claude Code runtime reports current unavailable MCP servers."""
    clients = install_fake_client(
        monkeypatch, lambda _client: (message async for message in _one_result())
    )
    runtime = await start_runtime(claude_payload)
    clients[0].get_mcp_status.side_effect = [
        mcp_status(repo="connected", docs="failed"),
        mcp_status(repo="needs-auth", docs="failed"),
        mcp_status(repo="connected", docs="connected"),
    ]

    results = [
        await runtime.invoke(*lifecycle_invocation(claude_payload)) for _ in range(3)
    ]
    await runtime.stop()

    assert [result.status for result in results] == [AgentRunStatus.SUCCEEDED] * 3
    assert results[0].output["mcp"] == {
        "unavailable_servers": [
            {"name": "docs", "transport": "streamable-http", "reason": "failed"}
        ]
    }
    assert results[1].output["mcp"] == {
        "unavailable_servers": [
            {"name": "docs", "transport": "streamable-http", "reason": "failed"},
            {
                "name": "repo",
                "transport": "stdio",
                "reason": "authentication_required",
            },
        ]
    }
    # A server that recovered inside the runtime leaves the report.
    assert "mcp" not in results[2].output
    stderr = capsys.readouterr().err
    assert stderr.count("'docs' (streamable-http) is unavailable: failed") == 1
    assert stderr.count("'repo' (stdio) is unavailable: authentication_required") == 1
    assert "secret" not in stderr


async def _one_result() -> AsyncIterator[Message]:
    """Stream a single successful result message."""
    yield running_total_result(0.1)


async def test_claude_runtime_does_not_cache_mcp_failures_across_runtimes(
    claude_payload, monkeypatch, capsys
):
    """Claude Code runtime does not cache MCP failures across runtimes."""
    clients = install_fake_client(
        monkeypatch, lambda _client: (message async for message in _one_result())
    )
    first_runtime = await start_runtime(claude_payload)
    clients[0].get_mcp_status.return_value = mcp_status(docs="failed")
    first = await first_runtime.invoke(*lifecycle_invocation(claude_payload))
    await first_runtime.stop()

    second_runtime = await start_runtime(claude_payload)
    clients[1].get_mcp_status.return_value = mcp_status(docs="connected")
    second = await second_runtime.invoke(*lifecycle_invocation(claude_payload))
    await second_runtime.stop()

    assert first.output["mcp"]["unavailable_servers"][0]["name"] == "docs"
    assert "mcp" not in second.output
    assert capsys.readouterr().err.count("'docs'") == 1


async def test_claude_runtime_omits_mcp_report_when_status_is_unobservable(
    claude_payload, monkeypatch
):
    """Claude Code runtime omits MCP report when status is unobservable."""
    clients = install_fake_client(
        monkeypatch, lambda _client: (message async for message in _one_result())
    )
    runtime = await start_runtime(claude_payload)
    clients[0].get_mcp_status.side_effect = RuntimeError("secret status failure")

    result = await runtime.invoke(*lifecycle_invocation(claude_payload))
    await runtime.stop()

    assert result.status is AgentRunStatus.SUCCEEDED
    assert "mcp" not in result.output


async def test_claude_runtime_caps_wait_for_unanswered_mcp_status(
    claude_payload, monkeypatch
):
    """A CLI that never answers the status request does not hold the result."""
    monkeypatch.setattr(adapter, "MCP_STATUS_TIMEOUT_SECONDS", 0.05)
    clients = install_fake_client(
        monkeypatch, lambda _client: (message async for message in _one_result())
    )
    runtime = await start_runtime(claude_payload)

    async def never_answer():
        await asyncio.Event().wait()

    clients[0].get_mcp_status.side_effect = never_answer

    result = await asyncio.wait_for(
        runtime.invoke(*lifecycle_invocation(claude_payload)), timeout=5
    )
    await runtime.stop()

    assert result.status is AgentRunStatus.SUCCEEDED
    assert "mcp" not in result.output


async def test_claude_runtime_skips_mcp_status_without_mcp_servers(
    claude_payload, monkeypatch
):
    """Claude Code runtime skips MCP status without MCP servers."""
    claude_payload["config"].pop("mcp")
    clients = install_fake_client(
        monkeypatch, lambda _client: (message async for message in _one_result())
    )
    runtime = await start_runtime(claude_payload)

    result = await runtime.invoke(*lifecycle_invocation(claude_payload))
    await runtime.stop()

    assert result.status is AgentRunStatus.SUCCEEDED
    assert "mcp" not in result.output
    clients[0].get_mcp_status.assert_not_called()


async def test_claude_runtime_propagates_cancellation_during_mcp_status(
    claude_payload, monkeypatch
):
    """Claude Code runtime propagates cancellation during MCP status."""
    clients = install_fake_client(
        monkeypatch, lambda _client: (message async for message in _one_result())
    )
    runtime = await start_runtime(claude_payload)
    requested = asyncio.Event()

    async def blocked_status() -> dict[str, Any]:
        requested.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    clients[0].get_mcp_status.side_effect = blocked_status
    invocation = asyncio.create_task(
        runtime.invoke(*lifecycle_invocation(claude_payload))
    )
    await requested.wait()
    invocation.cancel()

    with pytest.raises(asyncio.CancelledError):
        await invocation
    await runtime.stop()


async def test_claude_runtime_removes_mcp_config_after_failed_sdk_connect(
    claude_payload, monkeypatch
):
    staged_paths: list[Path] = []

    class FailingClient:
        def __init__(self, options):
            assert isinstance(options.mcp_servers, Path)
            assert options.mcp_servers.exists()
            staged_paths.append(options.mcp_servers)

        async def connect(self):
            raise CLIConnectionError("connection failed")

    monkeypatch.setattr(adapter, "ClaudeSDKClient", FailingClient)
    start_payload = dict(claude_payload)
    start_payload.pop("request")

    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        await adapter.ClaudeRuntime().start(lifecycle_start(start_payload))

    assert caught.value.code == "claude_connection_failed"
    assert len(staged_paths) == 1
    assert not staged_paths[0].exists()


@pytest.mark.parametrize(
    ("stderr_lines", "expected_reason"),
    [
        (
            [
                "Authorization: Bearer credential-canary",
                "ANTHROPIC_API_KEY=credential-canary",
                '{"prompt": "private prompt", "environment": {"TOKEN": "credential-canary"}}',
                "x" * 200_000,
                "--dangerously-skip-permissions cannot be used with root/sudo privileges for security reasons",
            ],
            "root/sudo",
        ),
        (["Invalid model name: credential-canary"], "model"),
        (["The model credential-canary does not exist"], "model"),
        (
            [
                "Invalid model name: credential-canary",
                "Unsupported reasoning effort: credential-canary",
                "--dangerously-skip-permissions cannot be used with root/sudo privileges",
            ]
            * 1000,
            "root/sudo",
        ),
        (["Unsupported reasoning effort: credential-canary"], "effort"),
        (["unrecognized credential-canary private prompt"], "omitted"),
        ([], None),
    ],
    ids=[
        "permission-with-secrets-and-large-output",
        "model",
        "model-not-found",
        "repeated-reasons",
        "effort",
        "unknown",
        "no-stderr",
    ],
)
async def test_claude_startup_diagnostics_are_safe_and_keep_sdk_failure(
    claude_payload, monkeypatch, stderr_lines, expected_reason
):
    client = MagicMock(spec=adapter.ClaudeSDKClient)
    client.disconnect = AsyncMock()
    native_error = CLIConnectionError("Check stderr")
    options_seen = []

    def build_client(options):
        options_seen.append(options)
        assert options.mcp_servers.exists()

        async def fail_connect():
            for line in stderr_lines:
                options.stderr(line)
            raise native_error

        client.connect = AsyncMock(side_effect=fail_connect)
        return client

    monkeypatch.setattr(adapter, "ClaudeSDKClient", build_client)
    runtime = adapter.ClaudeRuntime()
    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        await runtime.start(lifecycle_start(claude_payload))

    assert caught.value.code == "claude_connection_failed"
    assert caught.value.__cause__ is native_error
    metadata = dict(caught.value.metadata)
    response = adapter.lifecycle._failure_response("start", caught.value)
    if metadata:
        assert response["outcome"]["error"]["metadata"] == metadata
    else:
        assert "metadata" not in response["outcome"]["error"]
    serialized = json.dumps(response)
    assert "credential-canary" not in serialized
    assert "private prompt" not in serialized
    assert len(serialized) < 2048
    if expected_reason is None:
        assert metadata == {}
    else:
        assert expected_reason in " ".join(metadata["startup_diagnostics"])
    assert not options_seen[0].mcp_servers.parent.exists()
    assert runtime._client is None
    await runtime.stop()
    # A retained SDK callback must not accumulate diagnostics after startup.
    options_seen[0].stderr("Invalid model name: late-credential-canary")
    assert caught.value.metadata == metadata


async def test_claude_startup_diagnostics_do_not_capture_invocation_stderr(
    claude_payload, monkeypatch
):
    client = MagicMock(spec=adapter.ClaudeSDKClient)
    client.connect = AsyncMock()
    client.disconnect = AsyncMock()
    options_seen = []

    def build_client(options):
        options_seen.append(options)
        options.stderr("Invalid model name: startup-canary")
        return client

    monkeypatch.setattr(adapter, "ClaudeSDKClient", build_client)
    runtime = adapter.ClaudeRuntime()
    await runtime.start(lifecycle_start(claude_payload))
    capture = options_seen[0].stderr
    for _ in range(1000):
        capture("Invalid model name: invocation-canary")
    assert capture.__self__.metadata() == {}
    await runtime.stop()
    client.disconnect.assert_awaited_once()


async def test_claude_startup_cancellation_keeps_exception_and_cleans_up(
    claude_payload, monkeypatch
):
    client = MagicMock(spec=adapter.ClaudeSDKClient)
    cancelled = asyncio.CancelledError()
    options_seen = []

    def build_client(options):
        options_seen.append(options)
        options.stderr("Invalid model name: credential-canary")
        client.connect = AsyncMock(side_effect=cancelled)
        return client

    monkeypatch.setattr(adapter, "ClaudeSDKClient", build_client)
    runtime = adapter.ClaudeRuntime()
    with pytest.raises(asyncio.CancelledError) as caught:
        await runtime.start(lifecycle_start(claude_payload))
    assert caught.value is cancelled
    assert not options_seen[0].mcp_servers.parent.exists()
    assert runtime._client is None
    assert options_seen[0].stderr.__self__.metadata() == {}
    await runtime.stop()


@pytest.mark.skipif(os.name == "nt", reason="uses an executable POSIX fixture")
async def test_claude_native_startup_failure_retains_permission_reason(
    claude_payload, tmp_path, monkeypatch
):
    cli = tmp_path / "failing-claude"
    cli.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "if '-v' in sys.argv:\n"
        "    print('2.1.299 (Claude Code)')\n"
        "    raise SystemExit(0)\n"
        "sys.stderr.write('Authorization: Bearer credential-canary\\n')\n"
        "sys.stderr.write('x' * 200_000 + '\\n')\n"
        "sys.stderr.write('--dangerously-skip-permissions cannot be used with root/sudo privileges for security reasons\\n')\n"
        "sys.stderr.flush()\n"
        "raise SystemExit(23)\n",
        encoding="utf-8",
    )
    cli.chmod(0o755)
    os.environ["FABRIC_TEST_CLAUDE_CLI_PATH"] = str(cli)
    cleanup = MagicMock(wraps=adapter._cleanup_mcp_config)
    monkeypatch.setattr(adapter, "_cleanup_mcp_config", cleanup)
    runtime = adapter.ClaudeRuntime()
    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        await asyncio.wait_for(runtime.start(lifecycle_start(claude_payload)), 15)

    assert caught.value.code == "claude_process_failed"
    assert isinstance(caught.value.__cause__, ProcessError)
    assert caught.value.__cause__.exit_code == 23
    assert caught.value.metadata["exit_code"] == 23
    staged_path = cleanup.call_args.args[0]
    assert isinstance(staged_path, Path)
    assert not staged_path.parent.exists()
    diagnostics = " ".join(caught.value.metadata["startup_diagnostics"])
    assert "root/sudo" in diagnostics
    assert "credential-canary" not in json.dumps(caught.value.metadata)
    assert len(json.dumps(caught.value.metadata)) < 2048
    assert runtime._mcp_config_path is None
    assert runtime._client is None
    await runtime.stop()


def test_cleanup_mcp_config_removes_runtime_directory(tmp_path):
    config_root = tmp_path / "mcp"
    config_root.mkdir()
    config_path = config_root / "mcp.json"
    config_path.write_text("{}", encoding="utf-8")
    (config_root / "abandoned").write_text("partial", encoding="utf-8")

    adapter._cleanup_mcp_config(config_path)

    assert not config_root.exists()


async def test_claude_runtime_owns_one_relay_gateway_until_stop(
    relay_payload, monkeypatch, tmp_path
):
    relay = adapter.ClaudeRelaySettings(
        gateway=adapter.relay_gateway.RelayGatewayLaunch(
            executable=tmp_path / "nemo-relay",
            config_path=tmp_path / "relay-config" / "config.toml",
            bind="127.0.0.1:43210",
            url="http://127.0.0.1:43210",
            log_path=tmp_path / "relay-config" / "gateway.log",
        ),
        plugin_config={"version": 1, "components": []},
        plugin_path=tmp_path / "relay-plugin",
    )
    relay.plugin_path.mkdir()
    process = MagicMock()
    mock_start = MagicMock(return_value=process)
    mock_stop = MagicMock()

    class FakeClient:
        def __init__(self, options):
            self.options = options

        async def connect(self):
            pass

        async def query(self, _prompt):
            pass

        async def receive_response(self):
            yield ResultMessage(
                subtype="success",
                duration_ms=10,
                duration_api_ms=8,
                is_error=False,
                num_turns=1,
                session_id="claude-session",
                total_cost_usd=0.01,
                usage={"input_tokens": 1, "output_tokens": 1},
                result="done",
            )

        async def disconnect(self):
            pass

        async def interrupt(self):
            raise AssertionError("successful invocation must not be interrupted")

    monkeypatch.setattr(adapter, "ClaudeSDKClient", FakeClient)
    monkeypatch.setattr(adapter, "prepare_claude_relay", MagicMock(return_value=relay))
    monkeypatch.setattr(adapter.relay_gateway, "start_relay_gateway", mock_start)
    monkeypatch.setattr(adapter.relay_gateway, "stop_relay_gateway", mock_stop)

    start_payload = dict(relay_payload)
    start_payload.pop("request")
    runtime = adapter.ClaudeRuntime()
    await runtime.start(lifecycle_start(start_payload))
    first = result_view(await runtime.invoke(*lifecycle_invocation(relay_payload)))
    relay_payload["runtime_context"]["invocation_id"] = "invocation-2"
    second = result_view(await runtime.invoke(*lifecycle_invocation(relay_payload)))

    mock_start.assert_called_once_with(
        launch=relay.gateway,
        cwd=Path(relay_payload["runtime_context"]["environment"]["workspace"]),
    )
    mock_stop.assert_not_called()
    assert first["relay_runtime"]["gateway_url"] == relay.gateway.url
    assert second["relay_runtime"]["gateway_url"] == relay.gateway.url

    await runtime.stop()

    mock_stop.assert_called_once_with(process)
    assert not relay.plugin_path.exists()


def atif_plugin_config(output_directory: Path) -> dict[str, Any]:
    return {
        "version": 1,
        "components": [
            {
                "kind": "observability",
                "enabled": True,
                "config": {
                    "version": 4,
                    "atif": {
                        "enabled": True,
                        "output_directory": str(output_directory),
                        "filename_template": "trajectory-{session_id}.atif.json",
                    },
                },
            }
        ],
    }


def relay_settings(
    tmp_path: Path, plugin_config: dict[str, Any]
) -> adapter.ClaudeRelaySettings:
    executable = tmp_path / "nemo-relay"
    executable.touch()
    plugin_path = tmp_path / "relay-plugin"
    plugin_path.mkdir()
    return adapter.ClaudeRelaySettings(
        gateway=adapter.relay_gateway.RelayGatewayLaunch(
            executable=executable,
            config_path=tmp_path / "relay-config" / "config.toml",
            bind="127.0.0.1:43210",
            url="http://127.0.0.1:43210",
            log_path=tmp_path / "relay-config" / "gateway.log",
        ),
        plugin_config=plugin_config,
        plugin_path=plugin_path,
    )


def install_mock_relay(
    monkeypatch: pytest.MonkeyPatch, relay: adapter.ClaudeRelaySettings
) -> tuple[MagicMock, MagicMock, MagicMock]:
    relay.gateway.log_path.parent.mkdir()
    relay.gateway.log_path.write_text("gateway started\n", encoding="utf-8")
    process = MagicMock()
    mock_start = MagicMock(return_value=process)
    mock_stop = MagicMock()
    monkeypatch.setattr(adapter, "prepare_claude_relay", MagicMock(return_value=relay))
    monkeypatch.setattr(adapter.relay_gateway, "start_relay_gateway", mock_start)
    monkeypatch.setattr(adapter.relay_gateway, "stop_relay_gateway", mock_stop)
    return process, mock_start, mock_stop


async def test_runtime_waits_for_delayed_relay_artifact(
    relay_payload, monkeypatch, tmp_path
):
    atif_dir = tmp_path / "atif"
    atif_dir.mkdir()
    atif_path = atif_dir / "trajectory-session.atif.json"
    relay = relay_settings(tmp_path, atif_plugin_config(atif_dir))
    process, mock_start, mock_stop = install_mock_relay(monkeypatch, relay)
    write_task = None

    async def responses(client) -> AsyncIterator[ResultMessage]:
        nonlocal write_task
        assert client.options.env["ANTHROPIC_BASE_URL"] == relay.gateway.url
        assert Path(client.options.plugins[-1]["path"]) == relay.plugin_path

        async def write_atif():
            await asyncio.sleep(0.05)
            atif_path.write_text(
                json.dumps({"schema_version": "ATIF-v1.7", "steps": []}),
                encoding="utf-8",
            )

        write_task = asyncio.create_task(write_atif())
        yield ResultMessage(
            subtype="success",
            duration_ms=10,
            duration_api_ms=8,
            is_error=False,
            num_turns=1,
            session_id="claude-session",
            total_cost_usd=0.01,
            usage={"input_tokens": 1, "output_tokens": 1},
            result="done",
        )

    install_fake_client(monkeypatch, responses)
    runtime = adapter.ClaudeRuntime()
    start_payload = {
        key: value for key, value in relay_payload.items() if key != "request"
    }
    await runtime.start(lifecycle_start(start_payload))
    try:
        output = result_view(await runtime.invoke(*lifecycle_invocation(relay_payload)))
        assert write_task is not None
        await write_task
    finally:
        await runtime.stop()

    assert output["relay_runtime"] == {
        "enabled": True,
        "emitter": "claude-agent-sdk/nemo-relay",
        "config_path": os.environ["FABRIC_RELAY_CONFIG_PATH"],
        "gateway_config_path": str(relay.gateway.config_path),
        "gateway_url": relay.gateway.url,
        "gateway_log_path": str(relay.gateway.log_path),
    }
    assert output["relay_artifacts"] == [{"kind": "atif", "path": str(atif_path)}]
    mock_start.assert_called_once_with(
        launch=relay.gateway,
        cwd=Path(relay_payload["runtime_context"]["environment"]["workspace"]),
    )
    mock_stop.assert_called_once_with(process)
    assert not relay.plugin_path.exists()


async def test_relay_atif_timeout_fails_successful_turn_explicitly(
    relay_payload, monkeypatch, tmp_path
):
    atif_dir = tmp_path / "atif"
    atif_dir.mkdir()
    stale_atif = atif_dir / "trajectory-existing.atif.json"
    stale_atif.write_text("{}", encoding="utf-8")
    relay = relay_settings(tmp_path, atif_plugin_config(atif_dir))
    install_mock_relay(monkeypatch, relay)
    wait_for_atif = AsyncMock(return_value=None)
    monkeypatch.setattr(
        adapter.relay_artifacts, "wait_for_finalized_atif", wait_for_atif
    )

    async def responses(_client) -> AsyncIterator[ResultMessage]:
        yield ResultMessage(
            subtype="success",
            duration_ms=10,
            duration_api_ms=8,
            is_error=False,
            num_turns=1,
            session_id="claude-session",
            total_cost_usd=0.01,
            usage={"input_tokens": 1, "output_tokens": 1},
            result="done",
        )

    install_fake_client(monkeypatch, responses)
    runtime = adapter.ClaudeRuntime()
    start_payload = {
        key: value for key, value in relay_payload.items() if key != "request"
    }
    await runtime.start(lifecycle_start(start_payload))
    try:
        output = result_view(await runtime.invoke(*lifecycle_invocation(relay_payload)))
        unavailable = result_view(
            await runtime.invoke(*lifecycle_invocation(relay_payload))
        )
    finally:
        await runtime.stop()

    assert output["failed"] is True
    assert output["error"] == {
        "code": "claude_relay_atif_timeout",
        "message": "NeMo Relay did not finalize an ATIF artifact before the deadline",
        "retryable": False,
        "extensions": {
            "timeout_seconds": adapter.relay_artifacts.ATIF_FINALIZATION_TIMEOUT_SECONDS
        },
    }
    wait_for_atif.assert_awaited_once()
    assert output["relay_runtime"]["enabled"] is True
    assert output["relay_artifacts"] == []
    assert unavailable["error"]["code"] == "claude_runtime_unavailable"
    assert "relay_runtime" not in unavailable
    assert "relay_artifacts" not in unavailable


async def test_runtime_stop_reports_relay_gateway_failure(
    relay_payload, monkeypatch, tmp_path
):
    relay = adapter.ClaudeRelaySettings(
        gateway=adapter.relay_gateway.RelayGatewayLaunch(
            executable=tmp_path / "nemo-relay",
            config_path=tmp_path / "relay-config" / "config.toml",
            bind="127.0.0.1:43210",
            url="http://127.0.0.1:43210",
            log_path=tmp_path / "relay-config" / "gateway.log",
        ),
        plugin_config={"version": 1, "components": []},
        plugin_path=tmp_path / "relay-plugin",
    )
    relay.plugin_path.mkdir()
    monkeypatch.setattr(adapter, "prepare_claude_relay", MagicMock(return_value=relay))
    monkeypatch.setattr(
        adapter.relay_gateway,
        "start_relay_gateway",
        MagicMock(return_value=MagicMock()),
    )
    monkeypatch.setattr(
        adapter.relay_gateway,
        "stop_relay_gateway",
        MagicMock(
            side_effect=adapter.relay_gateway.RelayGatewayError("raw stop failure")
        ),
    )

    async def responses(_client) -> AsyncIterator[ResultMessage]:
        yield ResultMessage(
            subtype="success",
            duration_ms=10,
            duration_api_ms=8,
            is_error=False,
            num_turns=1,
            session_id="claude-session",
            total_cost_usd=0.01,
            usage={"input_tokens": 1, "output_tokens": 1},
            result="done",
        )

    install_fake_client(monkeypatch, responses)
    runtime = adapter.ClaudeRuntime()
    start_payload = {
        key: value for key, value in relay_payload.items() if key != "request"
    }
    await runtime.start(lifecycle_start(start_payload))
    output = result_view(await runtime.invoke(*lifecycle_invocation(relay_payload)))
    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        await runtime.stop()

    assert output["response"] == "done"
    assert output["completed"] is True
    assert caught.value.code == "claude_relay_stop_failed"
    assert caught.value.metadata == {"gateway_log_path": str(relay.gateway.log_path)}
    assert "raw stop failure" not in str(caught.value)
    assert not relay.plugin_path.exists()


async def test_runtime_stop_reports_relay_plugin_cleanup_failure(
    relay_payload, monkeypatch, tmp_path
):
    relay = adapter.ClaudeRelaySettings(
        gateway=adapter.relay_gateway.RelayGatewayLaunch(
            executable=tmp_path / "nemo-relay",
            config_path=tmp_path / "relay-config" / "config.toml",
            bind="127.0.0.1:43210",
            url="http://127.0.0.1:43210",
            log_path=tmp_path / "relay-config" / "gateway.log",
        ),
        plugin_config={"version": 1, "components": []},
        plugin_path=tmp_path / "relay-plugin",
    )
    relay.plugin_path.mkdir()
    process = MagicMock()
    mock_stop = MagicMock()
    real_rmtree = adapter.shutil.rmtree

    def remove_tree(path):
        if path == relay.plugin_path:
            raise OSError("raw plugin cleanup failure")
        real_rmtree(path)

    mock_rmtree = MagicMock(side_effect=remove_tree)
    monkeypatch.setattr(adapter, "prepare_claude_relay", MagicMock(return_value=relay))
    monkeypatch.setattr(
        adapter.relay_gateway,
        "start_relay_gateway",
        MagicMock(return_value=process),
    )
    monkeypatch.setattr(adapter.relay_gateway, "stop_relay_gateway", mock_stop)
    monkeypatch.setattr(adapter.shutil, "rmtree", mock_rmtree)

    async def responses(_client) -> AsyncIterator[ResultMessage]:
        yield ResultMessage(
            subtype="success",
            duration_ms=10,
            duration_api_ms=8,
            is_error=False,
            num_turns=1,
            session_id="claude-session",
            total_cost_usd=0.01,
            usage={"input_tokens": 1, "output_tokens": 1},
            result="done",
        )

    install_fake_client(monkeypatch, responses)
    runtime = adapter.ClaudeRuntime()
    start_payload = {
        key: value for key, value in relay_payload.items() if key != "request"
    }
    await runtime.start(lifecycle_start(start_payload))
    mcp_config_root = runtime._mcp_config_path.parent
    output = result_view(await runtime.invoke(*lifecycle_invocation(relay_payload)))
    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        await runtime.stop()

    assert output["response"] == "done"
    assert output["completed"] is True
    assert caught.value.code == "claude_relay_cleanup_failed"
    assert "raw plugin cleanup failure" not in str(caught.value)
    mock_stop.assert_called_once_with(process)
    assert mock_rmtree.call_count == 2
    mock_rmtree.assert_any_call(relay.plugin_path)
    mock_rmtree.assert_any_call(mcp_config_root)
    assert relay.plugin_path.exists()
    assert not mcp_config_root.exists()


@pytest.mark.parametrize(
    "failure", [ClaudeSDKError("sdk failed"), asyncio.CancelledError()]
)
async def test_runtime_stops_relay_after_sdk_failure_or_cancellation(
    relay_payload, monkeypatch, tmp_path, failure
):
    relay = adapter.ClaudeRelaySettings(
        gateway=adapter.relay_gateway.RelayGatewayLaunch(
            executable=tmp_path / "nemo-relay",
            config_path=tmp_path / "relay-config" / "config.toml",
            bind="127.0.0.1:43210",
            url="http://127.0.0.1:43210",
            log_path=tmp_path / "relay-config" / "gateway.log",
        ),
        plugin_config={"version": 1, "components": []},
        plugin_path=tmp_path / "relay-plugin",
    )
    relay.plugin_path.mkdir()
    process = MagicMock()
    mock_stop = MagicMock()
    monkeypatch.setattr(adapter, "prepare_claude_relay", MagicMock(return_value=relay))
    monkeypatch.setattr(
        adapter.relay_gateway,
        "start_relay_gateway",
        MagicMock(return_value=process),
    )
    monkeypatch.setattr(adapter.relay_gateway, "stop_relay_gateway", mock_stop)

    async def responses(_client) -> AsyncIterator[ResultMessage]:
        raise failure
        yield

    install_fake_client(monkeypatch, responses)
    runtime = adapter.ClaudeRuntime()
    start_payload = {
        key: value for key, value in relay_payload.items() if key != "request"
    }
    await runtime.start(lifecycle_start(start_payload))
    try:
        if isinstance(failure, asyncio.CancelledError):
            with pytest.raises(asyncio.CancelledError):
                await runtime.invoke(*lifecycle_invocation(relay_payload))
        else:
            output = result_view(
                await runtime.invoke(*lifecycle_invocation(relay_payload))
            )
            assert output["error"]["code"] == "claude_failed"
            assert output["relay_runtime"]["enabled"] is True
    finally:
        await runtime.stop()

    mock_stop.assert_called_once_with(process)
    assert not relay.plugin_path.exists()


@pytest.mark.parametrize(
    ("subtype", "is_error"),
    [("success", True), ("error_max_budget_usd", False)],
)
async def test_runtime_preserves_failed_result_when_sdk_stream_raises(
    claude_payload,
    monkeypatch,
    caplog,
    subtype,
    is_error,
):
    async def responses(_client) -> AsyncIterator[ResultMessage]:
        yield ResultMessage(
            subtype=subtype,
            duration_ms=10,
            duration_api_ms=8,
            is_error=is_error,
            num_turns=1,
            session_id="claude-session",
            result="Not logged in",
        )
        raise RuntimeError("raw SDK stream error")

    install_fake_client(monkeypatch, responses)
    runtime = adapter.ClaudeRuntime()
    start_payload = {
        key: value for key, value in claude_payload.items() if key != "request"
    }
    await runtime.start(lifecycle_start(start_payload))
    output = result_view(await runtime.invoke(*lifecycle_invocation(claude_payload)))
    await runtime.stop()

    assert output["response"] == "Not logged in"
    assert output["error"] == {
        "code": "claude_result_failed",
        "message": "Claude returned an error result",
        "retryable": False,
        "extensions": {"subtype": subtype},
    }
    assert "raw SDK stream error" not in json.dumps(output)
    assert "raw SDK stream error" in caplog.text


async def test_runtime_start_reports_relay_failure_without_raw_diagnostic(
    relay_payload, monkeypatch, tmp_path
):
    executable = tmp_path / "nemo-relay"
    executable.touch()
    relay = adapter.ClaudeRelaySettings(
        gateway=adapter.relay_gateway.RelayGatewayLaunch(
            executable=executable,
            config_path=tmp_path / "relay-config" / "config.toml",
            bind="127.0.0.1:43210",
            url="http://127.0.0.1:43210",
            log_path=tmp_path / "relay-config" / "gateway.log",
        ),
        plugin_config={"version": 1, "components": []},
        plugin_path=tmp_path / "relay-plugin",
    )
    relay.plugin_path.mkdir()
    monkeypatch.setattr(adapter, "prepare_claude_relay", MagicMock(return_value=relay))
    monkeypatch.setattr(
        adapter.relay_gateway,
        "start_relay_gateway",
        MagicMock(
            side_effect=adapter.relay_gateway.RelayGatewayError(
                "raw gateway failure with secret"
            )
        ),
    )

    runtime = adapter.ClaudeRuntime()
    start_payload = {
        key: value for key, value in relay_payload.items() if key != "request"
    }
    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        await runtime.start(lifecycle_start(start_payload))

    assert caught.value.code == "claude_relay_start_failed"
    assert caught.value.message == "NeMo Relay gateway failed to start"
    assert caught.value.metadata == {"gateway_log_path": str(relay.gateway.log_path)}
    assert "secret" not in str(caught.value)
    assert not relay.plugin_path.exists()


@pytest.mark.parametrize(
    "auth_environment",
    [
        {
            "ANTHROPIC_CONFIG_DIR": "/run/anthropic",
            "ANTHROPIC_PROFILE": "production",
        },
        {
            "ANTHROPIC_FEDERATION_RULE_ID": "fdrl_test",
            "ANTHROPIC_ORGANIZATION_ID": "organization-test",
            "ANTHROPIC_SERVICE_ACCOUNT_ID": "svac_test",
            "ANTHROPIC_WORKSPACE_ID": "wrkspc_test",
            "ANTHROPIC_IDENTITY_TOKEN_FILE": "/run/secrets/anthropic/token",
        },
        {
            "ANTHROPIC_FEDERATION_RULE_ID": "fdrl_test",
            "ANTHROPIC_ORGANIZATION_ID": "organization-test",
            "ANTHROPIC_SERVICE_ACCOUNT_ID": "svac_test",
            "ANTHROPIC_IDENTITY_TOKEN": "identity-token",
        },
        {"ANTHROPIC_API_KEY": "default-secret"},
        {"ANTHROPIC_AUTH_TOKEN": "bearer-token"},
        {
            "ANTHROPIC_API_KEY": "",
            "ANTHROPIC_PROFILE": "fallback-profile",
        },
        {
            "ANTHROPIC_AUTH_TOKEN": "",
            "ANTHROPIC_API_KEY": "fallback-api-key",
            "ANTHROPIC_PROFILE": "fallback-profile",
        },
    ],
)
def test_build_options_forwards_anthropic_auth_environment(
    claude_payload, auth_environment
):
    model = claude_payload["config"]["models"]["default"]
    model.pop("api_key_env")
    claude_payload["runtime_context"]["environment"].pop("env")
    for name in ANTHROPIC_AUTH_ENV_NAMES:
        os.environ.pop(name, None)
    os.environ["FABRIC_UNRELATED_SECRET"] = "do-not-forward"
    os.environ.update(auth_environment)

    options = build_options(claude_payload)

    forwarded_auth_environment = {
        name: options.env[name]
        for name in ANTHROPIC_AUTH_ENV_NAMES
        if name in options.env
    }
    assert forwarded_auth_environment == auth_environment
    assert options.env["FABRIC_UNRELATED_SECRET"] == ""


def test_build_options_preserves_unix_user_for_cached_login(
    claude_payload,
):
    os.environ["USER"] = "fabric-user"

    options = build_options(claude_payload)

    assert options.env["USER"] == "fabric-user"


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (TimeoutError("raw deadline secret"), "claude_timed_out"),
        (CLINotFoundError("raw path", "/secret/claude"), "claude_cli_not_found"),
        (CLIConnectionError("raw connection"), "claude_connection_failed"),
        (
            ProcessError("raw process", exit_code=9, stderr="secret"),
            "claude_process_failed",
        ),
        (CLIJSONDecodeError("secret-json", ValueError("bad")), "claude_invalid_json"),
        (
            MessageParseError("raw parse", data={"secret": "value"}),
            "claude_message_parse_failed",
        ),
        (ClaudeSDKError("raw sdk"), "claude_failed"),
    ],
)
def test_sdk_errors_are_structured_without_raw_provider_data(error, code):
    output = adapter.sdk_failure(error)
    serialized = json.dumps(output)

    assert output["error"]["code"] == code
    assert "secret" not in serialized
    assert "raw " not in serialized


def test_error_result_is_normalized_as_failure(claude_payload):
    result = ResultMessage(
        subtype="error_max_turns",
        duration_ms=100,
        duration_api_ms=80,
        is_error=True,
        num_turns=4,
        session_id="claude-session",
        errors=["provider-specific failure"],
        api_error_status=404,
    )

    output = adapter.normalize_result([], result)

    assert output["failed"] is True
    assert output["error"] == {
        "code": "claude_result_failed",
        "message": "Claude returned an error result",
        "retryable": False,
        "metadata": {"subtype": "error_max_turns", "api_error_status": 404},
    }


def test_error_subtype_is_failure_when_sdk_flag_is_false(claude_payload):
    result = ResultMessage(
        subtype="error_max_budget_usd",
        duration_ms=100,
        duration_api_ms=80,
        is_error=False,
        num_turns=4,
        session_id="claude-session",
    )

    output = adapter.normalize_result([], result)

    assert output["completed"] is False
    assert output["failed"] is True
    assert output["error"]["metadata"] == {"subtype": "error_max_budget_usd"}


def test_main_serves_persistent_runtime(monkeypatch):
    serve = MagicMock()
    monkeypatch.setattr(adapter.lifecycle, "serve", serve)

    adapter.main()

    serve.assert_called_once_with(
        adapter.ClaudeRuntime, config_loader=AgentConfig.from_mapping
    )


@pytest.mark.parametrize("hosts", [["MODEL.TEST."], []])
def test_claude_relay_propagates_explicit_http_model_hosts(
    relay_payload, monkeypatch, tmp_path, hosts
):
    relay_payload["config"]["harness"]["settings"]["insecure_http_model_hosts"] = hosts
    monkeypatch.setattr(
        adapter.relay_gateway,
        "resolve_relay_command",
        MagicMock(return_value=tmp_path / "nemo-relay"),
    )
    monkeypatch.setattr(
        adapter.relay_gateway,
        "relay_cli_contract",
        MagicMock(
            return_value=adapter.relay_gateway.RelayCliContract(version=(0, 11, 0))
        ),
    )
    monkeypatch.setattr(adapter, "_stage_relay_plugin", MagicMock())
    relay = prepare_claude_relay(relay_payload)
    with relay.gateway.config_path.open("rb") as stream:
        config = tomllib.load(stream)
    assert config["upstream"]["insecure_http_model_hosts"] == (
        ["model.test"] if hosts else []
    )
    assert config["agents"]["claude"]["command"] == "claude"


@pytest.mark.parametrize(
    ("hosts", "version", "message"),
    [
        (["model.test:80"], (0, 11, 0), "insecure_http_model_hosts"),
        (["model.test"], (0, 10, 4), ">=0.11.0"),
        ([], (0, 10, 4), ">=0.11.0"),
    ],
)
def test_claude_relay_reports_invalid_or_unsupported_http_model_hosts(
    relay_payload, monkeypatch, tmp_path, hosts, version, message
):
    relay_payload["config"]["harness"]["settings"]["insecure_http_model_hosts"] = hosts
    monkeypatch.setattr(
        adapter.relay_gateway,
        "resolve_relay_command",
        MagicMock(return_value=tmp_path / "nemo-relay"),
    )
    monkeypatch.setattr(
        adapter.relay_gateway,
        "relay_cli_contract",
        MagicMock(return_value=adapter.relay_gateway.RelayCliContract(version=version)),
    )
    write_configs = MagicMock()
    monkeypatch.setattr(adapter.common_utils, "write_relay_configs", write_configs)
    with pytest.raises(adapter.AdapterRelayError, match=message) as caught:
        prepare_claude_relay(relay_payload)

    assert caught.value.code == "claude_relay_invalid_http_model_hosts"
    assert isinstance(caught.value.__cause__, adapter.RelayHttpModelError)
    write_configs.assert_not_called()
