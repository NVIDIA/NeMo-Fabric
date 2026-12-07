# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Planning validation for descriptor-owned harness settings schemas."""

from __future__ import annotations

import json
import re
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import nemo_fabric.client as client_module
import pytest
from _utils.configs import minimal_config
from nemo_fabric import Fabric
from nemo_fabric import FabricConfigError
from nemo_fabric import ToolsConfig


ROOT = Path(__file__).resolve().parents[2]
ADAPTER_DESCRIPTORS = {
    "nvidia.fabric.claude": (
        ROOT / "adapters" / "python" / "claude" / "claude.fabric-adapter.json"
    ),
    "nvidia.fabric.codex": (
        ROOT / "adapters" / "python" / "codex" / "codex.fabric-adapter.json"
    ),
    "nvidia.fabric.langchain.deepagents": (
        ROOT / "adapters" / "python" / "deepagents" / "deepagents.fabric-adapter.json"
    ),
    "nvidia.fabric.hermes": (
        ROOT / "adapters" / "python" / "hermes" / "hermes.fabric-adapter.json"
    ),
    "nvidia.fabric.openclaw": (
        ROOT / "adapters" / "python" / "openclaw" / "openclaw.fabric-adapter.json"
    ),
    "nvidia.fabric.openhands": (
        ROOT / "adapters" / "python" / "openhands" / "openhands.fabric-adapter.json"
    ),
    "nvidia.fabric.remote-agent": (
        ROOT
        / "adapters"
        / "python"
        / "remote-agent"
        / "remote-agent.fabric-adapter.json"
    ),
}


_config = partial(
    minimal_config,
    name="harness-settings-validation",
    adapter_id="nvidia.fabric.claude",
    resolution="preinstalled",
)


@pytest.mark.parametrize(
    ("adapter_id", "settings"),
    [
        pytest.param(
            "nvidia.fabric.claude",
            {
                "setting_sources": ["user", "project", "local"],
                "max_budget_usd": 1.5,
                "max_buffer_size": 33554432,
                "reasoning_effort": "max",
                "permission_mode": "dontAsk",
            },
            id="claude",
        ),
        pytest.param(
            "nvidia.fabric.codex",
            {
                "sandbox": "workspace-write",
                "approval_mode": "deny_all",
                "developer_instructions": "Review the implementation.",
                "personality": "pragmatic",
                "reasoning_effort": "ultra",
                "service_tier": "priority",
                "output_schema": {
                    "type": "object",
                    "properties": {"summary": {"type": "string"}},
                },
                "config_overrides": {
                    "features.apps": False,
                    "web_search": "disabled",
                },
            },
            id="codex",
        ),
        pytest.param(
            "nvidia.fabric.langchain.deepagents",
            {
                "reasoning_effort": "none",
                "deepagents": {
                    "backend": {"type": "local_shell"},
                    "interrupt_on": {
                        "write_file": True,
                        "delete_file": {
                            "allowed_decisions": ["approve", "reject"],
                            "description": "Approve destructive changes.",
                            "args_schema": {"type": "object"},
                        },
                    },
                    "subagents": [
                        {
                            "name": "researcher",
                            "description": "Researches the requested topic.",
                            "system_prompt": "Return concise findings.",
                            "model": "openai:gpt-5.5",
                            "interrupt_on": {"write_file": True},
                            "skills": ["/skills/research"],
                            "response_format": {
                                "type": "object",
                                "properties": {"findings": {"type": "string"}},
                            },
                        },
                        {
                            "name": "remote-researcher",
                            "description": "Runs research asynchronously.",
                            "graph_id": "researcher",
                            "url": "https://agents.example.test",
                            "headers": {"X-Test": "value"},
                        },
                    ],
                },
            },
            id="deepagents",
        ),
        pytest.param(
            "nvidia.fabric.hermes",
            {
                "reasoning_config": {"enabled": True, "effort": "medium"},
                "plugins_enabled": ["custom/plugin"],
                "save_trajectories": True,
                "max_tokens": 1024,
                "terminal_timeout": 90,
            },
            id="hermes",
        ),
        pytest.param(
            "nvidia.fabric.openclaw",
            {
                "openclaw_command": "/opt/openclaw/bin/openclaw",
                "port_range": {"start": 19001, "end": 19111},
                "startup_timeout_seconds": 20,
                "shutdown_timeout_seconds": 5,
                "connect_timeout_seconds": 3,
                "read_timeout_seconds": 300,
                "channel_config": {
                    "channels": {"telegram": {"enabled": True}},
                    "bindings": [
                        {
                            "agentId": "default",
                            "match": {
                                "channel": "telegram",
                                "accountId": "*",
                            },
                        }
                    ],
                },
            },
            id="openclaw",
        ),
        *[
            pytest.param(
                "nvidia.fabric.hermes",
                {
                    "auxiliary": {
                        "title_generation": {"enabled": False},
                        "background_review": {"enabled": True},
                    },
                    "tools": {"tool_search": {"enabled": value}},
                },
                id=f"hermes-native-controls-{value}",
            )
            for value in (True, False, "auto", "on", "off")
        ],
        pytest.param(
            "nvidia.fabric.hermes",
            {"security": {"fake_ip_ranges": ["198.18.0.0/15"]}},
            id="hermes-fake-ip-ranges",
        ),
        *[
            pytest.param(
                "nvidia.fabric.openclaw",
                {
                    "agents": {
                        "defaults": {
                            "heartbeat": {"every": every},
                            "compaction": {"memoryFlush": {"enabled": False}},
                        }
                    },
                    "tools": {
                        "exec": {"notifyOnExit": False},
                        "toolSearch": False,
                        "codeMode": True,
                    },
                    "plugins": {
                        "bundled": {
                            "entries": {
                                "memory-core": {
                                    "config": {"dreaming": {"enabled": False}}
                                }
                            }
                        }
                    },
                },
                id=f"openclaw-native-controls-{every}",
            )
            for every in ("0m", "30m", "1h30m", "500ms", "1.5h")
        ],
        pytest.param(
            "nvidia.fabric.openclaw",
            {
                "tools": {
                    "web": {
                        "fetch": {
                            "ssrfPolicy": {
                                "allowRfc2544BenchmarkRange": True,
                                "allowIpv6UniqueLocalRange": True,
                            }
                        }
                    }
                }
            },
            id="openclaw-web-fetch-fake-ip-ranges",
        ),
        pytest.param(
            "nvidia.fabric.openhands",
            {"condenser": "none"},
            id="openhands",
        ),
        pytest.param(
            "nvidia.fabric.remote-agent",
            {
                "base_url": "https://agents.example.test/v1",
                "api_type": "anthropic-messages",
                "connect_timeout_seconds": 5,
                "read_timeout_seconds": 120,
            },
            id="remote-agent",
        ),
    ],
)
def test_repository_settings_are_validated_and_preserved(
    tmp_path: Path,
    adapter_id: str,
    settings: dict[str, Any],
):
    config = _config(settings, adapter_id=adapter_id)
    if adapter_id == "nvidia.fabric.langchain.deepagents":
        config.tools = ToolsConfig(blocked=["execute"])
    if adapter_id == "nvidia.fabric.hermes":
        config.runtime.keep_state = True
        config.runtime.artifacts = tmp_path / "artifacts"
    plan = Fabric().plan(config, base_dir=tmp_path)

    assert plan.config.harness.settings == settings
    assert plan["adapter_descriptor"]["provenance"][0]["source"] == "bundled"
    assert Path(plan["adapter_descriptor"]["provenance"][0]["path"]).samefile(
        ADAPTER_DESCRIPTORS[adapter_id]
    )


@pytest.mark.parametrize(
    "adapter_id",
    [
        adapter_id
        for adapter_id in ADAPTER_DESCRIPTORS
        if adapter_id != "nvidia.fabric.remote-agent"
    ],
)
def test_settings_schema_defaults_are_not_applied(
    tmp_path: Path,
    adapter_id: str,
):
    plan = Fabric().plan(
        _config({}, adapter_id=adapter_id),
        base_dir=tmp_path,
    )

    assert plan.config.harness.settings == {}


def test_openclaw_rejects_agent_runtime_setting(tmp_path: Path):
    with pytest.raises(FabricConfigError, match="harness.settings.agent_runtime"):
        Fabric().plan(
            _config(
                {"agent_runtime": "codex"},
                adapter_id="nvidia.fabric.openclaw",
            ),
            base_dir=tmp_path,
        )


@pytest.mark.parametrize(
    "channel", ["telegram", "discord", "slack", "msteams", "wechat"]
)
def test_openclaw_channel_examples_match_descriptor_schema(
    tmp_path: Path, channel: str
):
    settings = json.loads(
        (ROOT / f"adapters/python/openclaw/examples/channels/{channel}.json").read_text(
            encoding="utf-8"
        )
    )

    plan = Fabric().plan(
        _config(settings, adapter_id="nvidia.fabric.openclaw"), base_dir=tmp_path
    )

    assert plan.config.harness.settings == settings


@pytest.mark.parametrize(
    ("channels", "field"),
    [
        pytest.param(
            {"telegram": {"botToken": "123456:raw-secret"}},
            "channels.telegram.botToken",
            id="raw-secret",
        ),
        pytest.param(
            {
                "discord": {
                    "accounts": {
                        "support": {
                            "token": {
                                "source": "exec",
                                "provider": "default",
                                "id": "vault read discord",
                            }
                        }
                    }
                }
            },
            "channels.discord.accounts.support.token",
            id="exec-secret-ref",
        ),
        pytest.param(
            {"telegram": {"tokenFile": "/run/secrets/telegram"}},
            "channels.telegram.tokenFile",
            id="token-file",
        ),
        pytest.param(
            {"msteams": {"appPassword": "raw-teams-secret"}},
            "channels.msteams.appPassword",
            id="teams-raw-secret",
        ),
        pytest.param({"whatsapp": {"enabled": True}}, "channels", id="whatsapp"),
    ],
)
def test_openclaw_channel_schema_rejects_unsupported_settings(
    tmp_path: Path, channels: dict[str, Any], field: str
):
    settings = {
        "channel_config": {
            "channels": channels,
            "bindings": [{"agentId": "default", "match": {"channel": "telegram"}}],
        }
    }

    with pytest.raises(
        FabricConfigError, match=re.escape(f"harness.settings.channel_config.{field}")
    ):
        Fabric().plan(
            _config(settings, adapter_id="nvidia.fabric.openclaw"), base_dir=tmp_path
        )


def test_remote_agent_settings_schema_default_is_not_applied(tmp_path: Path):
    plan = Fabric().plan(
        _config(
            {"base_url": "https://agents.example.test/v1"},
            adapter_id="nvidia.fabric.remote-agent",
        ),
        base_dir=tmp_path,
    )

    assert plan.config.harness.settings == {
        "base_url": "https://agents.example.test/v1"
    }


def test_remote_agent_rejects_unknown_api_type(tmp_path: Path):
    with pytest.raises(FabricConfigError, match="harness.settings.api_type"):
        Fabric().plan(
            _config(
                {
                    "base_url": "https://agents.example.test/v1",
                    "api_type": "unsupported",
                },
                adapter_id="nvidia.fabric.remote-agent",
            ),
            base_dir=tmp_path,
        )


@pytest.mark.parametrize("setting", ["connect_timeout_seconds", "read_timeout_seconds"])
def test_remote_agent_rejects_nonpositive_timeout(tmp_path: Path, setting: str):
    with pytest.raises(FabricConfigError, match=f"harness.settings.{setting}"):
        Fabric().plan(
            _config(
                {
                    "base_url": "https://agents.example.test/v1",
                    setting: 0,
                },
                adapter_id="nvidia.fabric.remote-agent",
            ),
            base_dir=tmp_path,
        )


def test_remote_agent_accepts_relay_atof_for_invoke_stream(tmp_path: Path):
    config = _config(
        {
            "base_url": "https://agents.example.test/v1",
            "relay_streaming": True,
        },
        adapter_id="nvidia.fabric.remote-agent",
    ).enable_relay()

    plan = Fabric().plan(config, base_dir=tmp_path)

    assert plan["telemetry_plan"]["relay_enabled"] is True
    assert plan["telemetry_plan"]["providers"] == ["relay"]
    assert plan["telemetry_plan"]["adapter_outputs"] == ["atof"]
    assert plan["adapter_descriptor"]["descriptor"]["capabilities"]["streaming"]


def test_openclaw_accepts_relay(tmp_path: Path):
    config = _config(
        {"relay_plugin_path": "node_modules/nemo-relay-openclaw"},
        adapter_id="nvidia.fabric.openclaw",
    ).enable_relay()

    plan = Fabric().plan(config, base_dir=tmp_path)

    assert plan["telemetry_plan"]["relay_enabled"] is True
    assert plan["telemetry_plan"]["providers"] == ["relay"]


@pytest.mark.parametrize(
    ("adapter_id", "settings", "settings_path"),
    [
        pytest.param(
            "nvidia.fabric.claude",
            {"unknown": True},
            "harness.settings.unknown",
            id="claude-unknown",
        ),
        pytest.param(
            "nvidia.fabric.claude",
            {"python": True},
            "harness.settings.python",
            id="claude-legacy-python",
        ),
        pytest.param(
            "nvidia.fabric.claude",
            {"setting_sources": "project"},
            "harness.settings.setting_sources",
            id="claude-setting-sources-type",
        ),
        pytest.param(
            "nvidia.fabric.claude",
            {"setting_sources": ["project", "invalid"]},
            "harness.settings.setting_sources.1",
            id="claude-setting-sources-item",
        ),
        pytest.param(
            "nvidia.fabric.claude",
            {"max_budget_usd": "1"},
            "harness.settings.max_budget_usd",
            id="claude-budget-type",
        ),
        pytest.param(
            "nvidia.fabric.claude",
            {"max_budget_usd": 0},
            "harness.settings.max_budget_usd",
            id="claude-budget-range",
        ),
        pytest.param(
            "nvidia.fabric.claude",
            {"max_budget_usd": True},
            "harness.settings.max_budget_usd",
            id="claude-budget-boolean",
        ),
        pytest.param(
            "nvidia.fabric.claude",
            {"max_buffer_size": 1.5},
            "harness.settings.max_buffer_size",
            id="claude-buffer-size-type",
        ),
        pytest.param(
            "nvidia.fabric.claude",
            {"max_buffer_size": 0},
            "harness.settings.max_buffer_size",
            id="claude-buffer-size-range",
        ),
        pytest.param(
            "nvidia.fabric.claude",
            {"max_buffer_size": True},
            "harness.settings.max_buffer_size",
            id="claude-buffer-size-boolean",
        ),
        pytest.param(
            "nvidia.fabric.claude",
            {"reasoning_effort": "ultra"},
            "harness.settings.reasoning_effort",
            id="claude-effort-value",
        ),
        pytest.param(
            "nvidia.fabric.claude",
            {"reasoning_effort": True},
            "harness.settings.reasoning_effort",
            id="claude-effort-type",
        ),
        pytest.param(
            "nvidia.fabric.claude",
            {"effort": "max"},
            "harness.settings.effort",
            id="claude-legacy-effort-key",
        ),
        pytest.param(
            "nvidia.fabric.claude",
            {"permission_mode": False},
            "harness.settings.permission_mode",
            id="claude-permission-mode-type",
        ),
        pytest.param(
            "nvidia.fabric.claude",
            {"permission_mode": "invalid"},
            "harness.settings.permission_mode",
            id="claude-permission-mode",
        ),
        pytest.param(
            "nvidia.fabric.codex",
            {"base_instructions": "legacy"},
            "harness.settings.base_instructions",
            id="codex-normalized-base-instructions",
        ),
        pytest.param(
            "nvidia.fabric.codex",
            {"sandbox": "invalid"},
            "harness.settings.sandbox",
            id="codex-sandbox",
        ),
        pytest.param(
            "nvidia.fabric.codex",
            {"approval_mode": "ask"},
            "harness.settings.approval_mode",
            id="codex-approval-mode",
        ),
        pytest.param(
            "nvidia.fabric.codex",
            {"developer_instructions": ""},
            "harness.settings.developer_instructions",
            id="codex-developer-instructions",
        ),
        pytest.param(
            "nvidia.fabric.codex",
            {"personality": "terse"},
            "harness.settings.personality",
            id="codex-personality",
        ),
        pytest.param(
            "nvidia.fabric.codex",
            {"reasoning_effort": False},
            "harness.settings.reasoning_effort",
            id="codex-reasoning-effort",
        ),
        pytest.param(
            "nvidia.fabric.codex",
            {"reasoning_effort": "unknown"},
            "harness.settings.reasoning_effort",
            id="codex-reasoning-effort-value",
        ),
        pytest.param(
            "nvidia.fabric.codex",
            {"service_tier": ""},
            "harness.settings.service_tier",
            id="codex-service-tier",
        ),
        pytest.param(
            "nvidia.fabric.codex",
            {"output_schema": []},
            "harness.settings.output_schema",
            id="codex-output-schema",
        ),
        pytest.param(
            "nvidia.fabric.codex",
            {"config_overrides": {"features..apps": False}},
            "harness.settings.config_overrides",
            id="codex-config-override-key",
        ),
        pytest.param(
            "nvidia.fabric.langchain.deepagents",
            {"deepagents": []},
            "harness.settings.deepagents",
            id="deepagents-root-type",
        ),
        pytest.param(
            "nvidia.fabric.langchain.deepagents",
            {"deepagents": {"unknown": True}},
            "harness.settings.deepagents.unknown",
            id="deepagents-unknown",
        ),
        pytest.param(
            "nvidia.fabric.langchain.deepagents",
            {"deepagents": {"interrupt_on": {"write_file": "yes"}}},
            "harness.settings.deepagents.interrupt_on.write_file",
            id="deepagents-interrupt-policy",
        ),
        pytest.param(
            "nvidia.fabric.langchain.deepagents",
            {
                "deepagents": {
                    "interrupt_on": {"write_file": {"allowed_decisions": ["allow"]}}
                }
            },
            "harness.settings.deepagents.interrupt_on.write_file",
            id="deepagents-interrupt-decision",
        ),
        pytest.param(
            "nvidia.fabric.langchain.deepagents",
            {"deepagents": {"subagents": [{"name": "researcher"}]}},
            "harness.settings.deepagents.subagents.0",
            id="deepagents-subagent-required-fields",
        ),
        pytest.param(
            "nvidia.fabric.langchain.deepagents",
            {"deepagents": {"backend": {"type": "sandbox"}}},
            "harness.settings.deepagents.backend.type",
            id="deepagents-backend-type",
        ),
        pytest.param(
            "nvidia.fabric.langchain.deepagents",
            {"deepagents": {"backend": {"type": "local_shell", "root_dir": "/tmp"}}},
            "harness.settings.deepagents.backend.root_dir",
            id="deepagents-backend-unknown-field",
        ),
        pytest.param(
            "nvidia.fabric.hermes",
            {"max_iterations": 4},
            "harness.settings.max_iterations",
            id="hermes-normalized-max-turns",
        ),
        pytest.param(
            "nvidia.fabric.hermes",
            {"reasoning_config": {"effort": "extreme"}},
            "harness.settings.reasoning_config.effort",
            id="hermes-reasoning-effort",
        ),
        pytest.param(
            "nvidia.fabric.hermes",
            {"reasoning_config": {"budget": 1024}},
            "harness.settings.reasoning_config.budget",
            id="hermes-reasoning-unknown",
        ),
        pytest.param(
            "nvidia.fabric.hermes",
            {"plugins_enabled": [""]},
            "harness.settings.plugins_enabled.0",
            id="hermes-plugin-id",
        ),
        pytest.param(
            "nvidia.fabric.hermes",
            {"save_trajectories": "yes"},
            "harness.settings.save_trajectories",
            id="hermes-save-trajectories",
        ),
        pytest.param(
            "nvidia.fabric.hermes",
            {"max_tokens": 0},
            "harness.settings.max_tokens",
            id="hermes-max-tokens",
        ),
        pytest.param(
            "nvidia.fabric.hermes",
            {"terminal_timeout": False},
            "harness.settings.terminal_timeout",
            id="hermes-terminal-timeout",
        ),
        pytest.param(
            "nvidia.fabric.hermes",
            {"tools": {"tool_search": {"enabled": "maybe"}}},
            "harness.settings.tools.tool_search.enabled",
            id="hermes-tool-search-value",
        ),
        pytest.param(
            "nvidia.fabric.hermes",
            {"tools": {"tool_search": {"enabled": 1}}},
            "harness.settings.tools.tool_search.enabled",
            id="hermes-tool-search-type",
        ),
        pytest.param(
            "nvidia.fabric.hermes",
            {"tools": {"tool_search": {"enabled": "On"}}},
            "harness.settings.tools.tool_search.enabled",
            id="hermes-tool-search-case",
        ),
        pytest.param(
            "nvidia.fabric.hermes",
            {"tools": {"tool_search": {"threshold_pct": 5}}},
            "harness.settings.tools.tool_search.threshold_pct",
            id="hermes-tool-search-unknown",
        ),
        pytest.param(
            "nvidia.fabric.hermes",
            {"tools": {"enabled": ["file"]}},
            "harness.settings.tools.enabled",
            id="hermes-native-tools-not-normalized",
        ),
        pytest.param(
            "nvidia.fabric.hermes",
            {"auxiliary": {"title_generation": {"enabled": "false"}}},
            "harness.settings.auxiliary.title_generation.enabled",
            id="hermes-title-generation-type",
        ),
        pytest.param(
            "nvidia.fabric.hermes",
            {"auxiliary": {"background_review": {"enabled": 0}}},
            "harness.settings.auxiliary.background_review.enabled",
            id="hermes-background-review-type",
        ),
        pytest.param(
            "nvidia.fabric.hermes",
            {"auxiliary": {"title_generation": {"model": "fast"}}},
            "harness.settings.auxiliary.title_generation.model",
            id="hermes-title-generation-unknown",
        ),
        pytest.param(
            "nvidia.fabric.hermes",
            {"auxiliary": {"compression": {"enabled": False}}},
            "harness.settings.auxiliary.compression",
            id="hermes-auxiliary-unknown-task",
        ),
        pytest.param(
            "nvidia.fabric.hermes",
            {"memory": {"memory_enabled": False}},
            "harness.settings.memory",
            id="hermes-memory-deferred",
        ),
        pytest.param(
            "nvidia.fabric.hermes",
            {"security": {"fake_ip_ranges": "198.18.0.0/15"}},
            "harness.settings.security.fake_ip_ranges",
            id="hermes-fake-ip-ranges-type",
        ),
        *[
            pytest.param(
                "nvidia.fabric.hermes",
                {"security": {"fake_ip_ranges": ranges}},
                "harness.settings.security.fake_ip_ranges",
                id=f"hermes-fake-ip-ranges-{reason}",
            )
            for ranges, reason in [
                ([""], "empty-item"),
                ([1], "non-string-item"),
                (["198.18.0.0/15", "198.18.0.0/15"], "duplicate-items"),
            ]
        ],
        pytest.param(
            "nvidia.fabric.hermes",
            {"security": {"allow_private_urls": True}},
            "harness.settings.security.allow_private_urls",
            id="hermes-allow-private-urls-undeclared",
        ),
        pytest.param(
            "nvidia.fabric.openclaw",
            {"agents": {"defaults": {"heartbeat": {"every": "30 minutes"}}}},
            "harness.settings.agents.defaults.heartbeat.every",
            id="openclaw-heartbeat-typo",
        ),
        pytest.param(
            "nvidia.fabric.openclaw",
            {"agents": {"defaults": {"heartbeat": {"every": "30"}}}},
            "harness.settings.agents.defaults.heartbeat.every",
            id="openclaw-heartbeat-unitless",
        ),
        pytest.param(
            "nvidia.fabric.openclaw",
            {"agents": {"defaults": {"heartbeat": {"every": 30}}}},
            "harness.settings.agents.defaults.heartbeat.every",
            id="openclaw-heartbeat-type",
        ),
        pytest.param(
            "nvidia.fabric.openclaw",
            {"agents": {"defaults": {"heartbeat": {"target": "last"}}}},
            "harness.settings.agents.defaults.heartbeat.target",
            id="openclaw-heartbeat-unknown",
        ),
        pytest.param(
            "nvidia.fabric.openclaw",
            {"agents": {"defaults": {"workspace": "/tmp"}}},
            "harness.settings.agents.defaults.workspace",
            id="openclaw-generated-agent-default",
        ),
        pytest.param(
            "nvidia.fabric.openclaw",
            {"agents": {"list": []}},
            "harness.settings.agents.list",
            id="openclaw-agents-unknown",
        ),
        pytest.param(
            "nvidia.fabric.openclaw",
            {"agents": {"defaults": {"compaction": {"memoryFlush": {"enabled": 1}}}}},
            "harness.settings.agents.defaults.compaction.memoryFlush.enabled",
            id="openclaw-memory-flush-type",
        ),
        pytest.param(
            "nvidia.fabric.openclaw",
            {"tools": {"exec": {"notifyOnExit": "false"}}},
            "harness.settings.tools.exec.notifyOnExit",
            id="openclaw-notify-on-exit-type",
        ),
        pytest.param(
            "nvidia.fabric.openclaw",
            {"tools": {"toolSearch": {"enabled": False}}},
            "harness.settings.tools.toolSearch",
            id="openclaw-tool-search-type",
        ),
        pytest.param(
            "nvidia.fabric.openclaw",
            {"tools": {"codeMode": "auto"}},
            "harness.settings.tools.codeMode",
            id="openclaw-code-mode-type",
        ),
        pytest.param(
            "nvidia.fabric.openclaw",
            {
                "tools": {
                    "web": {
                        "fetch": {"ssrfPolicy": {"allowRfc2544BenchmarkRange": "true"}}
                    }
                }
            },
            "harness.settings.tools.web.fetch.ssrfPolicy.allowRfc2544BenchmarkRange",
            id="openclaw-web-fetch-benchmark-range-type",
        ),
        pytest.param(
            "nvidia.fabric.openclaw",
            {
                "tools": {
                    "web": {
                        "fetch": {
                            "ssrfPolicy": {"dangerouslyAllowPrivateNetwork": True}
                        }
                    }
                }
            },
            "harness.settings.tools.web.fetch.ssrfPolicy.dangerouslyAllowPrivateNetwork",
            id="openclaw-web-fetch-private-network-undeclared",
        ),
        pytest.param(
            "nvidia.fabric.openclaw",
            {"tools": {"allow": ["exec"]}},
            "harness.settings.tools.allow",
            id="openclaw-native-tools-not-normalized",
        ),
        pytest.param(
            "nvidia.fabric.openclaw",
            {"plugins": {"bundled": {"entries": {"memory-core": {"install": "npm"}}}}},
            "harness.settings.plugins.bundled.entries.memory-core.install",
            id="openclaw-memory-core-unknown",
        ),
        pytest.param(
            "nvidia.fabric.openclaw",
            {"plugins": {"external": {"entries": {"other": {"enabled": "yes"}}}}},
            "harness.settings.plugins.external.entries.other.enabled",
            id="openclaw-plugin-enabled-type",
        ),
        pytest.param(
            "nvidia.fabric.openclaw",
            {
                "plugins": {
                    "bundled": {"entries": {"fabric-shared-config": {"enabled": True}}}
                }
            },
            "harness.settings.plugins.bundled.entries.fabric-shared-config",
            id="openclaw-plugin-reserved",
        ),
        pytest.param(
            "nvidia.fabric.openclaw",
            {
                "plugins": {
                    "bundled": {
                        "entries": {
                            "memory-core": {"config": {"dreaming": {"enabled": "no"}}}
                        }
                    }
                }
            },
            "harness.settings.plugins.bundled.entries.memory-core.config.dreaming.enabled",
            id="openclaw-dreaming-type",
        ),
        pytest.param(
            "nvidia.fabric.openhands",
            {"condenser": "llm_summarizing"},
            "harness.settings.condenser",
            id="openhands-condenser",
        ),
    ],
)
def test_invalid_settings_report_resolved_descriptor_and_path(
    tmp_path: Path,
    adapter_id: str,
    settings: dict[str, Any],
    settings_path: str,
):
    with pytest.raises(FabricConfigError) as caught:
        Fabric().plan(
            _config(settings, adapter_id=adapter_id),
            base_dir=tmp_path,
        )

    message = str(caught.value)
    assert adapter_id in message
    assert str(ADAPTER_DESCRIPTORS[adapter_id].resolve()) in message
    assert settings_path in message


@pytest.mark.parametrize("effort", ["invalid", "", None, True, 1, [], {}])
def test_deepagents_rejects_invalid_reasoning_effort(tmp_path, effort):
    with pytest.raises(FabricConfigError, match="harness.settings.reasoning_effort"):
        Fabric().plan(
            _config(
                {"reasoning_effort": effort},
                adapter_id="nvidia.fabric.langchain.deepagents",
            ),
            base_dir=tmp_path,
        )


def test_unknown_adapter_fails_before_settings_validation(tmp_path: Path):
    with pytest.raises(FabricConfigError) as caught:
        Fabric().plan(
            _config({"unknown": True}, adapter_id="test.fabric.missing"),
            base_dir=tmp_path,
        )

    message = str(caught.value)
    assert "unknown adapter `test.fabric.missing`" in message
    assert "invalid harness settings" not in message


def test_unknown_adapter_precedes_legacy_python_setting_type(tmp_path: Path):
    with pytest.raises(FabricConfigError) as caught:
        Fabric().plan(
            _config({"python": True}, adapter_id="test.fabric.missing"),
            base_dir=tmp_path,
        )

    message = str(caught.value)
    assert "unknown adapter `test.fabric.missing`" in message
    assert "expected path string" not in message


async def test_invalid_settings_fail_before_runtime_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    runtime_start = MagicMock()
    monkeypatch.setattr(client_module._native, "start_runtime", runtime_start)

    with pytest.raises(FabricConfigError):
        await Fabric().start_runtime(
            _config({"unknown": True}),
            base_dir=tmp_path,
        )

    runtime_start.assert_not_called()


@pytest.mark.parametrize("operation", ["plan", "inspect"])
@pytest.mark.parametrize(
    "selection",
    [
        {"plugins_enabled": ["selected"]},
        {"plugins": {"bundled": {"entries": {"selected": {"enabled": True}}}}},
        {
            "plugins": {
                "external": {
                    "entries": {"selected": {"enabled": True}},
                    "paths": ["/plugins/selected"],
                }
            }
        },
    ],
)
@pytest.mark.parametrize("missing", ["keep_state", "sdk"])
def test_hermes_explicit_plugins_require_durable_sdk_at_admission(
    tmp_path, operation, selection, missing
):
    import json
    from nemo_fabric import RuntimeConfig
    from nemo_fabric.capabilities import inspect_adapter

    config = _config(selection, adapter_id="nvidia.fabric.hermes")
    config.runtime = RuntimeConfig(keep_state=True, artifacts=tmp_path / "artifacts")
    descriptor = json.loads(ADAPTER_DESCRIPTORS["nvidia.fabric.hermes"].read_text())

    def admit():
        if operation == "plan":
            return Fabric().plan(config, base_dir=tmp_path)
        return inspect_adapter(config, descriptor, diagnostics=False)

    admit()
    if missing == "keep_state":
        config.runtime.keep_state = False
    if missing == "sdk":
        config.harness.settings.update(
            {
                "sdk": {"enabled": False},
                "interfaces": {"api": {"enabled": True, "port": 8755}},
            }
        )
    with pytest.raises(
        FabricConfigError, match="keep_state" if missing == "keep_state" else "sdk"
    ):
        admit()
