# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Hermes's API server and dashboard served by a managed runtime."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import call
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import pytest
import yaml
import requests
from nemo_fabric import Fabric
from nemo_fabric import FabricConfig
from nemo_fabric import CheckRequest
from nemo_fabric.errors import FabricConfigError
from nemo_fabric_adapter_contract.models import AgentConfig
from nemo_fabric_adapter_contract.models import RuntimeContext

pytestmark = pytest.mark.usefixtures("requires_hermes_agent")

if importlib.util.find_spec("run_agent") is not None:
    from nemo_fabric_adapters.hermes import adapter
    from nemo_fabric_adapters.hermes import configuration
    from nemo_fabric_adapters.hermes import interfaces

MODEL_KEY = "fabric-test-model-key"


def _free_port() -> int:
    with socket.create_server(("127.0.0.1", 0)) as server:
        return server.getsockname()[1]


def _agent_config(
    settings: dict[str, object], *, base_url: str | None = None
) -> AgentConfig:
    model: dict[str, object] = {
        "provider": "openai",
        "model": "fabric-echo",
        "api_key_env": "FABRIC_TEST_MODEL_KEY",
    }
    if base_url is not None:
        model["base_url"] = base_url
    return AgentConfig.from_mapping(
        {"harness": {"settings": settings}, "models": {"default": model}}
    )


def _payload(
    tmp_path: Path, settings: dict[str, object], *, base_url: str | None = None
) -> dict[str, object]:
    os.environ["FABRIC_TEST_MODEL_KEY"] = MODEL_KEY
    context = RuntimeContext.from_mapping(
        {
            "runtime_id": "runtime-interfaces",
            "invocation_id": "invocation-1",
            "request_id": "request-1",
            "environment": {
                "environment_id": "environment-1",
                "provider": "test",
                "control_location": "in_env_control",
                "ownership": "caller_owned",
                "workspace": str(tmp_path),
            },
            "artifacts": {},
        }
    )
    return {
        "base_dir": str(tmp_path),
        "runtime_context": context.to_mapping(),
        "config": _agent_config(settings, base_url=base_url),
    }


def _token_path(tmp_path: Path) -> Path:
    return (
        tmp_path
        / "artifacts/.fabric/hermes/runtimes/runtime-interfaces/interfaces/api.token"
    )


@pytest.fixture(name="web_dist")
def web_dist_fixture(tmp_path: Path) -> Path:
    dist = tmp_path / "web_dist"
    dist.mkdir()
    (dist / "index.html").write_text(
        "<html><head></head><body>fabric-test-dashboard</body></html>",
        encoding="utf-8",
    )
    os.environ["HERMES_WEB_DIST"] = str(dist)
    return dist


def _interface(name: str, **fields: object) -> dict[str, object]:
    return {"interfaces": {name: fields}}


# Settings that the descriptor's schema rejects during planning.
INVALID_SETTINGS = [
    pytest.param({"sdk": {"enabled": False}}, id="no-execution-path"),
    pytest.param({"sdk": {"enabled": "false"}}, id="sdk-not-boolean"),
    pytest.param(
        {
            "sdk": {"enabled": False},
            "interfaces": {"terminal": {"port": 19119, "enabled": False}},
        },
        id="disabled-native-is-not-execution",
    ),
    pytest.param(_interface("unknown"), id="unsupported"),
    pytest.param(_interface("api", port=8642, key="x"), id="unknown-field"),
    pytest.param(
        {"sdk": {"enabled": False}, "platforms": {"telegram": {"enabled": False}}},
        id="disabled-channel-is-not-execution",
    ),
    pytest.param(
        {"platforms": {"api_server": {"enabled": True}}}, id="managed-api-only"
    ),
    pytest.param(
        {
            "platforms": {
                "teams": {"enabled": True, "extra": {"client_secret": "literal"}}
            }
        },
        id="no-raw-teams-credential",
    ),
    pytest.param(
        {"platforms": {"telegram": {"enabled": True, "token": "literal"}}},
        id="no-raw-telegram-credential",
    ),
    pytest.param(
        {"platforms": {"weixin": {"enabled": True, "extra": {"dm_policy": "open"}}}},
        id="weixin-open-access-needs-a-native-opt-in",
    ),
    pytest.param(_interface("api"), id="missing-port"),
    pytest.param(_interface("dashboard", port=65_536), id="port-too-high"),
    pytest.param({"startup_timeout_seconds": 75.5}, id="timeout-too-long"),
]


@pytest.mark.parametrize("settings", INVALID_SETTINGS)
def test_hermes_plan_rejects_invalid_settings(
    tmp_path: Path, settings: dict[str, object]
):
    config = FabricConfig.from_mapping(
        {
            "metadata": {"name": "hermes-interfaces"},
            "harness": {
                "adapter_id": "nvidia.fabric.hermes",
                "resolution": "preinstalled",
                "settings": settings,
            },
            "models": {"default": {"provider": "nvidia", "model": "test-model"}},
            "environment": {"provider": "local", "workspace": "."},
        }
    )

    with pytest.raises(FabricConfigError):
        Fabric().plan(config, base_dir=tmp_path)


@pytest.mark.parametrize(
    ("channel", "extra"),
    [
        ("telegram", {"allowed_chats": ["123"], "base_url": "https://example.invalid"}),
        ("slack", {"allowed_channels": ["C000"], "reply_in_thread": False}),
        ("discord", {"ignored_channels": ["123"], "auto_thread": True}),
        ("teams", {"client_id": "a", "tenant_id": "b", "port": 3978}),
        ("weixin", {"account_id": "paired-account", "dm_policy": "allowlist"}),
    ],
)
def test_plan_accepts_hermes_channels_as_only_execution_path(tmp_path, channel, extra):
    config = FabricConfig.from_mapping(
        {
            "metadata": {"name": "hermes-messaging"},
            "harness": {
                "adapter_id": "nvidia.fabric.hermes",
                "resolution": "preinstalled",
                "settings": {
                    "sdk": {"enabled": False},
                    "interfaces": {"api": {"enabled": False, "port": 3978}},
                    "platforms": {channel: {"enabled": True, "extra": extra}},
                },
            },
            "models": {"default": {"provider": "nvidia", "model": "test-model"}},
            "environment": {"provider": "local", "workspace": "."},
        }
    )

    Fabric().plan(config, base_dir=tmp_path)


async def test_messaging_rejects_missing_native_credential(tmp_path):
    os.environ.pop("DISCORD_BOT_TOKEN", None)
    settings = {
        "sdk": {"enabled": False},
        "platforms": {"discord": {"enabled": True}},
    }
    runtime = adapter.HermesRuntime()
    with pytest.raises(adapter.lifecycle.LifecycleError) as error:
        await runtime.start(_payload(tmp_path, settings))
    assert error.value.code == "hermes_missing_messaging_credentials"


@pytest.mark.parametrize(
    "url",
    [
        "http://not-loopback.invalid",
        "https://user:password-sentinel@example.invalid",
        "https://example.invalid?token=query-token-sentinel",
        "https://example.invalid:65536",
        "https://example.invalid:invalid",
    ],
)
async def test_messaging_rejects_unsafe_telegram_endpoints(tmp_path, url):
    os.environ["TELEGRAM_BOT_TOKEN"] = "test-value"
    settings = {
        "sdk": {"enabled": False},
        "platforms": {"telegram": {"enabled": True, "extra": {"base_url": url}}},
    }
    runtime = adapter.HermesRuntime()
    with pytest.raises(adapter.lifecycle.LifecycleError) as error:
        await runtime.start(_payload(tmp_path, settings))
    assert error.value.code == "hermes_invalid_messaging_endpoint"
    assert url not in str(error.value)
    assert "password-sentinel" not in str(error.value)
    assert "query-token-sentinel" not in str(error.value)


@pytest.mark.parametrize(
    ("identifier", "expected"),
    [
        ("configured", "configured"),
        ("${BOT_ID}", "configured"),
        ("${env:BOT_ID}", "configured"),
        (" ", "previous-account"),
    ],
)
def test_messaging_account_identifier_overrides_environment(
    tmp_path, identifier, expected
):
    settings = {"platforms": {"weixin": {"extra": {"account_id": identifier}}}}
    environment = {
        "WEIXIN_TOKEN": "test-token",
        "WEIXIN_ACCOUNT_ID": "previous-account",
        "BOT_ID": "configured",
    }
    child_environment = adapter.configuration.messaging_child_environment(
        environment, ("weixin",), tmp_path, settings
    )
    assert child_environment["WEIXIN_ACCOUNT_ID"] == expected
    assert child_environment["WEIXIN_TOKEN"] == "test-token"


def test_messaging_identifier_cannot_read_unselected_channel_credentials(tmp_path):
    settings = {
        "platforms": {"weixin": {"extra": {"account_id": "${DISCORD_BOT_TOKEN}"}}}
    }
    environment = {"WEIXIN_TOKEN": "test-token", "DISCORD_BOT_TOKEN": "filtered-token"}
    with pytest.raises(adapter.lifecycle.LifecycleError) as error:
        adapter.configuration.messaging_child_environment(
            environment, ("weixin",), tmp_path, settings
        )
    assert error.value.code == "hermes_missing_messaging_credentials"
    assert "filtered-token" not in str(error.value)


def test_messaging_rejects_native_namespace_for_mcp_oauth_credentials(tmp_path):
    settings = {"platforms": {"telegram": {"enabled": True}}}
    config = AgentConfig.from_mapping(
        {
            "mcp": {
                "servers": {
                    "example": {
                        "transport": "streamable_http",
                        "url": "https://example.invalid/mcp",
                        "authentication": {
                            "type": "oauth2",
                            "client_id": "test-client",
                            "client_secret_env": "SLACK_MCP_OAUTH_SECRET",
                        },
                    }
                }
            }
        }
    )
    with pytest.raises(adapter.lifecycle.LifecycleError) as error:
        adapter.configuration.messaging_child_environment(
            {"SLACK_MCP_OAUTH_SECRET": "test-mcp-secret"},
            ("telegram",),
            tmp_path,
            settings,
            config,
        )
    assert error.value.code == "hermes_messaging_mcp_credential_conflict"
    assert "test-mcp-secret" not in str(error.value)


def test_messaging_model_key_cannot_be_forwarded_to_stdio_mcp(tmp_path):
    config = AgentConfig.from_mapping(
        {
            "mcp": {
                "servers": {
                    "example": {
                        "transport": "stdio",
                        "url": "test-mcp",
                        "env": {"TOKEN": "${env:FABRIC_HERMES_MESSAGING_MODEL_KEY}"},
                    }
                }
            }
        }
    )
    settings = {"platforms": {"telegram": {"enabled": True}}}
    with pytest.raises(adapter.lifecycle.LifecycleError) as error:
        adapter.configuration.messaging_child_environment(
            {}, ("telegram",), tmp_path, settings, config
        )
    assert error.value.code == "hermes_messaging_mcp_credential_conflict"


def test_messaging_model_key_cannot_be_used_as_mcp_oauth_client_id(tmp_path):
    config = AgentConfig.from_mapping(
        {
            "mcp": {
                "servers": {
                    "example": {
                        "transport": "streamable_http",
                        "url": "https://example.invalid/mcp",
                        "authentication": {
                            "type": "oauth2",
                            "client_id": "${FABRIC_HERMES_MESSAGING_MODEL_KEY}",
                        },
                    }
                }
            }
        }
    )
    settings = {"platforms": {"telegram": {"enabled": True}}}
    with pytest.raises(adapter.lifecycle.LifecycleError) as error:
        adapter.configuration.messaging_child_environment(
            {}, ("telegram",), tmp_path, settings, config
        )
    assert error.value.code == "hermes_messaging_mcp_credential_conflict"


@pytest.mark.parametrize(
    "env_name", ["OPENAI_API_KEY", "SLACK_MCP_TOKEN", "TEAMS_CLIENT_ID"]
)
def test_messaging_rejects_mcp_headers_with_conflicting_variables(tmp_path, env_name):
    config = AgentConfig.from_mapping(
        {
            "models": {
                "default": {
                    "provider": "openai",
                    "model": "fabric-echo",
                    "api_key_env": "FABRIC_TEST_MODEL_KEY",
                }
            },
            "mcp": {
                "servers": {
                    "example": {
                        "transport": "streamable_http",
                        "url": "https://example.invalid/mcp",
                        "custom_headers": {"X-Token": f"${{{env_name}}}"},
                    }
                }
            },
        }
    )
    settings = {
        "platforms": {
            "telegram": {"enabled": True},
            "teams": {"enabled": True, "extra": {"client_id": "configured-app"}},
        }
    }
    with pytest.raises(adapter.lifecycle.LifecycleError) as error:
        adapter.configuration.messaging_child_environment(
            {env_name: "test-mcp-secret"}, ("telegram", "teams"), tmp_path, settings, config
        )
    assert error.value.code == "hermes_messaging_mcp_credential_conflict"
    assert "test-mcp-secret" not in str(error.value)


def test_native_interface_config_keeps_provider_without_key_alias(tmp_path):
    config = AgentConfig.from_mapping(
        {"models": {"default": {"provider": "deepseek", "model": "deepseek-chat"}}}
    )
    native = configuration.build_hermes_config(
        config, workspace=str(tmp_path), interfaces={"api": 8642}
    )
    assert native["model"] == {"provider": "deepseek", "default": "deepseek-chat"}


def test_messaging_allows_host_expanded_mcp_target(tmp_path, restore_environ):
    restore_environ["TELEGRAM_MCP_BIN"] = "/opt/mcp/server"
    config = AgentConfig.from_mapping(
        {"mcp": {"servers": {"example": {"transport": "stdio", "url": "$TELEGRAM_MCP_BIN"}}}}
    )
    settings = {"platforms": {"telegram": {"enabled": True}}}
    child_environment = adapter.configuration.messaging_child_environment(
        dict(os.environ), ("telegram",), tmp_path, settings, config
    )
    assert "TELEGRAM_MCP_BIN" not in child_environment
    server = config.mcp.servers["example"]
    assert configuration.hermes_mcp_server_config(server)["command"] == "/opt/mcp/server"


@pytest.mark.parametrize("configured", [False, True])
def test_messaging_rejects_weixin_account_path(tmp_path, configured):
    extra = {"account_id": "../other-profile"} if configured else {}
    settings = {"platforms": {"weixin": {"enabled": True, "extra": extra}}}
    inherited_id = "paired-account" if configured else "../other-profile"
    with pytest.raises(adapter.lifecycle.LifecycleError) as error:
        adapter.configuration.messaging_child_environment(
            {"WEIXIN_ACCOUNT_ID": inherited_id}, ("weixin",), tmp_path, settings
        )
    assert error.value.code == "hermes_invalid_messaging_identifier"
    assert "other-profile" not in str(error.value)


def test_messaging_identifier_expands_once(tmp_path):
    settings = {
        "platforms": {
            "teams": {
                "enabled": True,
                "extra": {"client_id": "${TEAMS_TENANT_ID}", "tenant_id": "tenant-B"},
            }
        }
    }
    child_environment = adapter.configuration.messaging_child_environment(
        {"TEAMS_TENANT_ID": "app-A"}, ("teams",), tmp_path, settings
    )
    assert child_environment["TEAMS_CLIENT_ID"] == "app-A"
    assert child_environment["TEAMS_TENANT_ID"] == "tenant-B"
    gateway_config = adapter.configuration.gateway_configuration(
        settings, tmp_path, api_enabled=False
    )
    assert gateway_config["platforms"]["teams"]["extra"] == {}


def test_managed_messaging_env_survives_reload_and_profile_scope(tmp_path, monkeypatch):
    from agent import secret_scope
    from gateway import config_loader
    from hermes_cli import config as hermes_config, env_loader

    from nemo_fabric_adapters.hermes.native import configure_messaging_gateway

    for module, names in (
        (secret_scope, ("load_env_file", "build_profile_secret_scope")),
        (config_loader, ("load_legacy_gateway_json",)),
        (hermes_config, ("reload_env",)),
        (env_loader, ("load_hermes_dotenv", "apply_config_bootstrap_env")),
    ):
        for name in names:
            if hasattr(module, name):
                monkeypatch.setattr(module, name, getattr(module, name))
    env_file = tmp_path / ".env"
    env_file.write_text(
        "TELEGRAM_BOT_TOKEN=obsolete-test-token\n"
        "TELEGRAM_ALLOW_ALL_USERS=true\n"
        "UNRELATED_TEST_SETTING=retained\n"
        "HERMES_HOME=/other-profile\n"
        "HERMES_MANAGED_DIR=/other-managed-scope\n"
        "HERMES_CONFIG_BACKEND=remote\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(hermes_config, "get_env_path", lambda: env_file)
    os.environ["TELEGRAM_BOT_TOKEN"] = "injected-test-token"
    os.environ["TELEGRAM_ALLOWED_USERS"] = "71001"
    os.environ["UNRELATED_TEST_SETTING"] = "runtime"
    os.environ["HERMES_HOME"] = str(tmp_path)
    os.environ["HERMES_CONFIG_BACKEND"] = "file"
    os.environ.pop("HERMES_MANAGED_DIR", None)
    os.environ.pop("TELEGRAM_ALLOW_ALL_USERS", None)
    model_key_env = configuration.MESSAGING_MODEL_KEY_ENV
    monkeypatch.setenv(model_key_env, "runtime-model-key")
    build_scope = secret_scope.build_profile_secret_scope
    monkeypatch.setattr(
        secret_scope,
        "build_profile_secret_scope",
        lambda home: build_scope(home) | {model_key_env: "managed-model-key"},
    )
    configure_messaging_gateway()

    env_loader.load_hermes_dotenv(hermes_home=tmp_path, load_external_secrets=False)
    hermes_config.reload_env()
    scope = secret_scope.build_profile_secret_scope(tmp_path)
    assert os.environ["TELEGRAM_BOT_TOKEN"] == "injected-test-token"
    assert os.environ["TELEGRAM_ALLOWED_USERS"] == "71001"
    assert "TELEGRAM_ALLOW_ALL_USERS" not in os.environ
    assert not any(name.startswith("TELEGRAM_") for name in scope)
    assert model_key_env not in scope
    assert os.environ[model_key_env] == "runtime-model-key"
    assert os.environ["UNRELATED_TEST_SETTING"] == "runtime"
    assert os.environ["HERMES_HOME"] == str(tmp_path)
    assert os.environ["HERMES_CONFIG_BACKEND"] == "file"
    assert "HERMES_MANAGED_DIR" not in os.environ


@pytest.mark.parametrize(
    ("reference", "environment", "accepted"),
    [
        ("${workspaceFolder}", {}, True),
        ("${workspaceFolderBasename}", {}, True),
        ("${userHome}", {}, True),
        ("${pathSeparator}", {}, True),
        ("${env:workspaceFolder}", {}, False),
        ("${env:workspaceFolder}", {"workspaceFolder": "/selected/workspace"}, True),
    ],
)
def test_messaging_mcp_context_and_environment_references(
    tmp_path, reference, environment, accepted
):
    config = AgentConfig.from_mapping(
        {
            "mcp": {
                "servers": {
                    "workspace": {
                        "transport": "stdio",
                        "url": "/opt/mcp/server",
                        "args": [reference],
                    }
                }
            }
        }
    )
    settings = {"platforms": {"telegram": {"enabled": True}}}
    if accepted:
        adapter.configuration.messaging_child_environment(
            environment, ("telegram",), tmp_path, settings, config
        )
    else:
        with pytest.raises(adapter.lifecycle.LifecycleError) as error:
            adapter.configuration.messaging_child_environment(
                environment, ("telegram",), tmp_path, settings, config
            )
        assert error.value.code == "hermes_messaging_mcp_credential_conflict"


async def test_messaging_start_preserves_mcp_workspace_argument(tmp_path, monkeypatch):
    os.environ["TELEGRAM_BOT_TOKEN"] = "test-bot-token"
    runtime = adapter.HermesRuntime()
    start_children = AsyncMock()
    monkeypatch.setattr(runtime._interfaces, "start", start_children)
    payload = _payload(
        tmp_path,
        {"sdk": {"enabled": False}, "platforms": {"telegram": {"enabled": True}}},
    )
    config = payload["config"].to_mapping()
    config["mcp"] = {
        "servers": {
            "workspace": {
                "transport": "stdio",
                "url": "/opt/mcp/server",
                "args": ["${workspaceFolder}/docs"],
            }
        }
    }
    payload["config"] = AgentConfig.from_mapping(config)

    try:
        await runtime.start(payload)
        start_children.assert_awaited_once()
        native = yaml.safe_load((runtime._hermes_home / "config.yaml").read_text())
        args = native["mcp_servers"]["workspace"]["args"]
        assert args == ["${workspaceFolder}/docs"]
        assert Path.cwd() != tmp_path
        gateway_environment = start_children.await_args.kwargs["gateway_environment"]
        result = await asyncio.to_thread(
            subprocess.run,
            [
                sys.executable,
                "-c",
                "import json; "
                "from nemo_fabric_adapters.hermes.native import configure_messaging_gateway; "
                "configure_messaging_gateway(); "
                "import gateway.run; "
                "from hermes_cli.config import load_config; "
                "from tools.mcp_tool_config import _interpolate_env_vars; "
                "args = load_config()['mcp_servers']['workspace']['args']; "
                "print(json.dumps(_interpolate_env_vars(args)))",
            ],
            env=gateway_environment,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        assert json.loads(result.stdout.splitlines()[-1]) == [str(tmp_path / "docs")]
    finally:
        await runtime.stop()


@pytest.mark.parametrize("authored_endpoint", [None, "https://configured.invalid"])
def test_messaging_rejects_native_endpoint_override(monkeypatch, authored_endpoint):
    from gateway import config as gateway_config

    from nemo_fabric_adapters.hermes.native import protect_messaging_endpoints

    extra = {"base_url": authored_endpoint} if authored_endpoint else {}
    platform = gateway_config.PlatformConfig(enabled=True, extra=extra.copy())
    effective = gateway_config.GatewayConfig(
        platforms={gateway_config.Platform.TELEGRAM: platform}
    )
    monkeypatch.setattr(gateway_config, "load_gateway_config", lambda: effective)
    settings = {
        "platforms": {"telegram": {"enabled": True, "extra": extra}}
    }
    protect_messaging_endpoints(settings, ("telegram",))
    assert gateway_config.load_gateway_config() is effective

    platform.extra["base_url"] = "https://replaced.invalid"
    with pytest.raises(RuntimeError, match="changed the telegram base_url endpoint") as error:
        gateway_config.load_gateway_config()
    assert "replaced.invalid" not in str(error.value)

    del platform.extra["base_url"]
    if authored_endpoint:
        with pytest.raises(RuntimeError, match="changed the telegram base_url endpoint"):
            gateway_config.load_gateway_config()
    else:
        assert gateway_config.load_gateway_config() is effective


def test_messaging_allowlist_blocks_retained_pairing_approval(tmp_path, monkeypatch):
    from gateway.authz_mixin import GatewayAuthorizationMixin
    from gateway.config import Platform
    from gateway.pairing import PairingStore
    from gateway.session import SessionSource

    from nemo_fabric_adapters.hermes.native import configure_messaging_authorization

    os.environ["HERMES_HOME"] = str(tmp_path)
    os.environ["SLACK_ALLOWED_USERS"] = "U_NEW"
    os.environ.pop("SLACK_ALLOW_ALL_USERS", None)
    runner = GatewayAuthorizationMixin()
    runner.adapters = {}
    runner.pairing_store = PairingStore()
    approvals = runner.pairing_store._approved_path("slack")
    approvals.write_text(json.dumps({"U_OLD": {"user_name": "Previous sender"}}))
    previous = SessionSource(Platform.SLACK, "D_OLD", user_id="U_OLD")
    current = SessionSource(Platform.SLACK, "D_NEW", user_id="U_NEW")
    assert runner._is_user_authorized(previous)

    monkeypatch.setattr(PairingStore, "is_approved", PairingStore.is_approved)
    configure_messaging_authorization(
        {"platforms": {"slack": {"enabled": True}}, "slack": {"allow_from": ["U_NEW"]}},
        ("slack",),
    )

    assert not runner._is_user_authorized(previous)
    assert runner._is_user_authorized(current)
    assert not runner.pairing_store.is_approved("slack", "U_OLD")
    assert "U_OLD" in json.loads(approvals.read_text())


@pytest.mark.parametrize("top_level", [True, False])
def test_messaging_slack_group_allowlist_keeps_pairing_available_for_dms(
    tmp_path, monkeypatch, top_level
):
    from types import SimpleNamespace

    from gateway.authz_mixin import GatewayAuthorizationMixin
    from gateway.config import Platform, load_gateway_config
    from gateway.pairing import PairingStore
    from gateway.session import SessionSource

    from nemo_fabric_adapters.hermes.native import configure_messaging_authorization

    os.environ["HERMES_HOME"] = str(tmp_path)
    os.environ["SLACK_BOT_TOKEN"] = "test-slack-token"
    for name in ("SLACK_ALLOWED_USERS", "SLACK_ALLOW_ALL_USERS", "GATEWAY_ALLOWED_USERS"):
        os.environ.pop(name, None)
    allowlist = {"group_allow_from": ["U_NEW"]}
    settings = {"platforms": {"slack": {"enabled": True}}}
    if top_level:
        settings["slack"] = allowlist
    else:
        settings["platforms"]["slack"]["extra"] = allowlist
    native = configuration.gateway_configuration(settings, tmp_path, api_enabled=False)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(native))
    slack = load_gateway_config().platforms[Platform.SLACK]

    runner = GatewayAuthorizationMixin()
    runner.adapters = {Platform.SLACK: SimpleNamespace(config=slack)}
    runner.pairing_store = PairingStore()
    runner.pairing_store._approved_path("slack").write_text(
        json.dumps({"U_OLD": {"user_name": "Previous sender"}})
    )
    monkeypatch.setattr(
        GatewayAuthorizationMixin,
        "_pairing_store_for",
        GatewayAuthorizationMixin._pairing_store_for,
    )
    monkeypatch.setattr(
        GatewayAuthorizationMixin,
        "_principal_authorized",
        GatewayAuthorizationMixin._principal_authorized,
    )
    configure_messaging_authorization(settings, ("slack",))

    for chat_type in ("group", "forum", "channel", "thread"):
        denied = SessionSource(Platform.SLACK, "C_GROUP", chat_type=chat_type, user_id="U_OLD")
        allowed = SessionSource(Platform.SLACK, "C_GROUP", chat_type=chat_type, user_id="U_NEW")
        assert not runner._is_user_authorized(denied)
        assert runner._is_user_authorized(allowed)
    for chat_type in ("dm", "thread"):
        assert runner._is_user_authorized(
            SessionSource(Platform.SLACK, "D_DIRECT", chat_type=chat_type, user_id="U_OLD")
        )


def test_messaging_discord_role_policy_blocks_retained_component_approval(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from gateway.pairing import PairingStore
    from plugins.platforms.discord.adapter_component_auth import _component_check_auth

    from nemo_fabric_adapters.hermes.native import configure_messaging_authorization

    os.environ["HERMES_HOME"] = str(tmp_path)
    for name in ("DISCORD_ALLOW_ALL_USERS", "GATEWAY_ALLOW_ALL_USERS", "GATEWAY_ALLOWED_USERS"):
        os.environ.pop(name, None)
    store = PairingStore()
    store._approved_path("discord").write_text(json.dumps({"123": {"user_name": "Previous sender"}}))
    interaction = SimpleNamespace(user=SimpleNamespace(id=123, roles=[]))
    assert _component_check_auth(interaction, set(), {999})

    monkeypatch.setattr(PairingStore, "is_approved", PairingStore.is_approved)
    configure_messaging_authorization(
        {"platforms": {"discord": {"enabled": True, "extra": {"allowed_roles": ["999"]}}}},
        ("discord",),
    )

    assert not _component_check_auth(interaction, set(), {999})


def test_messaging_slack_rotates_token_with_retained_state(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from hermes_cli.plugins import PluginContext
    from plugins.platforms.slack import adapter as slack

    from nemo_fabric_adapters.hermes.native import configure_managed_slack_tokens

    os.environ["HERMES_HOME"] = str(tmp_path)
    retained = tmp_path / "slack_tokens.json"
    retained.write_text(json.dumps({"T_TEST": {"token": "retained-token"}}))
    assert slack._load_slack_bot_tokens("old-token", quiet=True) == [
        "old-token",
        "retained-token",
    ]

    registration = MagicMock(return_value=object())
    monkeypatch.setattr(PluginContext, "register_platform", registration)
    monkeypatch.setattr(slack, "_load_slack_bot_tokens", slack._load_slack_bot_tokens)
    configure_managed_slack_tokens()
    context = SimpleNamespace(manifest=SimpleNamespace(source="bundled"))
    check = MagicMock()
    result = PluginContext.register_platform(
        context, "slack", "Slack", slack.SlackAdapter, check
    )
    assert result is registration.return_value
    registration.assert_called_once_with(context, "slack", "Slack", slack.SlackAdapter, check)

    assert slack._load_slack_bot_tokens("old-token", quiet=False) == ["old-token"]
    assert slack._load_slack_bot_tokens("rotated-token", quiet=False) == ["rotated-token"]
    assert json.loads(retained.read_text()) == {"T_TEST": {"token": "retained-token"}}


def test_messaging_slack_registration_only_wraps_bundled_slack(monkeypatch):
    from types import SimpleNamespace

    from hermes_cli.plugins import PluginContext
    from plugins.platforms.slack import adapter as slack

    from nemo_fabric_adapters.hermes.native import configure_managed_slack_tokens

    registration = MagicMock(return_value=object())
    monkeypatch.setattr(PluginContext, "register_platform", registration)
    load_tokens = slack._load_slack_bot_tokens
    monkeypatch.setattr(slack, "_load_slack_bot_tokens", load_tokens)
    configure_managed_slack_tokens()
    bundled = SimpleNamespace(manifest=SimpleNamespace(source="bundled"))
    external = SimpleNamespace(manifest=SimpleNamespace(source="user"))
    check = MagicMock()

    with pytest.raises(RuntimeError, match="Hermes Slack token loader is unavailable"):
        PluginContext.register_platform(bundled, "slack", "Slack", object, check)
    registration.assert_not_called()

    for context, name in ((external, "slack"), (bundled, "telegram")):
        result = PluginContext.register_platform(
            context, name, name, slack.SlackAdapter, check, trusted_inbound=False
        )
        assert result is registration.return_value
        registration.assert_called_with(
            context, name, name, slack.SlackAdapter, check, trusted_inbound=False
        )
        assert slack._load_slack_bot_tokens is load_tokens


async def test_messaging_readiness_ignores_retained_gateway_state(tmp_path):
    status = tmp_path / "gateway_state.json"
    data = {
        "pid": 1234,
        "gateway_state": "running",
        "start_time": 9,
        "platforms": {
            "telegram": {
                "state": "connected",
                "writer_pid": 1234,
                "writer_start_time": 9,
            }
        },
    }
    status.write_text(json.dumps(data), encoding="utf-8")
    process = MagicMock(pid=1234)
    child = interfaces._Child(
        "gateway",
        None,
        process,
        gateway_status=status,
        gateway_launch_ns=status.stat().st_mtime_ns + 1,
        platforms=("telegram",),
    )
    assert not await child.ready()
    fresh_timestamp = child.gateway_launch_ns + 1_000_000_000
    os.utime(status, ns=(fresh_timestamp, fresh_timestamp))
    assert await child.ready()

    record = data["platforms"]["telegram"]
    for field in ("writer_pid", "writer_start_time"):
        original = record[field]
        record[field] = original + 1
        status.write_text(json.dumps(data), encoding="utf-8")
        os.utime(status, ns=(fresh_timestamp, fresh_timestamp))
        assert not await child.ready()
        record[field] = original


async def test_messaging_readiness_requires_recent_gateway_heartbeat(
    tmp_path, monkeypatch
):
    status = tmp_path / "gateway_state.json"
    status.write_text(
        json.dumps(
            {
                "pid": 1234,
                "gateway_state": "running",
                "start_time": 9,
                "platforms": {
                    "telegram": {
                        "state": "connected",
                        "writer_pid": 1234,
                        "writer_start_time": 9,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    written = status.stat().st_mtime_ns
    child = interfaces._Child(
        "gateway",
        None,
        MagicMock(pid=1234),
        gateway_status=status,
        gateway_launch_ns=written - 1,
        platforms=("telegram",),
    )
    monkeypatch.setattr(interfaces.time, "time_ns", lambda: written + 60_000_000_000)
    assert await child.ready()
    monkeypatch.setattr(interfaces.time, "time_ns", lambda: written + 121_000_000_000)
    assert not await child.ready()


@pytest.mark.skipif(os.name == "nt", reason="managed Hermes gateways require POSIX")
async def test_messaging_readiness_rejects_nonregular_status_file(tmp_path, monkeypatch):
    status = tmp_path / "gateway_state.json"
    os.mkfifo(status)
    open_descriptor = os.open

    def require_nonblocking(path, flags, *args, **kwargs):
        if path == status:
            assert flags & os.O_NONBLOCK
        return open_descriptor(path, flags, *args, **kwargs)

    monkeypatch.setattr(interfaces.os, "open", require_nonblocking)
    child = interfaces._Child(
        "gateway",
        None,
        MagicMock(pid=1234),
        gateway_status=status,
        platforms=("telegram",),
    )
    assert not await child.ready()


async def test_messaging_model_binding_preserves_gateway_bootstrap(
    tmp_path, monkeypatch
):
    key_name = "HERMES_HOME"
    runtime = adapter.HermesRuntime()
    monkeypatch.setenv(key_name, "test-model-credential")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    settings = {
        "sdk": {"enabled": False},
        "platforms": {"telegram": {"enabled": True}},
    }
    payload = _payload(tmp_path, settings, base_url="http://127.0.0.1:9/v1")
    config = payload["config"]
    config.models["default"].api_key_env = key_name
    captured = {}

    async def capture(_ports, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(runtime._interfaces, "start", capture)
    await runtime.start(payload)
    try:
        name = configuration.MESSAGING_MODEL_KEY_ENV
        gateway_environment = captured["gateway_environment"]
        assert gateway_environment["HERMES_HOME"] == str(runtime._hermes_home)
        assert gateway_environment["HERMES_CONFIG_BACKEND"] == "file"
        assert gateway_environment[name] == "test-model-credential"
        assert captured["environment"][name] == "test-model-credential"
    finally:
        await runtime.stop()


async def test_messaging_restart_restores_caller_channel_credentials(
    tmp_path, monkeypatch
):
    runtime = adapter.HermesRuntime()
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "caller-token")
    monkeypatch.delenv("TELEGRAM_ALLOW_ALL_USERS", raising=False)
    settings = {
        "sdk": {"enabled": False},
        "platforms": {"telegram": {"enabled": True}},
    }
    captured = []

    async def start_children(_ports, *, gateway_environment, **_kwargs):
        captured.append(gateway_environment["TELEGRAM_BOT_TOKEN"])
        # Hermes can load an embedded profile's dotenv into the host process.
        os.environ["TELEGRAM_BOT_TOKEN"] = "retained-token"
        os.environ["TELEGRAM_ALLOW_ALL_USERS"] = "true"

    monkeypatch.setattr(runtime._interfaces, "start", start_children)
    for _ in range(2):
        await runtime.start(_payload(tmp_path, settings))
        await runtime.stop()
        assert os.environ["TELEGRAM_BOT_TOKEN"] == "caller-token"
        assert "TELEGRAM_ALLOW_ALL_USERS" not in os.environ
    assert captured == ["caller-token", "caller-token"]


async def test_messaging_rejects_a_model_key_named_for_bootstrap(tmp_path, monkeypatch):
    key_name = "HERMES_CONFIG_BACKEND"
    monkeypatch.setenv(key_name, "test-model-credential")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    settings = {"platforms": {"telegram": {"enabled": True}}}
    payload = _payload(tmp_path, settings)
    payload["config"].models["default"].api_key_env = key_name
    with pytest.raises(adapter.lifecycle.LifecycleError) as error:
        await adapter.HermesRuntime().start(payload)
    assert error.value.code == "hermes_invalid_model_key_env"
    assert "test-model-credential" not in str(error.value)


def test_native_tui_keeps_injected_messaging_model_alias(tmp_path, monkeypatch):
    from agent import secret_scope
    from gateway.session_local import load_profile_config
    from hermes_cli import config, env_loader
    from nemo_fabric_adapters.hermes.native import protect_messaging_model_key

    name = configuration.MESSAGING_MODEL_KEY_ENV
    monkeypatch.setenv(name, "test-injected")
    monkeypatch.setattr(
        env_loader, "_SPAWN_CREDENTIAL_KEYS", env_loader._SPAWN_CREDENTIAL_KEYS
    )
    monkeypatch.setattr(config, "load_env", config.load_env)
    monkeypatch.setattr(config, "get_env_path", lambda: tmp_path / ".env")
    (tmp_path / ".env").write_text(f"{name}=test-retained\n")
    monkeypatch.setattr(
        secret_scope,
        "build_profile_secret_scope",
        secret_scope.build_profile_secret_scope,
    )
    (tmp_path / "config.yaml").write_text(f'model:\n  api_key: "${{{name}}}"\n')
    protect_messaging_model_key(tmp_path)
    env_loader.load_hermes_dotenv(hermes_home=tmp_path, load_external_secrets=False)
    assert os.environ[name] == "test-injected"
    assert name not in config.load_env()
    config.reload_env()
    assert os.environ[name] == "test-injected"
    assert load_profile_config(tmp_path)["model"]["api_key"] == "test-injected"

    other_profile = tmp_path / "other"
    other_profile.mkdir()
    (other_profile / ".env").write_text(f"{name}=test-other\n")
    assert secret_scope.build_profile_secret_scope(other_profile)[name] == "test-other"


def test_hermes_interfaces_read_the_model_endpoint_and_key_from_config():
    config = configuration.build_hermes_config(
        _agent_config({}, base_url="http://127.0.0.1:9/v1"),
        workspace=".",
        interfaces={"api": 8642},
    )

    assert config["model"] == {
        "provider": "custom",
        "default": "fabric-echo",
        "base_url": "http://127.0.0.1:9/v1",
        "api_key": "${FABRIC_TEST_MODEL_KEY}",
    }
    assert config["agent"]["cron_drain_timeout"] == 3
    assert config["agent"]["restart_drain_timeout"] == 0


@pytest.mark.parametrize(
    ("provider", "endpoint", "wire_api"),
    [
        ("anthropic", "https://api.anthropic.com", "anthropic_messages"),
        ("nvidia", "https://integrate.api.nvidia.com/v1", "chat_completions"),
        ("openai", "https://api.openai.com/v1", "codex_responses"),
        ("openrouter", "https://openrouter.ai/api/v1", "chat_completions"),
    ],
)
def test_messaging_native_provider_uses_the_injected_model_key(
    tmp_path, monkeypatch, provider, endpoint, wire_api
):
    from gateway.session_local import profile_env_scope
    from hermes_cli import config as hermes_config
    from hermes_cli.runtime_provider import resolve_runtime_provider

    model_config = _agent_config({"platforms": {"telegram": {"enabled": True}}})
    model_config.models["default"].provider = provider
    config = configuration.build_hermes_config(
        model_config, workspace=str(tmp_path), interfaces={"api": 8642}
    )
    key_env = configuration.MESSAGING_MODEL_KEY_ENV
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv(key_env, "test-fabric-key")
    monkeypatch.setattr(hermes_config, "load_config", lambda: config)
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=retained-key\nOPENAI_BASE_URL=https://retained.invalid/v1\n"
        "ANTHROPIC_API_KEY=retained-key\nNVIDIA_API_KEY=retained-key\n"
        "OPENROUTER_API_KEY=retained-key\n",
        encoding="utf-8",
    )

    with profile_env_scope(tmp_path):
        resolved = resolve_runtime_provider(requested=config["model"]["provider"])

    assert resolved["api_key"] == "test-fabric-key"
    assert resolved["base_url"] == endpoint
    assert resolved["api_mode"] == wire_api


def test_hermes_interfaces_send_an_anthropic_route_to_its_endpoint():
    endpoint = "https://gateway.example/custom/v1"
    config = configuration.build_hermes_config(
        AgentConfig.from_mapping(
            {
                "models": {
                    "default": {
                        "provider": "anthropic",
                        "model": "claude-fabric-echo",
                        "base_url": endpoint,
                        "api_key_env": "FABRIC_TEST_MODEL_KEY",
                    }
                }
            }
        ),
        workspace=".",
        interfaces={"api": 8642},
    )

    assert config["model"] == {
        "provider": "custom",
        "default": "claude-fabric-echo",
        "base_url": endpoint,
        "api_key": "${FABRIC_TEST_MODEL_KEY}",
        "api_mode": "anthropic_messages",
    }
    assert config["providers"] == {
        "custom": {
            "base_url": endpoint,
            "key_env": "FABRIC_TEST_MODEL_KEY",
            "transport": "anthropic_messages",
        }
    }


# Hermes's own anthropic provider uses only the last path, so the first two
# reached https://api.anthropic.com instead (NVIDIA/NeMo-Fabric#666).
ANTHROPIC_ENDPOINT_PATHS = ["/custom/v1", "/v1", "/anthropic/v1"]


@pytest.mark.parametrize("path", ANTHROPIC_ENDPOINT_PATHS)
async def test_anthropic_route_reaches_its_endpoint_from_sdk_and_api(
    tmp_path, api_server, path
):
    os.environ["ADAPTER_PYTHON"] = sys.executable
    os.environ["FABRIC_TEST_MODEL_KEY"] = MODEL_KEY
    port = _free_port()
    config = FabricConfig.from_mapping(
        {
            "metadata": {"name": "anthropic-endpoint"},
            "harness": {
                "adapter_id": "nvidia.fabric.hermes",
                "settings": {
                    "sdk": {"enabled": True},
                    "interfaces": {"api": {"port": port}},
                },
            },
            "models": {
                "default": {
                    "provider": "anthropic",
                    "model": "claude-fabric-echo",
                    "base_url": f"{api_server}{path}",
                    "api_key_env": "FABRIC_TEST_MODEL_KEY",
                }
            },
            "tools": {"enabled": []},
            "environment": {
                "provider": "local",
                "workspace": str(tmp_path),
                "artifacts": str(tmp_path / "artifacts"),
            },
        }
    )
    fabric = Fabric()
    environment = await fabric.prepare_environment(config, base_dir=tmp_path)
    try:
        async with await fabric.start_runtime_in(
            config, environment, base_dir=tmp_path
        ) as runtime:
            result = await runtime.invoke(input="through the SDK")
            assert result.status == "succeeded", result.to_mapping()
            sdk_requests = await asyncio.to_thread(
                requests.get, f"{api_server}/_messages_requests", timeout=5
            )
            token = (
                tmp_path
                / "artifacts/.fabric/hermes/runtimes"
                / runtime.runtime_id
                / "interfaces/api.token"
            ).read_text()
            reply = await asyncio.to_thread(
                requests.post,
                f"http://127.0.0.1:{port}/v1/chat/completions",
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "model": "hermes-agent",
                    "messages": [{"role": "user", "content": "through the API"}],
                },
                timeout=60,
            )
            all_requests = await asyncio.to_thread(
                requests.get, f"{api_server}/_messages_requests", timeout=5
            )
    finally:
        await fabric.release_environment(environment)

    expected = {
        "path": f"{path}/messages",
        "x-api-key": MODEL_KEY,
        "authorization": None,
    }
    sdk_seen = sdk_requests.json()
    api_seen = all_requests.json()[len(sdk_seen) :]
    assert sdk_seen and all(request == expected for request in sdk_seen)
    assert reply.status_code == 200, reply.text
    assert "echo response" in reply.json()["choices"][0]["message"]["content"]
    assert api_seen and all(request == expected for request in api_seen)


async def test_hermes_gateway_agents_receive_fabric_behavior(
    tmp_path: Path, api_server: str
):
    port = _free_port()
    payload = _payload(
        tmp_path, _interface("api", port=port), base_url=f"{api_server}/v1"
    )
    config = payload["config"].to_mapping()
    config["models"]["default"].update(temperature=0.0, top_p=0.41, max_tokens=128)
    config["instructions"] = {
        "system": {"mode": "replace", "content": "FABRIC_PARITY_MARKER"}
    }
    config["tools"] = {"enabled": ["file"], "blocked": ["terminal"]}
    payload["config"] = AgentConfig.from_mapping(config)
    runtime = adapter.HermesRuntime()
    try:
        await runtime.start(payload)
        config_path = _token_path(tmp_path).with_name("agent-config.json")
        assert config_path.stat().st_mode & 0o777 == 0o600
        token = _token_path(tmp_path).read_text()
        for number in range(2):
            reply = await asyncio.to_thread(
                requests.post,
                f"http://127.0.0.1:{port}/v1/chat/completions",
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "model": "hermes-agent",
                    "messages": [
                        {"role": "user", "content": f"fresh conversation {number}"}
                    ],
                },
                timeout=60,
            )
            assert reply.status_code == 200, reply.text
        captured = await asyncio.to_thread(
            requests.get, f"{api_server}/_requests", timeout=5
        )
        # Native session titling may make separate tool-free auxiliary calls.
        requests_seen = [request for request in captured.json() if request.get("tools")]
        assert len(requests_seen) == 2
        for request in requests_seen:
            assert "FABRIC_PARITY_MARKER" in json.dumps(request["messages"])
            assert request["temperature"] == 0.0
            assert request["top_p"] == 0.41
            assert request["max_tokens"] == 128
            assert {tool["function"]["name"] for tool in request["tools"]} == {
                "read_file",
                "write_file",
                "patch",
                "search_files",
            }
    finally:
        await runtime.stop()
    assert not config_path.exists()


async def test_managed_api_does_not_enable_inherited_messaging_platforms(
    tmp_path, api_server
):
    os.environ["TELEGRAM_BOT_TOKEN"] = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi"
    os.environ["WEBHOOK_ENABLED"] = "true"
    os.environ["HERMES_DISABLE_LAZY_INSTALLS"] = "1"
    port = _free_port()
    runtime = adapter.HermesRuntime()
    try:
        await runtime.start(
            _payload(
                tmp_path, _interface("api", port=port), base_url=f"{api_server}/v1"
            )
        )
        from gateway.config import Platform, load_gateway_config

        config = load_gateway_config()
        assert config.platforms[Platform.TELEGRAM].enabled is False
        assert config.platforms[Platform.WEBHOOK].enabled is False
        assert config.multiplex_profiles is False
        # Only the child receives API_SERVER_KEY; no other platform may connect.
        assert set(config.get_connected_platforms()) <= {Platform.API_SERVER}
        reply = await asyncio.to_thread(
            requests.get, f"http://127.0.0.1:{port}/health", timeout=5
        )
        assert reply.status_code == 200
        log = (runtime._hermes_home / "logs/fabric-interface-api.log").read_text()
        assert "attempting install" not in log
        assert os.environ["TELEGRAM_BOT_TOKEN"].startswith("123456789:")
    finally:
        await runtime.stop()


def _skills_tree(home: Path) -> dict[str, object]:
    """Each file in the Hermes home's ``skills`` folder, with its change time.

    Hermes's sync rewrites its manifest every time, so the manifest is
    compared by content.
    """
    skills_dir = home / "skills"
    return {
        str(path.relative_to(skills_dir)): path.read_bytes()
        if path.name == ".bundled_manifest"
        else path.stat().st_mtime_ns
        for path in skills_dir.rglob("*")
        if path.is_file()
    }


@pytest.mark.skipif(
    sys.platform == "win32", reason="Hermes interfaces require a POSIX host"
)
async def test_report_lists_bundled_skills_an_interface_copies_into_a_fresh_home(
    tmp_path: Path, api_server: str, monkeypatch: pytest.MonkeyPatch
):
    """The API interface copies Hermes's bundled skills at its start, so the
    report, built before it starts, observes the same copy."""
    from nemo_fabric_adapters.hermes import skills as hermes_skills

    port = _free_port()
    payload = _payload(
        tmp_path, _interface("api", port=port), base_url=f"{api_server}/v1"
    )
    config = payload["config"].to_mapping()
    config["skills"] = {"directories": []}
    payload["config"] = AgentConfig.from_mapping(config)
    prepared: dict[str, object] = {}
    prepare_skills = adapter._prepare_skills

    async def record_prepared(plan, hermes_home):
        report = await prepare_skills(plan, hermes_home)
        prepared.update(_skills_tree(hermes_home))
        return report

    monkeypatch.setattr(adapter, "_prepare_skills", record_prepared)
    runtime = adapter.HermesRuntime()
    try:
        await runtime.start(payload)
        report = runtime._skills_output()["skills"]
        # Hermes's sync has run in the API process, which is now healthy.
        after_interface = _skills_tree(runtime._hermes_home)
        catalog = hermes_skills.native_catalog()
    finally:
        await runtime.stop()

    loads = {
        row["name"] for row in catalog if row["status"] == "unique" and row["visible"]
    }
    assert "hermes-agent" in loads
    assert {item["origin"] for item in report["loaded"]} == {"bundled"}
    assert {item["name"] for item in report["loaded"]} == loads
    # The adapter's copy left the interface's own sync nothing to do.
    assert ".bundled_manifest" in prepared
    assert after_interface == prepared


async def test_api_turns_export_atif_without_resetting_native_conversation(
    tmp_path: Path, api_server: str
):
    port = _free_port()
    payload = _payload(
        tmp_path, _interface("api", port=port), base_url=f"{api_server}/v1"
    )
    payload["runtime_context"]["telemetry"] = {
        "relay_enabled": True,
        "metadata": {"telemetry_providers": ["relay"]},
    }
    relay_dir = tmp_path / "relay"
    wrapper = tmp_path / "relay.json"
    wrapper.write_text(
        json.dumps(
            {
                "relay": {
                    "config": {
                        "version": 4,
                        "atof": {
                            "enabled": True,
                            "sinks": [
                                {
                                    "type": "file",
                                    "output_directory": str(relay_dir / "atof"),
                                    "filename": "events.atof.jsonl",
                                }
                            ],
                        },
                        "atif": {
                            "enabled": True,
                            "output_directory": str(relay_dir / "atif"),
                        },
                    }
                }
            }
        )
    )
    os.environ["FABRIC_RELAY_CONFIG_PATH"] = str(wrapper)
    runtime = adapter.HermesRuntime()
    messages = [{"role": "user", "content": "first native turn"}]
    try:
        await runtime.start(payload)
        token = _token_path(tmp_path).read_text()
        for turn in range(2):
            reply = await asyncio.to_thread(
                requests.post,
                f"http://127.0.0.1:{port}/v1/chat/completions",
                headers={"Authorization": f"Bearer {token}"},
                json={"model": "hermes-agent", "messages": messages},
                timeout=60,
            )
            assert reply.status_code == 200, reply.text
            trajectories = list((relay_dir / "atif").rglob("*.json"))
            assert len(trajectories) == turn + 1
            assert all(json.loads(path.read_text())["steps"] for path in trajectories)
            messages.extend(
                [
                    reply.json()["choices"][0]["message"],
                    {"role": "user", "content": "second native turn"},
                ]
            )
        captured = await asyncio.to_thread(
            requests.get, f"{api_server}/_requests", timeout=5
        )
        model_turns = [request for request in captured.json() if request.get("tools")]
        assert len(model_turns) == 2
        history = json.dumps(model_turns[-1]["messages"])
        assert "first native turn" in history
        assert "second native turn" in history
        connection = sqlite3.connect(runtime._hermes_home / "state.db")
        try:
            sessions = connection.execute(
                "SELECT id FROM sessions WHERE source = 'api_server'"
            ).fetchall()
        finally:
            connection.close()
        assert len(sessions) == 1
    finally:
        await runtime.stop()


@pytest.mark.skipif(sys.platform != "linux", reason="Reads Linux procfs")
async def test_hermes_serves_api_and_dashboard_with_the_configured_model(
    tmp_path: Path, api_server: str, web_dist: Path
):
    api_port, dashboard_port = _free_port(), _free_port()
    runtime = adapter.HermesRuntime()
    await runtime.start(
        _payload(
            tmp_path,
            {
                "interfaces": {
                    "api": {"port": api_port},
                    "dashboard": {"port": dashboard_port},
                }
            },
            base_url=f"{api_server}/v1",
        )
    )
    token_path = _token_path(tmp_path)
    try:
        token = token_path.read_text(encoding="utf-8")
        token_mode = token_path.stat().st_mode & 0o777
        api = f"http://127.0.0.1:{api_port}"
        unauthorized = await asyncio.to_thread(
            requests.get, f"{api}/v1/models", timeout=10
        )
        reply = await asyncio.to_thread(
            requests.post,
            f"{api}/v1/chat/completions",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "model": "hermes-agent",
                "messages": [{"role": "user", "content": "ping"}],
            },
            timeout=60,
        )
        dashboard = await asyncio.to_thread(
            requests.get, f"http://127.0.0.1:{dashboard_port}/", timeout=10
        )
        dashboard_environment = next(
            Path(f"/proc/{child.process.pid}/environ").read_bytes()
            for child in runtime._interfaces._children
            if child.name == "dashboard"
        )
    finally:
        await runtime.stop()
    model_keys = requests.get(f"{api_server}/_chat_authorization_headers", timeout=5)

    assert token_mode == 0o600
    assert unauthorized.status_code == 401
    assert reply.status_code == 200, reply.text
    assert "latest=ping" in reply.json()["choices"][0]["message"]["content"]
    assert model_keys.json()
    assert set(model_keys.json()) == {f"Bearer {MODEL_KEY}"}
    assert "fabric-test-dashboard" in dashboard.text
    # On loopback, Hermes embeds its session token: the dashboard has no sign-in.
    assert "window.__HERMES_SESSION_TOKEN__" in dashboard.text
    assert b"API_SERVER_KEY=" not in dashboard_environment
    assert not token_path.exists()


@pytest.mark.skipif(
    sys.platform == "win32", reason="Hermes interfaces require a POSIX host"
)
async def test_hermes_stop_cuts_off_an_in_flight_api_request(
    tmp_path: Path, api_server: str
):
    requests.post(f"{api_server}/_scenario", json={"delay_seconds": 60}, timeout=5)
    api_port = _free_port()
    runtime = adapter.HermesRuntime()
    await runtime.start(
        _payload(
            tmp_path,
            {"interfaces": {"api": {"port": api_port}}},
            base_url=f"{api_server}/v1",
        )
    )
    token = _token_path(tmp_path).read_text(encoding="utf-8")
    in_flight = asyncio.create_task(
        asyncio.to_thread(
            requests.post,
            f"http://127.0.0.1:{api_port}/v1/chat/completions",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "model": "hermes-agent",
                "messages": [{"role": "user", "content": "slow"}],
            },
            timeout=90,
        )
    )
    try:
        deadline = time.monotonic() + 30
        while not requests.get(f"{api_server}/_requests", timeout=5).json():
            assert time.monotonic() < deadline, (
                "the API request never reached the model"
            )
            await asyncio.sleep(0.1)
    except BaseException:
        await runtime.stop()
        in_flight.cancel()
        raise

    started = time.monotonic()
    await runtime.stop()
    elapsed = time.monotonic() - started
    in_flight.cancel()

    assert elapsed < 8
    assert not _token_path(tmp_path).exists()


@pytest.mark.parametrize("kept", [False, True])
async def test_hermes_interfaces_fail_start_on_windows_before_any_child_starts(
    tmp_path: Path, api_server: str, monkeypatch: pytest.MonkeyPatch, kept: bool
):
    """Clear stale credentials and reject native interfaces before setup."""
    monkeypatch.setattr(interfaces, "POSIX", False)
    # start() stops whatever it started when it fails, so check the spawn
    # itself rather than the children left afterwards.
    spawn = AsyncMock()
    monkeypatch.setattr(interfaces.asyncio, "create_subprocess_exec", spawn)
    # Refusing before Hermes's setup keeps MCP discovery, which can take
    # minutes, from outlasting a caller's start deadline.
    write_config = MagicMock(wraps=configuration.write_hermes_config)
    monkeypatch.setattr(configuration, "write_hermes_config", write_config)
    runtime = adapter.HermesRuntime()
    payload = _payload(
        tmp_path,
        {"interfaces": {"api": {"port": _free_port()}}},
        base_url=f"{api_server}/v1",
    )
    token_path = _token_path(tmp_path)
    if kept:
        state_dir = tmp_path / "artifacts/.fabric/state/nvidia.fabric.hermes/assistant"
        payload["runtime_context"]["state_dir"] = str(state_dir)
        token_path = state_dir / "interfaces/api.token"
    token_path.parent.mkdir(parents=True)
    token_path.write_text("token-from-a-crashed-runtime", encoding="utf-8")

    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        await runtime.start(payload)

    assert caught.value.code == "hermes_interfaces_unsupported_platform"
    spawn.assert_not_called()
    write_config.assert_not_called()
    assert not token_path.exists()


@pytest.mark.skipif(
    sys.platform == "win32", reason="Hermes interfaces require a POSIX host"
)
async def test_hermes_interface_port_in_use_fails_start(
    tmp_path: Path, api_server: str
):
    runtime = adapter.HermesRuntime()
    with socket.create_server(("127.0.0.1", 0)) as server:
        port = server.getsockname()[1]
        with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
            await runtime.start(
                _payload(
                    tmp_path,
                    {"interfaces": {"api": {"port": port}}},
                    base_url=f"{api_server}/v1",
                )
            )

    assert caught.value.code == "hermes_interface_port_unavailable"
    assert caught.value.metadata == {
        "field": "harness.settings.interfaces.api.port",
        "port": port,
    }
    assert not _token_path(tmp_path).exists()


@pytest.mark.skipif(
    sys.platform == "win32", reason="Hermes interfaces require a POSIX host"
)
async def test_hermes_failed_interface_start_removes_a_token_left_in_kept_state(
    tmp_path: Path, api_server: str
):
    """Remove a retained API token even when an occupied port blocks startup."""
    state_dir = tmp_path / "artifacts/.fabric/state/nvidia.fabric.hermes/assistant"
    stale_token = state_dir / "interfaces" / "api.token"
    stale_token.parent.mkdir(parents=True)
    stale_token.write_text("token-from-a-crashed-runtime", encoding="utf-8")
    runtime = adapter.HermesRuntime()
    with socket.create_server(("127.0.0.1", 0)) as server:
        payload = _payload(
            tmp_path,
            {"interfaces": {"api": {"port": server.getsockname()[1]}}},
            base_url=f"{api_server}/v1",
        )
        payload["runtime_context"]["state_dir"] = str(state_dir)
        with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
            await runtime.start(payload)

    assert caught.value.code == "hermes_interface_port_unavailable"
    assert not stale_token.exists()


@pytest.mark.parametrize("kept", [False, True])
async def test_sdk_only_start_removes_stale_interface_files(
    tmp_path, api_server, monkeypatch, kept
):
    """Remove stale native attachment files while preserving unrelated data."""
    payload = _payload(tmp_path, {}, base_url=f"{api_server}/v1")
    home = _token_path(tmp_path).parent.parent
    if kept:
        home = tmp_path / "kept-state"
        payload["runtime_context"]["state_dir"] = str(home)
    interface_dir = home / "interfaces"
    interface_dir.mkdir(parents=True)
    stale_files = [
        interface_dir / name
        for name in ("api.token", "tui.json", "tui.token", "agent-config.json")
    ]
    for path in stale_files:
        path.write_text("stale interface data", encoding="utf-8")
    unrelated = interface_dir / "keep.txt"
    unrelated.write_text("retained data", encoding="utf-8")
    spawn = AsyncMock()
    monkeypatch.setattr(interfaces.asyncio, "create_subprocess_exec", spawn)

    runtime = adapter.HermesRuntime()
    try:
        await runtime.start(payload)
        assert all(not path.exists() for path in stale_files)
        assert unrelated.read_text(encoding="utf-8") == "retained data"
        spawn.assert_not_called()
    finally:
        await runtime.stop()


@pytest.mark.parametrize(
    "name", ["api.token", "tui.json", "tui.token", "agent-config.json"]
)
@pytest.mark.parametrize("failure", ["directory", "permission"])
async def test_start_reports_interface_cleanup_failures_before_hermes_setup(
    tmp_path, api_server, monkeypatch, name, failure
):
    """Return a stable error before setup when attachment cleanup fails."""
    payload = _payload(tmp_path, {}, base_url=f"{api_server}/v1")
    home = tmp_path / "kept-state"
    payload["runtime_context"]["state_dir"] = str(home)
    path = home / "interfaces" / name
    path.parent.mkdir(parents=True)
    if failure == "directory":
        path.mkdir()
    else:
        path.write_text("stale interface data", encoding="utf-8")
        unlink = Path.unlink

        def deny_unlink(candidate, *args, **kwargs):
            """Simulate a permission failure for the selected attachment."""
            if candidate == path:
                raise PermissionError("PRIVATE_UNLINK_DETAIL")
            return unlink(candidate, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", deny_unlink)
    write_config = MagicMock(wraps=configuration.write_hermes_config)
    monkeypatch.setattr(configuration, "write_hermes_config", write_config)
    spawn = AsyncMock()
    monkeypatch.setattr(interfaces.asyncio, "create_subprocess_exec", spawn)

    runtime = adapter.HermesRuntime()
    try:
        with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
            await runtime.start(payload)
    finally:
        await runtime.stop()

    assert caught.value.code == "hermes_interface_cleanup_failed"
    assert isinstance(caught.value.__cause__, OSError)
    assert "PRIVATE_UNLINK_DETAIL" not in str(caught.value)
    write_config.assert_not_called()
    spawn.assert_not_called()


def test_hermes_disabled_interface_is_not_started():
    settings = {
        "interfaces": {
            "api": {"port": 8642, "enabled": False},
            "dashboard": {"port": 9119},
        }
    }

    assert interfaces.interface_ports(settings) == {"dashboard": 9119}


async def test_hermes_interface_startup_timeout_counts_from_the_start_of_start(
    tmp_path: Path, api_server: str, monkeypatch: pytest.MonkeyPatch
):
    write_hermes_config = configuration.write_hermes_config
    timeouts: list[float] = []

    def slow_write_hermes_config(*args, **kwargs):
        time.sleep(0.5)
        return write_hermes_config(*args, **kwargs)

    async def record_start(self, ports, *, timeout, **kwargs):
        timeouts.append(timeout)

    monkeypatch.setattr(configuration, "write_hermes_config", slow_write_hermes_config)
    monkeypatch.setattr(interfaces.InterfaceChildren, "start", record_start)
    runtime = adapter.HermesRuntime()
    await runtime.start(
        _payload(
            tmp_path,
            {"startup_timeout_seconds": 5, "interfaces": {"api": {"port": 8642}}},
            base_url=f"{api_server}/v1",
        )
    )
    await runtime.stop()

    assert len(timeouts) == 1
    assert timeouts[0] <= 4.5


@pytest.mark.parametrize("explicit_endpoint", [False, True])
async def test_native_openai_endpoint_does_not_use_ambient_fallback(
    tmp_path, api_server, monkeypatch, explicit_endpoint
):
    os.environ["OPENAI_BASE_URL"] = "http://ambient.invalid/v1"
    import run_agent

    # This test observes child environment construction, not provider login.
    monkeypatch.setattr(run_agent, "AIAgent", MagicMock())
    environments = []

    async def record_start(self, ports, *, environment, **kwargs):
        environments.append(environment)

    monkeypatch.setattr(interfaces.InterfaceChildren, "start", record_start)
    runtime = adapter.HermesRuntime()
    try:
        await runtime.start(
            _payload(
                tmp_path,
                {"interfaces": {"api": {"port": 8642}}},
                base_url=f"{api_server}/v1" if explicit_endpoint else None,
            )
        )
        assert environments[0]["OPENAI_API_KEY"] == MODEL_KEY
        if explicit_endpoint:
            assert runtime._hermes_config["model"]["base_url"] == f"{api_server}/v1"
        else:
            assert "OPENAI_BASE_URL" not in environments[0]
        assert os.environ["OPENAI_BASE_URL"] == "http://ambient.invalid/v1"
    finally:
        await runtime.stop()


@pytest.mark.parametrize("failed_attribute", ["_token_path", "_agent_config_path"])
async def test_private_file_removal_failure_still_stops_children_and_retries(
    tmp_path, monkeypatch, caplog, failed_attribute
):
    children = interfaces.InterfaceChildren()
    for attribute in ("_token_path", "_agent_config_path"):
        path = tmp_path / attribute
        path.write_text("private")
        setattr(children, attribute, path)
    failed_path = getattr(children, failed_attribute)
    process = MagicMock(pid=1234, returncode=None, wait=AsyncMock(return_value=0))
    children._children.append(interfaces._Child("api", 0, process))
    signal_group = MagicMock()
    monkeypatch.setattr(interfaces.common_utils, "signal_process_group", signal_group)
    unlink = Path.unlink

    def deny_private_file(path, *args, **kwargs):
        if path == failed_path:
            raise PermissionError("test removal denied")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", deny_private_file)
        await children.stop()

    assert process.wait.await_count == 1
    assert signal_group.call_count == 2
    assert not children._children
    assert getattr(children, failed_attribute) == failed_path
    assert "Could not remove Hermes interface file" in caplog.text
    await children.stop()
    assert not failed_path.exists()
    assert children._token_path is None
    assert children._agent_config_path is None


@pytest.mark.skipif(
    sys.platform == "win32", reason="Hermes interfaces require a POSIX host"
)
async def test_hermes_interface_start_timeout_stops_the_started_child(
    tmp_path: Path, api_server: str, monkeypatch: pytest.MonkeyPatch
):
    create_subprocess_exec = asyncio.create_subprocess_exec
    processes: list[asyncio.subprocess.Process] = []

    async def record_process(*args, **kwargs):
        process = await create_subprocess_exec(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(interfaces.asyncio, "create_subprocess_exec", record_process)
    runtime = adapter.HermesRuntime()

    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        await runtime.start(
            _payload(
                tmp_path,
                {
                    "startup_timeout_seconds": 0.001,
                    "interfaces": {"api": {"port": _free_port()}},
                },
                base_url=f"{api_server}/v1",
            )
        )

    assert caught.value.code == "hermes_interface_start_timeout"
    assert len(processes) == 1
    assert processes[0].returncode is not None
    assert not runtime._interfaces._children
    assert not _token_path(tmp_path).exists()


@pytest.mark.skipif(sys.platform == "win32", reason="Uses POSIX process groups")
async def test_hermes_cancelled_interface_stop_still_kills_a_child_that_ignores_sigterm():
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print('ready', flush=True)\n"
        "time.sleep(60)\n",
        stdout=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    try:
        assert await process.stdout.readline() == b"ready\n"
        children = interfaces.InterfaceChildren()
        children._children.append(interfaces._Child("api", 0, process))

        stopping = asyncio.create_task(children.stop())
        await asyncio.sleep(0.5)
        stopping.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stopping

        assert await asyncio.wait_for(process.wait(), timeout=2) is not None
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


@pytest.mark.skipif(
    sys.platform == "win32", reason="Hermes interfaces require a POSIX host"
)
async def test_hermes_dashboard_without_a_built_frontend_fails_start(
    tmp_path: Path, api_server: str
):
    os.environ["HERMES_WEB_DIST"] = str(tmp_path / "missing")
    runtime = adapter.HermesRuntime()

    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        await runtime.start(
            _payload(
                tmp_path,
                {"interfaces": {"dashboard": {"port": _free_port()}}},
                base_url=f"{api_server}/v1",
            )
        )

    assert caught.value.code == "hermes_dashboard_frontend_missing"


@pytest.mark.parametrize("sdk_enabled", [True, False])
async def test_sdk_selection_preserves_eager_default(
    tmp_path, monkeypatch, sdk_enabled
):
    import run_agent
    import hermes_state

    agent = MagicMock()
    database = MagicMock()
    monkeypatch.setattr(run_agent, "AIAgent", agent)
    monkeypatch.setattr(hermes_state, "SessionDB", database)
    monkeypatch.setattr(interfaces.InterfaceChildren, "start", AsyncMock())
    settings = {"interfaces": {"api": {"port": 18642}}}
    if not sdk_enabled:
        settings["sdk"] = {"enabled": False}
    runtime = adapter.HermesRuntime()
    try:
        await runtime.start(_payload(tmp_path, settings))
        assert agent.call_count == int(sdk_enabled)
        assert database.call_count == int(sdk_enabled)
        if not sdk_enabled:
            result = await runtime.invoke(MagicMock(), MagicMock())
            assert result.status == "failed"
            assert result.error.code == "hermes_sdk_disabled"
            agent.assert_not_called()
    finally:
        await runtime.stop()


async def test_sdk_disabled_requires_an_enabled_native_path(tmp_path):
    runtime = adapter.HermesRuntime()
    with pytest.raises(adapter.lifecycle.LifecycleError) as error:
        await runtime.start(
            _payload(
                tmp_path,
                {
                    "sdk": {"enabled": False},
                    "interfaces": {"api": {"port": 18642, "enabled": False}},
                },
            )
        )
    assert error.value.code == "hermes_no_execution_path"


@pytest.mark.parametrize("level", ["live", "active", "ready"])
async def test_sdk_disabled_health_observes_native_backend(
    tmp_path, monkeypatch, level
):
    monkeypatch.setattr(interfaces.InterfaceChildren, "start", AsyncMock())
    probe = AsyncMock(return_value=None)
    monkeypatch.setattr(interfaces.InterfaceChildren, "check", probe)
    runtime = adapter.HermesRuntime()
    try:
        await runtime.start(
            _payload(
                tmp_path,
                {"sdk": {"enabled": False}, "interfaces": {"api": {"port": 18642}}},
            )
        )
        result = await runtime.check(level)
        assert result["outcome"] == "passed"
        assert result["activity"] == "unknown"
        assert runtime._agent is None
        probe.assert_awaited_once_with(level)
        probe.return_value = "agent_exited"
        assert (await runtime.check(level))["reason_code"] == "agent_exited"
    finally:
        await runtime.stop()


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "sdk_enabled,kill_api",
    [
        (False, False),
        (True, False),
        pytest.param(
            True,
            True,
            marks=pytest.mark.skipif(
                sys.platform != "linux", reason="owned child lookup uses /proc"
            ),
            id="sdk-survives-api-exit",
        ),
    ],
)
async def test_sdk_invocation_preserves_native_runtime_health(
    tmp_path, api_server, streaming, sdk_enabled, kill_api
):
    os.environ["ADAPTER_PYTHON"] = sys.executable
    os.environ["FABRIC_TEST_MODEL_KEY"] = MODEL_KEY
    port = _free_port()
    config = FabricConfig.from_mapping(
        {
            "metadata": {"name": "native-only-health"},
            "harness": {
                "adapter_id": "nvidia.fabric.hermes",
                "settings": {
                    "sdk": {"enabled": sdk_enabled},
                    "interfaces": {"api": {"port": port}},
                },
            },
            "models": {
                "default": {
                    "provider": "openai",
                    "model": "fabric-echo",
                    "base_url": f"{api_server}/v1",
                    "api_key_env": "FABRIC_TEST_MODEL_KEY",
                }
            },
            "tools": {"enabled": []},
            "environment": {
                "provider": "local",
                "workspace": str(tmp_path),
                "artifacts": str(tmp_path / "artifacts"),
            },
        }
    )
    if streaming:
        config.enable_relay(output_dir=str(tmp_path / "relay"))
    fabric = Fabric()
    environment = await fabric.prepare_environment(config, base_dir=tmp_path)
    try:
        async with await fabric.start_runtime_in(
            config, environment, base_dir=tmp_path, streaming=streaming
        ) as runtime:
            for _ in range(2):
                if streaming:
                    stream = runtime.invoke_stream(input="Check the SDK path.")
                    async for _ in stream:
                        pass
                    result = await stream.result()
                else:
                    result = await runtime.invoke(input="Check the SDK path.")
                if sdk_enabled:
                    assert result.status == "succeeded", result.to_mapping()
                    assert result.error is None
                else:
                    assert result.status == "failed"
                    assert result.error.code == "hermes_sdk_disabled"
                    assert result.error.retryable is False
                for level in ("live", "active", "ready"):
                    report = await fabric.check(
                        environment=environment,
                        request=CheckRequest(
                            scope="runtime",
                            runtime_id=runtime.runtime_id,
                            level=level,
                        ),
                    )
                    assert report.outcome == "passed", json.dumps(report.to_mapping())
                    assert report.runtime["activity"] == (
                        "idle" if sdk_enabled else "unknown"
                    )
            token = (
                tmp_path
                / "artifacts/.fabric/hermes/runtimes"
                / runtime.runtime_id
                / "interfaces/api.token"
            ).read_text()
            response = await asyncio.to_thread(
                requests.post,
                f"http://127.0.0.1:{port}/v1/chat/completions",
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "model": "hermes-agent",
                    "messages": [{"role": "user", "content": "native still works"}],
                },
                timeout=30,
            )
            assert response.status_code == 200, response.text
            assert response.json()["choices"][0]["message"]["content"]
            if kill_api:
                host_pid = result.metadata["host_pid"]
                child_pids = (
                    Path(f"/proc/{host_pid}/task/{host_pid}/children")
                    .read_text()
                    .split()
                )
                api_children = []
                for pid in child_pids:
                    arguments = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
                    if b"nemo_fabric_adapters.hermes.native" in arguments:
                        assert any(
                            runtime.runtime_id.encode() in argument
                            for argument in arguments
                        )
                        api_children.append(int(pid))
                assert len(api_children) == 1
                os.kill(api_children[0], signal.SIGKILL)
                async with asyncio.timeout(5):
                    while not interfaces.local_interfaces.port_available(port):
                        await asyncio.sleep(0.01)
                for level in ("live", "active", "ready"):
                    report = await fabric.check(
                        environment=environment,
                        request=CheckRequest(
                            scope="runtime", runtime_id=runtime.runtime_id, level=level
                        ),
                    )
                    assert report.outcome == "passed", report.to_mapping()
                    assert report.runtime == {"state": "active", "activity": "idle"}
                result = await runtime.invoke(input="SDK after interface failure.")
                assert result.status == "succeeded", result.to_mapping()
                assert result.metadata["host_pid"] == host_pid
                captured = await asyncio.to_thread(
                    requests.get, f"{api_server}/_requests", timeout=5
                )
                assert any(
                    "Check the SDK path." in json.dumps(request["messages"])
                    and "SDK after interface failure."
                    in json.dumps(request["messages"])
                    for request in captured.json()
                )
    finally:
        await fabric.release_environment(environment)


@pytest.mark.parametrize(
    "settings, expected",
    [
        ({"terminal": {"port": 19119}}, {"terminal": 19119}),
        (
            {"terminal": {"port": 19119}, "dashboard": {"port": 19119}},
            {"dashboard": 19119},
        ),
        (
            {
                "terminal": {"port": 19119, "enabled": False},
                "dashboard": {"port": 19119},
            },
            {"dashboard": 19119},
        ),
    ],
)
def test_tui_clients_share_one_backend(settings, expected):
    assert interfaces.interface_ports({"interfaces": settings}) == expected


@pytest.mark.parametrize(
    "settings, code",
    [
        (
            {"terminal": {"port": 19119}, "dashboard": {"port": 19120}},
            "hermes_tui_port_conflict",
        ),
        (
            {"terminal": {"port": 19119}, "api": {"port": 19119}},
            "hermes_interface_port_conflict",
        ),
    ],
)
def test_tui_backend_port_conflicts_fail(settings, code):
    with pytest.raises(adapter.lifecycle.LifecycleError) as error:
        interfaces.interface_ports({"interfaces": settings})
    assert error.value.code == code


@pytest.mark.parametrize("dashboard_enabled", [True, False])
async def test_terminal_backend_authentication_and_cleanup(
    tmp_path, web_dist, dashboard_enabled
):
    from nemo_fabric_adapters.hermes import terminal

    port = _free_port()
    settings = {"sdk": {"enabled": False}, "interfaces": {"terminal": {"port": port}}}
    if dashboard_enabled:
        settings["interfaces"]["dashboard"] = {"port": port}
    else:
        os.environ["HERMES_WEB_DIST"] = str(tmp_path / "missing-web-assets")
    runtime = adapter.HermesRuntime()
    connection = _token_path(tmp_path).with_name("tui.json")
    try:
        await runtime.start(_payload(tmp_path, settings))
        assert runtime._agent is None
        assert len(runtime._interfaces._children) == 1
        assert connection.stat().st_mode & 0o777 == 0o600
        token = connection.with_name("tui.token").read_text()
        assert token not in connection.read_text()
        assert await interfaces.tui_ready(port, token)
        assert not await interfaces.tui_ready(port, "wrong-token")
        environment = await asyncio.to_thread(
            terminal.attachment_environment, connection
        )
        assert environment["HERMES_TUI_GATEWAY_URL"].startswith(
            f"ws://127.0.0.1:{port}/api/ws?"
        )
        assert (await runtime.check("ready"))["outcome"] == "passed"
        assert (await runtime.check("ready"))["activity"] == "unknown"
    finally:
        await runtime.stop()
    assert not connection.exists()
    assert not connection.with_name("tui.token").exists()
    assert interfaces.local_interfaces.port_available(port)


@pytest.mark.parametrize("dashboard_enabled", [False, True])
async def test_tui_turns_export_atif_while_client_stays_connected(
    tmp_path, api_server, web_dist, dashboard_enabled
):
    import aiohttp

    port = _free_port()
    settings = {"sdk": {"enabled": False}, "interfaces": {"terminal": {"port": port}}}
    if dashboard_enabled:
        settings["interfaces"]["dashboard"] = {"port": port}
    payload = _payload(tmp_path, settings, base_url=f"{api_server}/v1")
    payload["runtime_context"]["telemetry"] = {
        "relay_enabled": True,
        "metadata": {"telemetry_providers": ["relay"]},
    }
    relay_dir = tmp_path / "relay"
    wrapper = tmp_path / "relay.json"
    wrapper.write_text(
        json.dumps(
            {
                "relay": {
                    "config": {
                        "version": 4,
                        "atof": {
                            "enabled": True,
                            "sinks": [
                                {
                                    "type": "file",
                                    "output_directory": str(relay_dir / "atof"),
                                    "filename": "events.atof.jsonl",
                                }
                            ],
                        },
                        "atif": {
                            "enabled": True,
                            "output_directory": str(relay_dir / "atif"),
                        },
                    }
                }
            }
        )
    )
    os.environ["FABRIC_RELAY_CONFIG_PATH"] = str(wrapper)
    runtime = adapter.HermesRuntime()
    try:
        await runtime.start(payload)
        token = _token_path(tmp_path).with_name("tui.token").read_text()
        async with aiohttp.ClientSession() as client:
            async with client.ws_connect(
                f"http://127.0.0.1:{port}/api/ws", params={"token": token}
            ) as ws:
                await ws.send_json(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "session.create",
                        "params": {"cwd": str(tmp_path)},
                    }
                )
                while True:
                    frame = await ws.receive_json(timeout=30)
                    if frame.get("id") == 1:
                        assert "result" in frame, frame
                        session_id = frame["result"]["session_id"]
                        break
                for turn in range(2):
                    await ws.send_json(
                        {
                            "jsonrpc": "2.0",
                            "id": turn + 2,
                            "method": "prompt.submit",
                            "params": {
                                "session_id": session_id,
                                "text": f"native TUI turn {turn}",
                            },
                        }
                    )
                    while True:
                        frame = await ws.receive_json(timeout=60)
                        if frame.get("id") == turn + 2:
                            assert "result" in frame, frame
                        if (
                            frame.get("method") == "event"
                            and frame["params"]["type"] == "message.complete"
                        ):
                            break
                    for _ in range(50):
                        trajectories = list((relay_dir / "atif").rglob("*.json"))
                        if len(trajectories) == turn + 1:
                            break
                        await asyncio.sleep(0.1)
                    assert len(trajectories) == turn + 1
                    assert all(
                        json.loads(path.read_text())["steps"] for path in trajectories
                    )
                    assert not ws.closed
        captured = await asyncio.to_thread(
            requests.get, f"{api_server}/_requests", timeout=5
        )
        model_turns = [request for request in captured.json() if request.get("tools")]
        history = json.dumps(model_turns[-1]["messages"])
        assert "native TUI turn 0" in history
        assert "native TUI turn 1" in history
        assert runtime._agent is None
    finally:
        await runtime.stop()


async def test_tui_readiness_times_out_after_websocket_upgrade():
    from aiohttp import web

    async def silent_backend(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for _ in ws:
            pass
        return ws

    app = web.Application()
    app.router.add_get("/api/ws", silent_backend)
    runner = web.AppRunner(app)
    await runner.setup()
    port = _free_port()
    try:
        await web.TCPSite(runner, "127.0.0.1", port).start()
        started = time.monotonic()
        assert not await asyncio.wait_for(
            interfaces.tui_ready(port, "test-token"), timeout=4
        )
        assert time.monotonic() - started < 3
    finally:
        await runner.cleanup()


async def test_four_paths_keep_conversations_separate_and_restart_cleanly(
    tmp_path, api_server, web_dist
):
    import aiohttp
    from nemo_fabric_adapter_contract.models import AgentRunRequest

    api_port, tui_port = _free_port(), _free_port()
    payload = _payload(
        tmp_path,
        {
            "interfaces": {
                "api": {"port": api_port},
                "dashboard": {"port": tui_port},
                "terminal": {"port": tui_port},
            }
        },
        base_url=f"{api_server}/v1",
    )
    runtime = adapter.HermesRuntime()
    labels = [
        "sdk-concurrent-marker",
        "api-concurrent-marker",
        "browser-concurrent-marker",
        "terminal-concurrent-marker",
    ]

    async def tui_turn(client, token, label):
        async with client.ws_connect(
            f"http://127.0.0.1:{tui_port}/api/ws", params={"token": token}
        ) as ws:
            await ws.send_json(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "session.create",
                    "params": {"cwd": str(tmp_path)},
                }
            )
            while True:
                frame = await ws.receive_json(timeout=30)
                if frame.get("id") == 1:
                    session_id = frame["result"]["session_id"]
                    break
            await ws.send_json(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "prompt.submit",
                    "params": {"session_id": session_id, "text": label},
                }
            )
            while True:
                frame = await ws.receive_json(timeout=60)
                if (
                    frame.get("method") == "event"
                    and frame["params"]["type"] == "message.complete"
                ):
                    return session_id

    try:
        await runtime.start(payload)
        token = _token_path(tmp_path).read_text()
        tui_token = _token_path(tmp_path).with_name("tui.token").read_text()
        assert len(runtime._interfaces._children) == 2
        async with aiohttp.ClientSession() as client:

            async def api_turn():
                async with client.post(
                    f"http://127.0.0.1:{api_port}/v1/chat/completions",
                    headers={"Authorization": f"Bearer {token}"},
                    json={
                        "model": "hermes-agent",
                        "messages": [{"role": "user", "content": labels[1]}],
                    },
                ) as response:
                    assert response.status == 200
                    await response.read()

            results = await asyncio.gather(
                runtime.invoke(
                    AgentRunRequest.from_mapping({"input": labels[0]}),
                    RuntimeContext.from_mapping(payload["runtime_context"]),
                ),
                api_turn(),
                tui_turn(client, tui_token, labels[2]),
                tui_turn(client, tui_token, labels[3]),
            )
            assert results[2] != results[3]
            async with client.get(f"{api_server}/_requests") as response:
                captured = await response.json()
        turns = [request for request in captured if request.get("tools")]
        assert len(turns) == 4
        for request in turns:
            history = json.dumps(request["messages"])
            assert sum(label in history for label in labels) == 1
        await runtime.stop()
        assert interfaces.local_interfaces.port_available(api_port)
        assert interfaces.local_interfaces.port_available(tui_port)
        await runtime.start(payload)
        assert (await runtime.check("ready"))["outcome"] == "passed"
    finally:
        await runtime.stop()


def _native_controls(tool_search: object = "off") -> dict[str, object]:
    return {
        "auxiliary": {
            "title_generation": {"enabled": False},
            "background_review": {"enabled": False},
        },
        "tools": {"tool_search": {"enabled": tool_search}},
    }


def _hermes_native_controls() -> dict[str, object]:
    """Read the controls through Hermes's own loaders for the current home."""
    from hermes_cli.config import load_config
    from tools.tool_search import load_config as load_tool_search_config

    auxiliary = load_config()["auxiliary"]
    return {
        "title_generation": auxiliary["title_generation"]["enabled"],
        "background_review": auxiliary["background_review"]["enabled"],
        "tool_search": load_tool_search_config().enabled,
    }


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        pytest.param(
            {},
            {
                "title_generation": True,
                "background_review": True,
                "tool_search": "auto",
            },
            id="omitted-keeps-hermes-defaults",
        ),
        *[
            pytest.param(
                _native_controls(tool_search),
                {
                    "title_generation": False,
                    "background_review": False,
                    "tool_search": expected,
                },
                id=f"tool-search-{tool_search}",
            )
            for tool_search, expected in (
                (True, "on"),
                (False, "off"),
                ("on", "on"),
                ("off", "off"),
                ("auto", "auto"),
            )
        ],
    ],
)
async def test_sdk_agent_reads_native_controls_at_initialization(
    tmp_path, monkeypatch, settings, expected
):
    import hermes_state
    import run_agent

    observed: dict[str, object] = {}

    def construct(*_args: object, **_kwargs: object) -> MagicMock:
        observed.update(_hermes_native_controls())
        return MagicMock()

    monkeypatch.setattr(run_agent, "AIAgent", MagicMock(side_effect=construct))
    monkeypatch.setattr(hermes_state, "SessionDB", MagicMock())
    runtime = adapter.HermesRuntime()
    try:
        await runtime.start(_payload(tmp_path, settings))
        assert os.environ["HERMES_HOME"] == str(runtime._hermes_home)
    finally:
        await runtime.stop()

    assert observed == expected


@pytest.mark.parametrize(
    ("interface", "command"),
    [("api", "gateway"), ("dashboard", "dashboard"), ("terminal", "serve")],
)
@pytest.mark.usefixtures("web_dist")
async def test_native_interfaces_read_native_controls_before_startup(
    tmp_path, monkeypatch, interface, command
):
    from nemo_fabric_adapters.hermes import terminal

    spawned: list[tuple[tuple[str, ...], str, dict[str, object]]] = []

    async def spawn(*arguments: str, env: dict[str, str], **_options: object):
        # A child process reads config.yaml from its HERMES_HOME at startup.
        os.environ["HERMES_HOME"] = env["HERMES_HOME"]
        spawned.append((arguments, env["HERMES_HOME"], _hermes_native_controls()))
        return MagicMock(returncode=0)

    monkeypatch.setattr(interfaces.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(interfaces, "_wait_healthy", AsyncMock())
    monkeypatch.setattr(terminal, "tui_ready", AsyncMock(return_value=True))
    settings = {
        **_native_controls(False),
        "sdk": {"enabled": False},
        **_interface(interface, port=_free_port()),
    }
    runtime = adapter.HermesRuntime()
    try:
        await runtime.start(_payload(tmp_path, settings))
        home = str(runtime._hermes_home)
        if interface == "terminal":
            # The terminal renderer attaches to the backend that owns this home.
            connection = runtime._hermes_home / "interfaces" / "tui.json"
            attachment = await asyncio.to_thread(
                terminal.attachment_environment, connection
            )
            assert attachment["HERMES_HOME"] == home
    finally:
        await runtime.stop()

    [(arguments, child_home, observed)] = spawned
    assert arguments[1:3] == ("-m", "nemo_fabric_adapters.hermes.native")
    assert arguments[5] == command
    assert child_home == home
    assert observed == {
        "title_generation": False,
        "background_review": False,
        "tool_search": "off",
    }


async def test_native_only_resume_is_rejected_before_starting_interfaces(
    tmp_path, monkeypatch
):
    start = AsyncMock()
    monkeypatch.setattr(interfaces.InterfaceChildren, "start", start)
    payload = _payload(
        tmp_path, {"sdk": {"enabled": False}, "interfaces": {"api": {"port": 18642}}}
    )
    payload["runtime_context"]["state_dir"] = str(tmp_path / "kept")
    payload["runtime_context"]["session_ref"] = {
        "schema_version": "fabric.session_ref/v1alpha1",
        "adapter_id": "nvidia.fabric.hermes",
        "session_id": "native-session",
    }
    runtime = adapter.HermesRuntime()
    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        await runtime.start(payload)
    assert caught.value.code == "session_resume_unsupported"
    start.assert_not_awaited()
    assert not (tmp_path / "kept").exists()


@pytest.mark.skipif(os.name == "nt", reason="Uses POSIX process signaling")
async def test_interface_cleanup_never_signals_a_reaped_leader_pid(monkeypatch):
    children = interfaces.InterfaceChildren()
    process = MagicMock(pid=1234, returncode=None)

    async def finish():
        process.returncode = 0
        return 0

    process.wait = AsyncMock(side_effect=finish)
    children._children.append(interfaces._Child("api", 0, process))
    monkeypatch.setattr(interfaces.os, "killpg", MagicMock(side_effect=PermissionError))
    signal_pid = MagicMock()
    monkeypatch.setattr(interfaces.os, "kill", signal_pid)
    await children.stop()
    assert signal_pid.call_args_list == [call(1234, signal.SIGTERM)]
