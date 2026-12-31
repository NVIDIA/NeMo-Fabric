#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Manage or connect to an OpenClaw Gateway for NeMo Fabric runtimes."""

from __future__ import annotations

import asyncio
import copy
import ipaddress
import json
import logging
import math
import os
import re
import secrets
import shutil
import signal
import socket
import sys
import tempfile
import threading
from collections import deque
from collections.abc import Callable
from datetime import datetime
from datetime import timezone
from pathlib import Path
from types import FrameType
from typing import Any
from urllib.parse import urlsplit

import httpx
from nemo_fabric_adapter_contract import models as contract
from nemo_fabric_adapters.common import instructions as common_instructions
from nemo_fabric_adapters.common import lifecycle
from nemo_fabric_adapters.common import local_interfaces
from nemo_fabric_adapters.common import mcp_availability
from nemo_fabric_adapters.common import openai_chat
from nemo_fabric_adapters.common import plugins as common_plugins
from nemo_fabric_adapters.common import relay_artifacts
from nemo_fabric_adapters.common import utils as common_utils
from nemo_fabric_adapters.openclaw import _exec_cleanup
from nemo_fabric_adapters.openclaw import _windows_job
from nemo_fabric_adapters.openclaw import gateway
from nemo_fabric_adapters.openclaw import interfaces as native_interfaces
from nemo_fabric_adapters.openclaw import plugins as openclaw_plugins
from nemo_fabric_adapters.openclaw import relay as openclaw_relay
from nemo_fabric_adapters.openclaw import sessions
from nemo_fabric_adapters.openclaw import skills as openclaw_skills


DEFAULT_STARTUP_TIMEOUT_SECONDS = 60.0
# OpenShell can delay native broker cleanup for seven seconds before lease release.
# Leave time for adapter cleanup within NeMo Fabric's 30-second stop deadline.
DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 15.0
DEFAULT_CONNECT_TIMEOUT_SECONDS = 10.0
DEFAULT_READ_TIMEOUT_SECONDS = 600.0
HEALTH_CHECK_INTERVAL_SECONDS = 2.0
HEALTH_CHECK_TIMEOUT_SECONDS = 5.0
HEALTH_CHECK_FAILURE_THRESHOLD = 3
OPENCLAW_CHAT_MODEL = "openclaw/default"
OPENCLAW_SERVICE_TYPE = "openclaw_gateway"
OPENCLAW_ADAPTER_ID = "nvidia.fabric.openclaw"
OPENCLAW_USAGE_EVIDENCE = "nvidia.fabric.openclaw.usage_evidence.v1"
SUPPORTED_OPENCLAW_VERSIONS = frozenset({"2026.9.34", "2026.11.13", "2026.12.24"})
MAX_PORT_ATTEMPTS = 20
MAX_DERIVED_PORT_OFFSET = 110
MAX_TCP_PORT = 65_535
# Upper bound for reading OpenClaw's MCP server status after an invocation.
MCP_STATUS_TIMEOUT_SECONDS = 15.0
# Upper bound on reaping a killed status command whose pipes stay open.
COMMAND_REAP_SECONDS = 2.0
# Upper bound for OpenClaw's own skill list at start.
SKILL_STATUS_TIMEOUT_SECONDS = 30.0
# How many `openclaw skills info` commands may run at once at start.
SKILL_INFO_CONCURRENCY = 4
# OpenClaw's tools.effective notice for an MCP server whose last connection or
# tool listing failed in the session.
MCP_SERVER_DIAGNOSTIC_PREFIX = "mcp-server-diagnostic:"
# Harness settings written into the Gateway's native openclaw.json.
NATIVE_SETTING_SECTIONS = ("agents", "tools", "plugins")
# The adapter's own plugin, which shares the system instruction with native clients.
SHARED_CONFIG_PLUGIN = openclaw_plugins.SHARED_CONFIG_PLUGIN
# The packaged instruction plugin; start loads a runtime-owned copy of it.
SHARED_CONFIG_PLUGIN_SOURCE = Path(__file__).with_name("native_config").resolve()


logger = logging.getLogger(__name__)


def _validate_openclaw_version(output: str) -> str:
    match = re.search(r"(?im)^OpenClaw\s+(\d+\.\d+\.\d+)(?:\s|$)", output)
    if match is None:
        raise lifecycle.LifecycleError(
            "openclaw_version_check_failed",
            "Configured command did not report a recognizable OpenClaw version",
        )
    version = match.group(1)
    if version not in SUPPORTED_OPENCLAW_VERSIONS:
        supported = ", ".join(sorted(SUPPORTED_OPENCLAW_VERSIONS))
        raise lifecycle.LifecycleError(
            "openclaw_unsupported_version",
            f"OpenClaw {version} is not supported; install OpenClaw {supported}",
            metadata={
                "detected_version": version,
                "supported_versions": sorted(SUPPORTED_OPENCLAW_VERSIONS),
            },
        )
    return version


def _selected_model(config: contract.AgentConfig) -> contract.AgentModelConfig:
    model = config.models.get("default")
    if model is None and len(config.models) == 1:
        model = next(iter(config.models.values()))
    if model is None:
        raise lifecycle.LifecycleError(
            "openclaw_missing_model",
            "OpenClaw requires a default model or exactly one model",
        )
    return model


def _validate_attach_config(config: contract.AgentConfig) -> None:
    unsupported: list[str] = []
    model = _selected_model(config)
    if model.base_url is not None:
        unsupported.append("models.base_url")
    if "api" in model.extensions:
        unsupported.append("models.api")
    if model.api_key_env is not None:
        unsupported.append("models.api_key_env")
    if "supports_usage_in_streaming" in model.settings:
        unsupported.append("models.settings.supports_usage_in_streaming")
    if config.tools is not None:
        unsupported.append("tools")
    if config.mcp is not None and config.mcp.servers:
        unsupported.append("mcp")
    if config.skills is not None and (
        config.skills.paths
        or config.skills.directories
        or config.skills.bundled is not None
    ):
        unsupported.append("skills")
    settings = config.harness.settings if config.harness else {}
    for name in (
        "openclaw_command",
        "channel_config",
        "port_range",
        "startup_timeout_seconds",
        "shutdown_timeout_seconds",
        openclaw_relay.SETTING,
        *NATIVE_SETTING_SECTIONS,
    ):
        if name in settings:
            unsupported.append(f"harness.settings.{name}")
    if unsupported:
        raise lifecycle.LifecycleError(
            "openclaw_attach_configuration_unverifiable",
            "OpenClaw attach_service cannot verify deployment-owned configuration",
            metadata={"fields": unsupported},
        )


def _read_timeout(settings: dict[str, Any]) -> float | None:
    """Return the configured Gateway read timeout.

    Without one, Fabric's invocation deadline bounds the response.
    """

    if "read_timeout_seconds" not in settings:
        return None
    return _positive_setting(
        settings, "read_timeout_seconds", DEFAULT_READ_TIMEOUT_SECONDS
    )


def _positive_setting(settings: dict[str, Any], name: str, default: float) -> float:
    value = settings.get(name, default)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise lifecycle.LifecycleError(
            "openclaw_invalid_configuration",
            f"OpenClaw {name} must be a positive finite number",
            metadata={"field": f"harness.settings.{name}"},
        )
    return float(value)


def _native_interfaces_enabled(settings: dict[str, Any]) -> bool:
    """Return whether this runtime exposes a managed browser or terminal client."""
    return any(
        native_interfaces.enabled(settings, name) for name in ("dashboard", "terminal")
    )


def _native_chat_enabled(settings: dict[str, Any]) -> bool:
    """Return whether turns can reach the agent without a NeMo Fabric call.

    The dashboard, the terminal, and chat channels all send native turns,
    which need the shared system instruction and make activity unknown.
    """
    channel_config = settings.get("channel_config")
    return _native_interfaces_enabled(settings) or bool(
        _enabled_channels(channel_config if isinstance(channel_config, dict) else None)
    )


def _dashboard_port(settings: dict[str, Any]) -> int | None:
    """Return the Control UI's port when the settings enable it.

    The descriptor's schema has already checked the settings.
    """
    dashboard = settings.get("interfaces", {}).get("dashboard")
    if dashboard is None or not dashboard.get("enabled", True):
        return None
    return dashboard["port"]


def _dashboard_token_path(context: contract.RuntimeContext, base_dir: Path) -> Path:
    if context.state_dir:
        path = Path(context.state_dir) / "interfaces" / "dashboard.token"
        if path.parent.is_symlink():
            raise lifecycle.LifecycleError(
                "session_incompatible", "Native interface directory is invalid"
            )
        return path
    root = context.artifacts.root
    artifact_root = (base_dir / str(root)).resolve() if root else base_dir / "artifacts"
    return (
        artifact_root
        / ".fabric"
        / "openclaw"
        / "runtimes"
        / context.runtime_id
        / "interfaces"
        / "dashboard.token"
    )


def _agent_id(settings: dict[str, Any]) -> str:
    value = settings.get("agent_id", "default")
    if not isinstance(value, str) or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", value
    ):
        raise lifecycle.LifecycleError(
            "openclaw_invalid_configuration",
            "OpenClaw agent_id must contain 1–64 ASCII letters, digits, underscores, or hyphens and start with a letter or digit",
            metadata={"field": "harness.settings.agent_id"},
        )
    return value


CHANNEL_CONFIG_FIELD = "harness.settings.channel_config"
# Messaging channels NeMo Fabric configures on OpenClaw 2026.9.34, plus the
# native ``channels.defaults`` block they share. ``openclaw-weixin`` is the
# channel id of Tencent's WeChat plugin.
SUPPORTED_CHANNELS = ("telegram", "discord", "slack", "msteams", "openclaw-weixin")
CHANNEL_DEFAULTS_KEY = "defaults"
# Native channel fields that hold credentials in OpenClaw 2026.9.34, at any
# depth of a supported channel. NeMo Fabric accepts only environment references.
CHANNEL_SECRET_FIELDS = frozenset(
    {
        "apiKey",
        "appPassword",
        "appToken",
        "authToken",
        "botToken",
        "signingSecret",
        "token",
        "userToken",
        "webhookSecret",
    }
)
# Native credential fields that cannot hold an environment reference: a file
# path outside NeMo Fabric's control, or a secret OpenClaw takes only as text.
CHANNEL_SECRET_FILE_FIELDS = frozenset({"clientSecret", "tokenFile"})
# Native environment fallback, used only for a channel's default account.
CHANNEL_DEFAULT_ACCOUNT_ENV = {
    "telegram": {"botToken": "TELEGRAM_BOT_TOKEN"},
    "discord": {"token": "DISCORD_BOT_TOKEN"},
    "slack": {
        "botToken": "SLACK_BOT_TOKEN",
        "appToken": "SLACK_APP_TOKEN",
        "userToken": "SLACK_USER_TOKEN",
    },
    "msteams": {
        "appId": "MSTEAMS_APP_ID",
        "appPassword": "MSTEAMS_APP_PASSWORD",
        "tenantId": "MSTEAMS_TENANT_ID",
    },
    # WeChat accounts come from QR login state in the native state directory.
    "openclaw-weixin": {},
}
DEFAULT_CHANNEL_ACCOUNT = "default"
CHANNEL_FALLBACK_ENV_NAMES = frozenset(
    env for fields in CHANNEL_DEFAULT_ACCOUNT_ENV.values() for env in fields.values()
)
# Environment variables the adapter sets for the Gateway it starts.
ADAPTER_ENV_PREFIX = "OPENCLAW_"
ADAPTER_ENV_NAMES = frozenset({"DO_NOT_TRACK"})
LOOPBACK_HOST = "127.0.0.1"
# Teams credentials that a named account doesn't inherit from the channel
# root (OpenClaw 2026.11.13 adds Teams accounts; 2026.9.34 rejects them).
TEAMS_ACCOUNT_IDENTITY_FIELDS = frozenset({"appId", "appPassword"})
ENV_NAME_PATTERN = re.compile(r"[A-Z][A-Z0-9_]{0,127}")


def _channel_error(
    message: str, field: str, **metadata: Any
) -> lifecycle.LifecycleError:
    return lifecycle.LifecycleError(
        "openclaw_invalid_configuration",
        message,
        metadata={"field": field, **metadata},
    )


def _channel_config(
    settings: dict[str, Any], *, agent_id: str
) -> dict[str, Any] | None:
    """Validate native channels and bindings for this runtime's Gateway.

    The value keeps OpenClaw's own field names and is copied into the
    generated ``openclaw.json``; the pinned OpenClaw validates the rest of
    its shape when the Gateway starts.
    """
    value = settings.get("channel_config")
    if value is None:
        return None
    if not isinstance(value, dict):
        raise _channel_error(
            "OpenClaw channel_config must be an object", CHANNEL_CONFIG_FIELD
        )
    unsupported = sorted(set(value) - {"channels", "bindings"})
    if unsupported:
        raise _channel_error(
            "OpenClaw channel_config contains unsupported top-level fields",
            CHANNEL_CONFIG_FIELD,
            fields=unsupported,
        )
    channels = value.get("channels")
    channels_field = f"{CHANNEL_CONFIG_FIELD}.channels"
    if not isinstance(channels, dict) or not channels:
        raise _channel_error(
            "OpenClaw channel_config.channels must be a non-empty object",
            channels_field,
        )
    for name, channel in channels.items():
        field = f"{channels_field}.{name}"
        if name != CHANNEL_DEFAULTS_KEY and name not in SUPPORTED_CHANNELS:
            raise _channel_error(
                f"OpenClaw channel {name!r} is not supported; use "
                + ", ".join(SUPPORTED_CHANNELS),
                field,
                supported_channels=list(SUPPORTED_CHANNELS),
            )
        if not isinstance(channel, dict):
            raise _channel_error("OpenClaw channel settings must be an object", field)
        _validate_channel_secrets(channel, field=field)
        _validate_channel_agents(channel, field=field, agent_id=agent_id)
        if name != CHANNEL_DEFAULTS_KEY:
            _validate_channel_accounts(name, channel, field=field)
    _validate_channel_env_refs(channels, field=channels_field)
    if not set(channels) - {CHANNEL_DEFAULTS_KEY}:
        raise _channel_error(
            "OpenClaw channel_config.channels must configure at least one channel",
            channels_field,
        )
    _validate_channel_api_roots(
        channels.get("telegram"), field=f"{channels_field}.telegram"
    )
    bindings = value.get("bindings")
    if not isinstance(bindings, list) or not bindings:
        raise _channel_error(
            "OpenClaw channel_config.bindings must be a non-empty array",
            f"{CHANNEL_CONFIG_FIELD}.bindings",
        )
    for index, binding in enumerate(bindings):
        _validate_channel_binding(binding, channels, index=index, agent_id=agent_id)
    return copy.deepcopy(value)


def _validate_channel_secrets(value: Any, *, field: str) -> None:
    """Require environment references for every native credential field."""
    if isinstance(value, list):
        for index, child in enumerate(value):
            _validate_channel_secrets(child, field=f"{field}[{index}]")
        return
    if not isinstance(value, dict):
        return
    for name, child in value.items():
        child_field = f"{field}.{name}"
        if name == "accounts" and isinstance(child, dict):
            # Account ids are names, not credential fields.
            for account_id, account in child.items():
                _validate_channel_secrets(account, field=f"{child_field}.{account_id}")
            continue
        if name in CHANNEL_SECRET_FILE_FIELDS:
            raise _channel_error(
                "OpenClaw channel credential field cannot hold an environment reference",
                child_field,
            )
        if name in CHANNEL_SECRET_FIELDS:
            if not _is_env_secret_ref(child):
                raise _channel_error(
                    "OpenClaw channel credentials must be environment references "
                    '{"source": "env", "provider": "default", "id": "<NAME>"}',
                    child_field,
                )
            continue
        _validate_channel_secrets(child, field=child_field)


def _validate_channel_env_refs(channels: dict[str, Any], *, field: str) -> None:
    """Reject references that would not reach the channel unchanged.

    The adapter sets its own ``OPENCLAW_*`` variables at start, so a channel
    reference to one would receive the adapter's value. A native fallback
    variable is used only by the root or ``default`` account of its own
    channel: any other reference keeps it in the shared Gateway environment,
    where OpenClaw would also give it to that channel's default account.
    """
    for name, channel in channels.items():
        if not isinstance(channel, dict):
            continue
        own = set(CHANNEL_DEFAULT_ACCOUNT_ENV.get(name, {}).values())
        accounts = channel.get("accounts")
        accounts = accounts if isinstance(accounts, dict) else {}
        scopes = [
            (
                f"{field}.{name}",
                {key: value for key, value in channel.items() if key != "accounts"},
                own,
            )
        ]
        scopes.extend(
            (
                f"{field}.{name}.accounts.{account_id}",
                account,
                own if _account_key(account_id) == DEFAULT_CHANNEL_ACCOUNT else set(),
            )
            for account_id, account in accounts.items()
        )
        for scope_field, value, allowed in scopes:
            names = _secret_ref_env_names(value)
            reserved = sorted(
                env
                for env in names
                if env.startswith(ADAPTER_ENV_PREFIX) or env in ADAPTER_ENV_NAMES
            )
            if reserved:
                raise _channel_error(
                    "OpenClaw channel credentials cannot reference variables "
                    "that NeMo Fabric sets for the Gateway",
                    scope_field,
                    env=reserved,
                )
            reused = sorted((names & CHANNEL_FALLBACK_ENV_NAMES) - allowed)
            if reused:
                raise _channel_error(
                    "OpenClaw channel credentials can reference a native "
                    "fallback variable only from the root or default account "
                    "of its own channel; use another variable name",
                    scope_field,
                    env=reused,
                )


def _is_env_secret_ref(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"source", "provider", "id"}
        and value["source"] == "env"
        and value["provider"] == "default"
        and isinstance(value["id"], str)
        and ENV_NAME_PATTERN.fullmatch(value["id"]) is not None
    )


def _validate_channel_agents(value: Any, *, field: str, agent_id: str) -> None:
    """Reject native per-chat routes, such as topic agentId, to other agents."""
    if isinstance(value, list):
        for index, child in enumerate(value):
            _validate_channel_agents(
                child, field=f"{field}[{index}]", agent_id=agent_id
            )
        return
    if not isinstance(value, dict):
        return
    for name, child in value.items():
        child_field = f"{field}.{name}"
        if name == "agentId" and child != agent_id:
            raise _channel_error(
                "OpenClaw channel routes must target the configured agent",
                child_field,
                agent_id=agent_id,
            )
        _validate_channel_agents(child, field=child_field, agent_id=agent_id)


def _channel_enabled(value: dict[str, Any]) -> bool:
    return value.get("enabled", True) is not False


def _channel_accounts(channel: dict[str, Any], *, field: str) -> dict[str, Any]:
    accounts = channel.get("accounts", {})
    if not isinstance(accounts, dict):
        raise _channel_error(
            "OpenClaw channel accounts must be an object", f"{field}.accounts"
        )
    seen: dict[str, str] = {}
    for account_id, account in accounts.items():
        if not isinstance(account, dict):
            raise _channel_error(
                "OpenClaw channel account settings must be an object",
                f"{field}.accounts.{account_id}",
            )
        key = _account_key(account_id)
        if not key:
            raise _channel_error(
                "OpenClaw cannot use this channel account id",
                f"{field}.accounts.{account_id}",
            )
        if key in seen:
            raise _channel_error(
                f"OpenClaw channel account ids {seen[key]} and {account_id} "
                f"both normalize to {key}",
                f"{field}.accounts.{account_id}",
            )
        seen[key] = account_id
    return accounts


def _required_credentials(
    name: str, channel: dict[str, Any], account: dict[str, Any]
) -> tuple[str, ...]:
    """Return the credential fields one account needs on OpenClaw 2026.9.34."""
    if name == "telegram":
        return ("botToken",)
    if name == "discord":
        return ("token",)
    if name == "msteams":
        if account.get("authType", channel.get("authType")) == "federated":
            return ("appId", "tenantId")
        return ("appId", "appPassword", "tenantId")
    if name == "openclaw-weixin":
        return ()
    # A Slack account posts as the bot or, with postAs "user", as the user.
    identity = (
        "userToken"
        if account.get("postAs", channel.get("postAs")) == "user"
        else "botToken"
    )
    mode = account.get("mode", channel.get("mode", "socket"))
    if mode == "http":
        return (identity, "signingSecret")
    if mode == "relay":
        # OpenClaw merges relay settings from the root into each account.
        return (identity, "relay.url", "relay.authToken", "relay.gatewayId")
    return (identity, "appToken")


def _has_setting(scope: Any, path: str) -> bool:
    """Return whether a dotted setting path, such as ``relay.url``, is set."""
    for key in path.split("."):
        if not isinstance(scope, dict) or key not in scope:
            return False
        scope = scope[key]
    return True


# OpenClaw's account id rules, the same on 2026.9.34 and 2026.11.13.
ACCOUNT_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}", re.IGNORECASE)
ACCOUNT_ID_INVALID_CHARACTERS = re.compile(r"[^a-z0-9_-]+")
BLOCKED_ACCOUNT_IDS = frozenset({"__proto__", "prototype", "constructor"})


def _account_key(account_id: Any) -> str:
    """Normalize an account id as OpenClaw does, such as ``alerts.east`` to
    ``alerts-east``; return an empty string for an id OpenClaw cannot use."""
    if not isinstance(account_id, str) or not account_id.strip():
        return ""
    trimmed = account_id.strip()
    key = trimmed.lower()
    if not ACCOUNT_ID_PATTERN.fullmatch(trimmed):
        key = ACCOUNT_ID_INVALID_CHARACTERS.sub("-", key).strip("-")[:64]
    return "" if key in BLOCKED_ACCOUNT_IDS else key


def _known_account_ids(
    name: str, channel: dict[str, Any], accounts: dict[str, Any]
) -> set[str]:
    """Return the normalized ids of every account OpenClaw resolves for a
    channel: the configured accounts and the implicit ``default`` account."""
    if not accounts:
        return {DEFAULT_CHANNEL_ACCOUNT}
    known = {_account_key(account_id) for account_id in accounts}
    if _root_defines_default_account(name, channel):
        known.add(DEFAULT_CHANNEL_ACCOUNT)
    return known


def _enabled_accounts(
    name: str, channel: dict[str, Any], accounts: dict[str, Any]
) -> list[tuple[str, dict[str, Any]]]:
    """Return the enabled accounts; without accounts, the root is ``default``.

    OpenClaw also runs an implicit ``default`` account beside named accounts
    when the channel root holds its credentials.
    """
    if not accounts:
        return [(DEFAULT_CHANNEL_ACCOUNT, {})]
    enabled = [
        (account_id, account)
        for account_id, account in accounts.items()
        if isinstance(account, dict) and _channel_enabled(account)
    ]
    if DEFAULT_CHANNEL_ACCOUNT not in {
        _account_key(account_id) for account_id in accounts
    } and _root_defines_default_account(name, channel):
        enabled.append((DEFAULT_CHANNEL_ACCOUNT, {}))
    return enabled


def _root_defines_default_account(name: str, channel: dict[str, Any]) -> bool:
    if name == "msteams":
        return bool(TEAMS_ACCOUNT_IDENTITY_FIELDS & set(channel))
    if name == "openclaw-weixin":
        return False
    return all(
        _has_setting(channel, credential)
        for credential in _required_credentials(name, channel, {})
    )


def _inherits_credential(name: str, account_id: str, credential: str) -> bool:
    """Return whether an account reads a credential from the channel root."""
    return not (
        name == "msteams"
        and _account_key(account_id) != DEFAULT_CHANNEL_ACCOUNT
        and credential in TEAMS_ACCOUNT_IDENTITY_FIELDS
    )


def _validate_channel_accounts(
    name: str, channel: dict[str, Any], *, field: str
) -> None:
    """Require a credential source for every enabled account.

    An account reads each credential from its own settings, then from the
    channel root. OpenClaw's environment fallback serves only the account
    whose id is ``default``, so every other account needs a reference.
    """
    accounts = _channel_accounts(channel, field=field)
    if (
        "defaultAccount" in channel
        and name != "openclaw-weixin"
        and _account_key(channel["defaultAccount"])
        not in _known_account_ids(name, channel, accounts)
    ):
        raise _channel_error(
            "OpenClaw channel defaultAccount must name a configured account",
            f"{field}.defaultAccount",
        )
    if not _channel_enabled(channel):
        return
    enabled = _enabled_accounts(name, channel, accounts)
    if not enabled:
        raise _channel_error(
            "OpenClaw channel has no enabled account; disable the channel instead",
            f"{field}.accounts",
        )
    for account_id, account in enabled:
        fallback = (
            CHANNEL_DEFAULT_ACCOUNT_ENV[name]
            if _account_key(account_id) == DEFAULT_CHANNEL_ACCOUNT
            else {}
        )
        for credential in _required_credentials(name, channel, account):
            if (
                _has_setting(account, credential)
                or credential in fallback
                or (
                    _has_setting(channel, credential)
                    and _inherits_credential(name, account_id, credential)
                )
            ):
                continue
            raise _channel_error(
                f"OpenClaw channel account requires an environment reference for "
                f"{credential}; the native environment fallback serves only the "
                "account named default"
                if credential in CHANNEL_SECRET_FIELDS
                else f"OpenClaw channel account requires {credential}",
                f"{field}.accounts.{account_id}.{credential}"
                if accounts
                else f"{field}.{credential}",
            )
    if name == "telegram":
        _validate_telegram_token_owners(channel, enabled, field=field)


def _validate_telegram_token_owners(
    channel: dict[str, Any],
    enabled: list[tuple[str, dict[str, Any]]],
    *,
    field: str,
) -> None:
    """Reject enabled Telegram accounts that would share one bot token.

    OpenClaw starts one account per bot token and fails the others. A named
    account without its own token uses the root token, which the implicit
    default account already uses.
    """
    owners: dict[str, str] = {}
    # The default account owns the root token, so name the account that reuses it.
    ordered = sorted(
        enabled, key=lambda item: _account_key(item[0]) != DEFAULT_CHANNEL_ACCOUNT
    )
    for account_id, account in ordered:
        if "botToken" in account:
            source = account["botToken"]
        elif "botToken" in channel:
            source = channel["botToken"]
        elif _account_key(account_id) == DEFAULT_CHANNEL_ACCOUNT:
            source = CHANNEL_DEFAULT_ACCOUNT_ENV["telegram"]["botToken"]
        else:
            continue
        token = json.dumps(source, sort_keys=True)
        if token in owners:
            raise _channel_error(
                f"OpenClaw Telegram accounts {owners[token]} and {account_id} use "
                "the same bot token; OpenClaw starts one account per token",
                f"{field}.accounts.{account_id}.botToken",
            )
        owners[token] = account_id


def _validate_channel_binding(
    binding: Any, channels: dict[str, Any], *, index: int, agent_id: str
) -> None:
    field = f"{CHANNEL_CONFIG_FIELD}.bindings[{index}]"
    if not isinstance(binding, dict) or binding.get("agentId") != agent_id:
        raise _channel_error(
            "Every OpenClaw channel binding must target the configured agent",
            f"{field}.agentId",
            agent_id=agent_id,
        )
    match = binding.get("match")
    if not isinstance(match, dict):
        raise _channel_error(
            "OpenClaw channel binding match must be an object", f"{field}.match"
        )
    channel_name = match.get("channel")
    channel = channels.get(channel_name) if isinstance(channel_name, str) else None
    if channel_name == CHANNEL_DEFAULTS_KEY or not isinstance(channel, dict):
        raise _channel_error(
            "OpenClaw channel binding must match a configured channel",
            f"{field}.match.channel",
        )
    account_id = match.get("accountId")
    if account_id is None or account_id == "*":
        return
    if channel_name == "openclaw-weixin":
        return  # WeChat account ids come from QR login, not the configuration.
    accounts = channel.get("accounts")
    accounts = accounts if isinstance(accounts, dict) else {}
    if _account_key(account_id) not in _known_account_ids(
        channel_name, channel, accounts
    ):
        raise _channel_error(
            "OpenClaw channel binding must match a configured account",
            f"{field}.match.accountId",
        )


def _validate_channel_api_roots(value: Any, *, field: str) -> None:
    """Reject Telegram API roots that could transmit credentials in cleartext."""

    if not isinstance(value, dict):
        return
    for name, child in value.items():
        child_field = f"{field}.{name}"
        if name == "apiRoot":
            if not isinstance(child, str):
                raise lifecycle.LifecycleError(
                    "openclaw_invalid_configuration",
                    "OpenClaw Telegram apiRoot must be a string",
                    metadata={"field": child_field},
                )
            parsed = urlsplit(child)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.query
                or parsed.fragment
            ):
                raise lifecycle.LifecycleError(
                    "openclaw_invalid_configuration",
                    "OpenClaw Telegram apiRoot must use HTTP(S) without credentials, a query, or a fragment",
                    metadata={"field": child_field},
                )
            if parsed.scheme == "http":
                try:
                    address = ipaddress.ip_address(parsed.hostname)
                except ValueError:
                    address = None
                if address is None or not address.is_loopback:
                    raise lifecycle.LifecycleError(
                        "openclaw_invalid_configuration",
                        "OpenClaw Telegram HTTP apiRoot must use a literal loopback IP address",
                        metadata={"field": child_field},
                    )
        else:
            _validate_channel_api_roots(child, field=child_field)


def _secret_ref_env_names(value: Any) -> set[str]:
    names: set[str] = set()
    if isinstance(value, dict):
        if value.get("source") == "env":
            identifier = value.get("id")
            if isinstance(identifier, str) and identifier:
                names.add(identifier)
        for child in value.values():
            names.update(_secret_ref_env_names(child))
    elif isinstance(value, list):
        for child in value:
            names.update(_secret_ref_env_names(child))
    return names


def _channel_secret_env_names(channel_config: Any) -> set[str]:
    """Return the variables the Gateway's enabled channels read at start.

    These are the referenced variables of enabled channels and accounts, plus
    the native fallback variables that the account named ``default`` reads
    when neither it nor the channel root references a credential.
    Disabled channels and accounts need none.
    """
    channels = (
        channel_config.get("channels") if isinstance(channel_config, dict) else None
    )
    if not isinstance(channels, dict):
        return set()
    names: set[str] = set()
    for name, channel in channels.items():
        if not isinstance(channel, dict) or name not in SUPPORTED_CHANNELS:
            continue
        if not _channel_enabled(channel):
            continue
        accounts = channel.get("accounts")
        accounts = accounts if isinstance(accounts, dict) else {}
        root = {key: value for key, value in channel.items() if key != "accounts"}
        names.update(_secret_ref_env_names(root))
        for account_id, account in _enabled_accounts(name, channel, accounts):
            names.update(_secret_ref_env_names(account))
            if _account_key(account_id) != DEFAULT_CHANNEL_ACCOUNT:
                continue
            for credential in _required_credentials(name, channel, account):
                if _has_setting(account, credential) or _has_setting(
                    channel, credential
                ):
                    continue
                fallback = CHANNEL_DEFAULT_ACCOUNT_ENV[name].get(credential)
                if fallback is not None:
                    names.add(fallback)
    return names


# How often startup reads the Gateway's channel status.
CHANNEL_STATUS_INTERVAL_SECONDS = 0.5
# Longest native channel error that startup reports.
CHANNEL_ERROR_DETAIL_LIMIT = 500


def _enabled_channels(
    channel_config: dict[str, Any] | None,
) -> dict[str, set[str]]:
    """Map each enabled channel to the account ids startup must see connect.

    WeChat account ids come from QR login state, not from the configuration,
    so startup waits for the accounts its status reports.
    """
    channels = (channel_config or {}).get("channels")
    if not isinstance(channels, dict):
        return {}
    expected: dict[str, set[str]] = {}
    for name, channel in channels.items():
        if (
            name not in SUPPORTED_CHANNELS
            or not isinstance(channel, dict)
            or not _channel_enabled(channel)
        ):
            continue
        if name == "openclaw-weixin":
            expected[name] = set()
            continue
        accounts = channel.get("accounts")
        accounts = accounts if isinstance(accounts, dict) else {}
        expected[name] = {
            _account_key(account_id)
            for account_id, _ in _enabled_accounts(name, channel, accounts)
        }
    return expected


def _channel_account_state(snapshot: dict[str, Any]) -> str:
    """Classify one native account snapshot as ready, pending, or failed.

    This follows OpenClaw's own channel health policy: a blocked account, a
    terminal disconnect, or unavailable ingress cannot recover without a
    restart, and an account still starting or not yet connected can.
    """
    if snapshot.get("configured") is False or snapshot.get("linked") is False:
        return "failed"
    if snapshot.get("ingressUnavailable") is True:
        return "failed"
    if snapshot.get("lifecycle") == "blocked":
        return "failed"
    if not snapshot.get("running") and snapshot.get("terminalDisconnect"):
        return "failed"
    if (
        not snapshot.get("running")
        or snapshot.get("lifecycle") in {"starting", "recovering", "stopped"}
        or snapshot.get("connected") is False
    ):
        return "pending"
    return "ready"


def _redact(text: str, secrets_: list[str]) -> str:
    for value in secrets_:
        text = text.replace(value, "[redacted]")
    return text[:CHANNEL_ERROR_DETAIL_LIMIT]


def _channel_readiness(
    status: dict[str, Any], channels: dict[str, set[str]], secrets_: list[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the failed and the pending accounts of the selected channels.

    An expected account that the status omits stays pending: the Gateway
    leaves out an account whose status it could not read.
    """
    snapshots = status.get("channelAccounts")
    snapshots = snapshots if isinstance(snapshots, dict) else {}
    failed: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for channel, expected in channels.items():
        accounts = [
            account
            for account in snapshots.get(channel) or []
            if isinstance(account, dict) and account.get("enabled") is not False
        ]
        if not accounts:
            pending.append({"channel": channel, "account_id": None})
            continue
        reported = {_account_key(account.get("accountId")) for account in accounts}
        pending.extend(
            {"channel": channel, "account_id": account_id}
            for account_id in sorted(expected - reported)
        )
        for account in accounts:
            entry = {"channel": channel, "account_id": account.get("accountId")}
            state = _channel_account_state(account)
            if state == "failed":
                entry["state"] = account.get("healthState") or account.get(
                    "lifecycle", "unconfigured"
                )
                if isinstance(account.get("lastError"), str):
                    entry["detail"] = _redact(account["lastError"], secrets_)
                failed.append(entry)
            elif state == "pending":
                pending.append(entry)
    return failed, pending


def _unused_channel_fallbacks(
    channel_config: dict[str, Any] | None, needed: set[str]
) -> set[str]:
    """Return native fallback variables that configured channels do not use.

    OpenClaw adds an implicit default account when its fallback variable is
    set, so an inherited variable could start a bot the configuration never
    selected.
    """
    channels = (channel_config or {}).get("channels", {})
    return {
        variable
        for name in channels
        if name in CHANNEL_DEFAULT_ACCOUNT_ENV
        for variable in CHANNEL_DEFAULT_ACCOUNT_ENV[name].values()
        if variable not in needed
    }


def _resolve_skill_paths(config: contract.AgentConfig, base_dir: Path) -> list[str]:
    paths: list[str] = []
    for index, path in enumerate(config.skills.paths if config.skills else []):
        try:
            directory = (base_dir / path).resolve(strict=True)
        except (OSError, RuntimeError):
            raise lifecycle.LifecycleError(
                "openclaw_skill_not_found",
                "A configured NeMo Fabric skill path does not exist",
                metadata={"field": f"skills.paths[{index}]"},
            ) from None
        if not directory.is_dir() or not (directory / "SKILL.md").is_file():
            raise lifecycle.LifecycleError(
                "openclaw_skill_invalid",
                "NeMo Fabric skill paths must be directories containing a SKILL.md file",
                metadata={"field": f"skills.paths[{index}]"},
            )
        paths.append(str(directory))
    return paths


def _skill_plan(
    config: contract.AgentConfig,
    context: contract.RuntimeContext,
    *,
    base_dir: Path,
    command: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float = openclaw_skills.READER_TIMEOUT_SECONDS,
) -> openclaw_skills.SkillPlan:
    """Check ``skills.directories`` and ``skills.bundled`` in the task environment.

    ``paths`` keeps its own checks in :func:`_resolve_skill_paths`. Front
    matter is read with ``command``'s OpenClaw package within ``timeout``.
    """

    skills = config.skills
    if skills is None or (skills.directories is None and skills.bundled is None):
        return openclaw_skills.SkillPlan()
    settings = config.harness.settings if config.harness else {}
    if command is None and skills.bundled is not None:
        command = _resolve_command(settings, base_dir)
    command_env = os.environ if env is None else env
    bundled_dir = (
        openclaw_skills.bundled_skills_dir(command, command_env)
        if command is not None
        else None
    )
    agent_id = _agent_id(settings)
    # The generated roster: the configured agent plus authored native settings.
    roster: dict[str, Any] = {"agents": {"entries": {agent_id: {}}}}
    if "agents" in settings:
        _merge_native_settings(
            roster, "agents", settings["agents"], field="harness.settings.agents"
        )
    return openclaw_skills.plan(
        config,
        base_dir=base_dir,
        workspace=Path(context.environment.workspace or ".").resolve(),
        bundled_dir=bundled_dir,
        reader=openclaw_skills.candidate_reader(
            command, env=command_env, timeout=timeout
        ),
        custodian=openclaw_skills.owns_custodian_skills(roster["agents"], agent_id),
        nix_mode=command_env.get("OPENCLAW_NIX_MODE") == "1",
        package=openclaw_skills.package_root(command) if command is not None else None,
    )


def _skills_section(
    config: contract.AgentConfig,
    base_dir: Path,
    skill_plan: openclaw_skills.SkillPlan,
) -> dict[str, Any]:
    """Return the generated ``skills`` section.

    Extension skills that ``skills.bundled`` leaves out are turned off by
    name in ``entries``.
    """

    skills: dict[str, Any] = {}
    skill_paths = _resolve_skill_paths(config, base_dir) + skill_plan.extra_dirs
    if skill_paths:
        skills["load"] = {"extraDirs": skill_paths}
    if skill_plan.disabled_extensions:
        skills["entries"] = {
            name: {"enabled": False} for name in skill_plan.disabled_extensions
        }
    return skills


def _resolve_command(settings: dict[str, Any], base_dir: Path) -> Path:
    configured = settings.get("openclaw_command", "openclaw")
    if not isinstance(configured, str) or not configured.strip():
        raise lifecycle.LifecycleError(
            "openclaw_invalid_configuration",
            "OpenClaw openclaw_command must be a non-empty string",
            metadata={"field": "harness.settings.openclaw_command"},
        )
    value = configured.strip()
    candidate: Path | None
    if Path(value).is_absolute():
        candidate = Path(value)
    elif len(Path(value).parts) > 1:
        candidate = base_dir / value
    else:
        found = shutil.which(value)
        candidate = Path(found) if found else None
    if (
        candidate is None
        or not candidate.is_file()
        or not os.access(candidate, os.X_OK)
    ):
        raise lifecycle.LifecycleError(
            "openclaw_command_not_found",
            f"OpenClaw command {configured!r} was not found or is not executable",
            metadata={"field": "harness.settings.openclaw_command"},
        )
    return candidate.resolve()


def _port_available(port: int) -> bool:
    """Return whether one loopback TCP port is available."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        return True
    except (OSError, OverflowError):
        return False
    finally:
        sock.close()


def _select_port(settings: dict[str, Any]) -> int:
    """Select a base port with available Gateway and browser control ports.

    OpenClaw derives the browser control port at base + 2. Managed browser CDP
    ports are auto-allocated from base + 11 through base + 110, so they do not
    need to be preflighted here. See "Port mapping (derived)":
    https://docs.openclaw.ai/gateway/multiple-gateways#port-mapping-derived
    """
    configured_range = settings.get("port_range")
    if configured_range is not None:
        if not isinstance(configured_range, dict) or set(configured_range) != {
            "start",
            "end",
        }:
            raise lifecycle.LifecycleError(
                "openclaw_invalid_configuration",
                "OpenClaw port_range must contain integer start and end fields",
                metadata={"field": "harness.settings.port_range"},
            )
        start = configured_range["start"]
        end = configured_range["end"]
        if (
            isinstance(start, bool)
            or not isinstance(start, int)
            or isinstance(end, bool)
            or not isinstance(end, int)
            or start < 1
            or end > MAX_TCP_PORT
            or end - start < MAX_DERIVED_PORT_OFFSET
        ):
            raise lifecycle.LifecycleError(
                "openclaw_invalid_configuration",
                "OpenClaw port_range must be a valid TCP range spanning at least 111 ports",
                metadata={"field": "harness.settings.port_range"},
            )
        candidate_count = end - MAX_DERIVED_PORT_OFFSET - start + 1
        first_offset = secrets.randbelow(candidate_count)
        for attempt in range(min(MAX_PORT_ATTEMPTS, candidate_count)):
            candidate = start + (first_offset + attempt) % candidate_count
            if _port_available(candidate) and _port_available(candidate + 2):
                return candidate
        raise lifecycle.LifecycleError(
            "openclaw_port_unavailable",
            "OpenClaw could not find an available base port in the configured range",
            metadata={"port_range": configured_range},
            retryable=True,
        )

    for _ in range(MAX_PORT_ATTEMPTS):
        with socket.create_server(("127.0.0.1", 0)) as sock:
            _, base_port = sock.getsockname()
            if base_port + MAX_DERIVED_PORT_OFFSET <= MAX_TCP_PORT and _port_available(
                base_port + 2
            ):
                return base_port

    raise lifecycle.LifecycleError(
        "openclaw_port_unavailable",
        "OpenClaw could not find an available local port range",
        retryable=True,
    )


def _mcp_config(config: contract.AgentConfig) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, server in (config.mcp.servers if config.mcp else {}).items():
        transport = server.transport.strip().lower().replace("_", "-")
        if transport in {"command", "process"}:
            transport = "stdio"
        if transport == "http":
            transport = "streamable-http"
        if transport not in {"stdio", "sse", "streamable-http"}:
            raise lifecycle.LifecycleError(
                "openclaw_unsupported_mcp_transport",
                f"OpenClaw MCP server {name!r} uses unsupported transport {server.transport!r}",
                metadata={"field": f"mcp.servers.{name}.transport"},
            )
        if server.authentication is not None:
            raise lifecycle.LifecycleError(
                "openclaw_unsupported_mcp_authentication",
                f"OpenClaw MCP server {name!r} does not support authentication",
                metadata={"field": f"mcp.servers.{name}.authentication"},
            )
        item: dict[str, Any] = {"enabled": True, "transport": transport}
        if transport == "stdio":
            item.update(command=server.url, args=server.args)
            if server.env:
                item["env"] = server.env
        else:
            item["url"] = server.url
            if server.custom_headers:
                common_utils.validate_http_headers(name, server.custom_headers)
                item["headers"] = server.custom_headers
        tool_filter: dict[str, list[str]] = {}
        if server.allowed_tools == []:
            tool_filter["exclude"] = ["*"]
        else:
            if server.allowed_tools is not None:
                tool_filter["include"] = server.allowed_tools
            if server.blocked_tools:
                tool_filter["exclude"] = server.blocked_tools
        if tool_filter:
            item["toolFilter"] = tool_filter
        result[name] = item
    return result


def _session_key(agent_id: str, user: str) -> str:
    """Return the session key OpenClaw derives for a Chat Completions ``user``."""

    return f"agent:{agent_id}:openai-user:{user}".lower()


def _unavailable_mcp_servers(
    inventory: Any, transports: dict[str, str]
) -> list[dict[str, str]]:
    """Return configured servers that OpenClaw's tool inventory reports as failed."""

    notices = inventory.get("notices") if isinstance(inventory, dict) else None
    entries: dict[str, dict[str, str]] = {}
    for notice in notices if isinstance(notices, list) else []:
        notice_id = notice.get("id") if isinstance(notice, dict) else None
        if not isinstance(notice_id, str) or not notice_id.startswith(
            MCP_SERVER_DIAGNOSTIC_PREFIX
        ):
            continue
        name = notice_id.removeprefix(MCP_SERVER_DIAGNOSTIC_PREFIX)
        if name not in transports or name in entries:
            continue
        # The message is used only to classify the failure and is never reported.
        message = notice.get("message")
        timed_out = isinstance(message, str) and re.search(
            r"\btimed out\b", message, re.IGNORECASE
        )
        entries[name] = mcp_availability.unavailable_server(
            name,
            transports[name],
            mcp_availability.TIMED_OUT if timed_out else mcp_availability.FAILED,
        )
    return list(entries.values())


def _merge_native_settings(
    target: dict[str, Any], key: str, authored: Any, *, field: str
) -> None:
    """Write authored native leaves without replacing generated configuration.

    The descriptor's closed schema keeps these sections apart from the keys the
    adapter generates; a collision is refused rather than overwritten.
    """
    existing = target.get(key)
    if not isinstance(authored, dict) or (
        existing is not None and not isinstance(existing, dict)
    ):
        if key in target:
            raise lifecycle.LifecycleError(
                "openclaw_invalid_configuration",
                "OpenClaw native setting conflicts with NeMo Fabric-generated configuration",
                metadata={"field": field},
            )
        target[key] = authored
        return
    section = {} if existing is None else existing
    for name, value in authored.items():
        _merge_native_settings(section, name, value, field=f"{field}.{name}")
    if section:
        target[key] = section


PLUGIN_SECTIONS = ("bundled", "external")
PLUGINS_FIELD = "harness.settings.plugins"
# The origin OpenClaw reports for a plugin from each section.
PLUGIN_ORIGINS = {"bundled": "bundled", "external": "config"}


def _plugin_entries(settings: dict[str, Any]) -> list[tuple[str, str, Any]]:
    """Return ``(section, plugin id, entry)`` for every authored plugin entry."""
    plugins = settings.get("plugins")
    found: list[tuple[str, str, Any]] = []
    for section in PLUGIN_SECTIONS:
        block = plugins.get(section) if isinstance(plugins, dict) else None
        entries = block.get("entries") if isinstance(block, dict) else None
        for plugin_id, entry in (entries or {}).items():
            found.append((section, plugin_id, entry))
    return found


def _plugin_field(section: str, plugin_id: str) -> str:
    return f"{PLUGINS_FIELD}.{section}.entries.{plugin_id}"


def _resolve_plugin_paths(paths: list[str], base_dir: Path) -> list[str]:
    """Resolve ``external.paths`` against the base directory; each must exist."""
    return [
        str(
            common_plugins.resolve_plugin_path(
                path,
                base_dir,
                harness="openclaw",
                label="OpenClaw",
                field=f"{PLUGINS_FIELD}.external.paths[{index}]",
            )
        )
        for index, path in enumerate(paths)
    ]


def _merge_plugin_settings(
    result: dict[str, Any], authored: dict[str, Any], *, base_dir: Path
) -> None:
    """Write ``bundled`` and ``external`` plugins as OpenClaw's native section."""
    entries: dict[str, Any] = {}
    sections: dict[str, str] = {}
    for section, plugin_id, entry in _plugin_entries({"plugins": authored}):
        if plugin_id == SHARED_CONFIG_PLUGIN:
            raise lifecycle.LifecycleError(
                "openclaw_invalid_configuration",
                f"OpenClaw plugin id {SHARED_CONFIG_PLUGIN} is reserved for NeMo Fabric",
                metadata={"field": _plugin_field(section, plugin_id)},
            )
        if plugin_id in sections:
            raise lifecycle.LifecycleError(
                "openclaw_invalid_configuration",
                f"OpenClaw plugin {plugin_id} is listed as both "
                f"{sections[plugin_id]} and {section}",
                metadata={"field": _plugin_field(section, plugin_id)},
            )
        sections[plugin_id] = section
        entries[plugin_id] = copy.deepcopy(entry)
    if entries:
        _merge_native_settings(
            result, "plugins", {"entries": entries}, field=PLUGINS_FIELD
        )
    external = authored.get("external")
    paths = external.get("paths") if isinstance(external, dict) else None
    if paths:
        section = result.setdefault("plugins", {}).setdefault("load", {})
        section["paths"] = list(
            dict.fromkeys(
                [*section.get("paths", []), *_resolve_plugin_paths(paths, base_dir)]
            )
        )


def _requested_plugins(settings: dict[str, Any]) -> list[tuple[str, str]]:
    """Return ``(field, plugin id)`` for each plugin the settings turn on."""
    return [
        (_plugin_field(section, plugin_id), plugin_id)
        for section, plugin_id, entry in _plugin_entries(settings)
        if isinstance(entry, dict) and entry.get("enabled") is True
    ]


def _plugin_setting_field(
    settings: dict[str, Any],
    native_path: str,
    *,
    load_paths: list[str] | None = None,
    relay_path: str | None = None,
) -> str:
    """Map an OpenClaw ``plugins.…`` config path to the authored setting.

    With Relay on, ``relay_path`` is the NeMo Relay plugin folder in
    ``load_paths``; its entry and load path come from the Relay setting.
    """
    parts = native_path.split(".")
    if relay_path is not None:
        if (
            len(parts) >= 3
            and parts[1] == "entries"
            and parts[2] == openclaw_relay.PLUGIN_ID
        ):
            return openclaw_relay.FIELD
        index = re.fullmatch(
            r"plugins\.load\.paths(?:\.|\[)(\d+)\]?(?:\..*)?", native_path
        )
        if index and (load_paths or [])[int(index[1]) : int(index[1]) + 1] == [
            relay_path
        ]:
            return openclaw_relay.FIELD
    if len(parts) >= 3 and parts[1] == "entries":
        for section, plugin_id, _ in _plugin_entries(settings):
            if plugin_id == parts[2]:
                return ".".join([_plugin_field(section, plugin_id), *parts[3:]])
    if len(parts) >= 2 and parts[1] == "load":
        return f"{PLUGINS_FIELD}.external.paths"
    return PLUGINS_FIELD


async def _check_plugins(
    port: int, token: str, requested: list[tuple[str, str]], *, timeout: float
) -> None:
    """Fail start unless the running Gateway loaded every requested plugin."""
    if not requested:
        return
    client = gateway.SessionClient(f"http://127.0.0.1:{port}", token)
    try:
        listing = await client.call("plugins.list", {}, timeout=timeout)
    except lifecycle.LifecycleError:
        raise lifecycle.LifecycleError(
            "openclaw_command_failed",
            "OpenClaw Gateway did not report its plugins",
            metadata={"method": "plugins.list"},
        ) from None
    finally:
        await client.close()
    plugins = {
        plugin["id"]: plugin
        for plugin in listing.get("plugins", [])
        if isinstance(plugin, dict) and isinstance(plugin.get("id"), str)
    }

    def lookup(plugin_id: str) -> str | None:
        plugin = plugins.get(plugin_id)
        if plugin is None or plugin.get("installed") is False:
            return None  # catalog-only entries aren't on this Gateway
        runtime = plugin.get("runtime")
        runtime = runtime if isinstance(runtime, dict) else {}
        state = runtime.get("state")
        if state == "active":
            return ""
        return str(runtime.get("error") or state or "not loaded")

    for field, plugin_id in requested:
        plugin = plugins.get(plugin_id) or {}
        origin = plugin.get("origin")
        section = field.split(".")[3]
        if plugin.get("installed") is not False and origin not in (
            None,
            PLUGIN_ORIGINS[section],
        ):
            raise lifecycle.LifecycleError(
                common_plugins.not_found_code("openclaw"),
                f"OpenClaw plugin {plugin_id!r} was not found in {section}; "
                f"the Gateway's copy has origin {origin}",
                metadata={"field": field, "plugin": plugin_id, "origin": origin},
            )
    common_plugins.check_requested(
        requested,
        lookup,
        harness="openclaw",
        label="OpenClaw",
    )


async def _verify_relay(port: int, token: str, *, timeout: float) -> dict[str, str]:
    """Fail start unless the managed Gateway runs NeMo Relay telemetry."""
    client = gateway.SessionClient(f"http://127.0.0.1:{port}", token)
    try:
        return await openclaw_relay.verify(client.call, timeout=timeout)
    finally:
        await client.close()


def _service_has_relay(path: Path) -> bool:
    """Return whether a prepared service's Gateway loaded Relay telemetry."""
    try:
        connection = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise lifecycle.LifecycleError(
            "openclaw_invalid_service_context",
            "OpenClaw service connection context is invalid",
        ) from error
    return isinstance(connection, dict) and connection.get("relay") is True


def _raise_plugin_config_issues(
    output: str,
    settings: dict[str, Any],
    *,
    load_paths: list[str] | None = None,
    relay_path: str | None = None,
) -> None:
    """Report a plugin setting ``openclaw config validate --json`` rejects."""
    try:
        report = json.loads(output)
    except ValueError:
        return
    issues = report.get("issues") if isinstance(report, dict) else None
    for issue in issues if isinstance(issues, list) else []:
        path = issue.get("path") if isinstance(issue, dict) else None
        if isinstance(path, str) and path.startswith("plugins."):
            message = str(issue.get("message", "invalid value"))
            raise lifecycle.LifecycleError(
                "openclaw_invalid_configuration",
                f"OpenClaw rejected plugin setting {path}: {message}",
                metadata={
                    "field": _plugin_setting_field(
                        settings, path, load_paths=load_paths, relay_path=relay_path
                    ),
                    "detail": message,
                },
            )


def _openclaw_config(
    config: contract.AgentConfig,
    context: contract.RuntimeContext,
    *,
    base_dir: Path,
    port: int,
    token_env: str,
    dashboard: bool = False,
    skill_plan: openclaw_skills.SkillPlan | None = None,
    openclaw_version: str = "2026.9.34",
    relay_plugin: openclaw_relay.RelayPlugin | None = None,
) -> dict[str, Any]:
    model = _selected_model(config)
    model_id = model.model
    streaming_usage = model.settings.get("supports_usage_in_streaming")
    if "supports_usage_in_streaming" in model.settings and (
        type(streaming_usage) is not bool or model.base_url is None
    ):
        raise lifecycle.LifecycleError(
            "openclaw_invalid_configuration",
            "OpenClaw supports_usage_in_streaming must be a boolean and requires models.base_url",
            metadata={"field": "models.settings.supports_usage_in_streaming"},
        )
    # The descriptor's model extension schema limits api to OpenClaw's request
    # adapters; it selects the wire protocol and where the key goes, such as
    # x-api-key for anthropic-messages.
    api = model.extensions.get("api", "openai-completions")
    if "api" in model.extensions and model.base_url is None:
        raise lifecycle.LifecycleError(
            "openclaw_invalid_configuration",
            "OpenClaw model api requires models.base_url",
            metadata={"field": "models.api"},
        )
    model_ref = f"{model.provider}/{model_id}"
    params = {
        key: value
        for key, value in {
            "temperature": model.temperature,
            "topP": model.top_p,
            "maxTokens": model.max_tokens,
        }.items()
        if value is not None
    }
    workspace = context.environment.workspace or "."
    result: dict[str, Any] = {
        "gateway": {
            "mode": "local",
            "port": port,
            "bind": "loopback",
            "auth": {
                "mode": "token",
                "token": {"source": "env", "provider": "default", "id": token_env},
            },
            "controlUi": {
                "enabled": True,
                "allowedOrigins": [
                    f"http://127.0.0.1:{port}",
                    f"http://localhost:{port}",
                    *native_interfaces.public_origins(
                        config.harness.settings if config.harness else {}
                    ),
                ],
            }
            if dashboard
            else {"enabled": False},
            "http": {"endpoints": {"chatCompletions": {"enabled": True}}},
        },
        "agents": {
            "defaults": {
                "workspace": str(Path(workspace).resolve()),
                "skipBootstrap": True,
                "model": {"primary": model_ref},
                "models": {
                    model_ref: {
                        "params": params,
                        "agentRuntime": {"id": "openclaw"},
                    }
                },
            }
        },
        "telemetry": {"enabled": False},
        "update": {"checkOnStart": False},
        "models": {"catalogRefresh": {"enabled": False}},
        "discovery": {"mdns": {"mode": "off"}},
    }
    agent_id = _agent_id(config.harness.settings if config.harness else {})
    result["agents"]["entries"] = {agent_id: {}}
    if config.instructions is not None and config.instructions.system is not None:
        result["agents"]["defaults"]["contextInjection"] = "never"
        if _native_chat_enabled(config.harness.settings if config.harness else {}):
            result["plugins"] = {
                "load": {"paths": [str(SHARED_CONFIG_PLUGIN_SOURCE)]},
                "entries": {
                    SHARED_CONFIG_PLUGIN: {
                        "enabled": True,
                        "hooks": {
                            "allowConversationAccess": True,
                            "allowPromptInjection": True,
                        },
                        "config": {
                            "agentId": agent_id,
                            "systemInstruction": config.instructions.system.content,
                        },
                    }
                },
            }
    if skill_plan is None:
        skill_plan = _skill_plan(config, context, base_dir=base_dir)
    skills = _skills_section(config, base_dir, skill_plan)
    if skills:
        result["skills"] = skills
    if config.tools is not None:
        tools: dict[str, list[str]] = {}
        if config.tools.enabled == []:
            tools["deny"] = ["*"]
        else:
            if config.tools.enabled is not None:
                tools["allow"] = config.tools.enabled
            if config.tools.blocked:
                tools["deny"] = config.tools.blocked
        if tools:
            result["tools"] = tools
    mcp = _mcp_config(config)
    if mcp:
        result["mcp"] = {"servers": mcp}
    settings = config.harness.settings if config.harness else {}
    for section in NATIVE_SETTING_SECTIONS:
        if section == "plugins" and section in settings:
            _merge_plugin_settings(result, settings[section], base_dir=base_dir)
        elif section in settings:
            _merge_native_settings(
                result,
                section,
                settings[section],
                field=f"harness.settings.{section}",
            )
    if relay_plugin is not None:
        openclaw_relay.add_to_config(result, relay_plugin)
    provider: dict[str, Any] = {}
    if model.base_url is not None:
        provider.update(
            {
                "baseUrl": model.base_url,
                "api": api,
                "models": [{"id": model_id, "name": model_id}],
            }
        )
        if model.max_tokens is not None:
            provider["models"][0]["maxTokens"] = model.max_tokens
        if streaming_usage is not None:
            provider["models"][0]["compat"] = {
                "supportsUsageInStreaming": streaming_usage
            }
    if model.api_key_env is not None:
        provider["apiKey"] = {
            "source": "env",
            "provider": "default",
            "id": model.api_key_env,
        }
    if provider:
        result["models"]["providers"] = {model.provider: provider}
    channel_config = _channel_config(
        config.harness.settings if config.harness else {}, agent_id=agent_id
    )
    if channel_config is not None:
        # Managed runtimes and prepared services both host the channels on
        # the Gateway they start from this configuration.
        result.update(channel_config)
        _bind_teams_listener_to_loopback(result["channels"], openclaw_version)
    if openclaw_version != "2026.9.34":
        for entry in result.get("plugins", {}).get("entries", {}).values():
            hooks = entry.get("hooks", {})
            if "allowPromptInjection" in hooks:
                hooks["allowPromptModification"] = hooks.pop("allowPromptInjection")
    return result


def _copy_shared_config_plugin(plugins: dict[str, Any], state_dir: Path) -> None:
    """Load the instruction plugin from regular files that the runtime owns.

    OpenClaw rejects hard-linked plugin files, and installers such as uv
    hard-link a wheel's files from their cache, so the packaged files cannot
    be loaded in place.
    """
    paths = plugins.get("load", {}).get("paths", [])
    if str(SHARED_CONFIG_PLUGIN_SOURCE) not in paths:
        return
    target = openclaw_plugins.state_folder(state_dir) / SHARED_CONFIG_PLUGIN
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        raise lifecycle.LifecycleError(
            "session_incompatible",
            "Retained OpenClaw instruction plugin folder is invalid",
            metadata={"path": str(target)},
        )
    target.mkdir(mode=0o700, exist_ok=True)
    for source in SHARED_CONFIG_PLUGIN_SOURCE.iterdir():
        if not source.is_file():
            continue
        copied = target / source.name
        # Replace rather than rewrite, so no earlier link survives.
        copied.unlink(missing_ok=True)
        copied.write_bytes(source.read_bytes())
        copied.chmod(0o600)
    plugins["load"]["paths"] = [
        str(target) if path == str(SHARED_CONFIG_PLUGIN_SOURCE) else path
        for path in paths
    ]


def _bind_teams_listener_to_loopback(
    channels: dict[str, Any], openclaw_version: str
) -> None:
    """Keep Teams' separate callback listener on loopback unless set otherwise.

    OpenClaw 2026.9.34 opens that listener on port 3978 of every interface
    when ``legacyWebhook`` is unset; 2026.11.13 opens none by default. A
    listener without ``host`` binds every interface on both releases.
    """
    teams = channels.get("msteams")
    if not isinstance(teams, dict) or not _channel_enabled(teams):
        return
    if openclaw_version == "2026.9.34" and "legacyWebhook" not in teams:
        teams["legacyWebhook"] = {"port": 3978, "host": LOOPBACK_HOST}
    accounts = teams.get("accounts")
    targets = [teams, *(accounts.values() if isinstance(accounts, dict) else ())]
    for target in targets:
        listener = target.get("legacyWebhook") if isinstance(target, dict) else None
        if isinstance(listener, dict) and "host" not in listener:
            listener["host"] = LOOPBACK_HOST


async def _wait_for_channels(
    port: int,
    token: str,
    channels: dict[str, set[str]],
    *,
    secrets_: list[str],
    timeout: float,
) -> None:
    """Wait until every enabled account of the selected channels connects.

    Reads the Gateway's native channel status, so it works whether or not a
    NeMo Fabric client uses the Gateway's HTTP API.
    """
    if not channels:
        return
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    pending: list[dict[str, Any]] = [
        {"channel": channel, "account_id": None} for channel in channels
    ]
    answered = False
    failure: lifecycle.LifecycleError | None = None
    while (remaining := deadline - loop.time()) > 0:
        # A failed read leaves its client unusable, so each read gets its own.
        client = gateway.SessionClient(f"http://127.0.0.1:{port}", token)
        try:
            status = await client.call("channels.status", {}, timeout=remaining)
        except lifecycle.LifecycleError as error:
            # Retry a transient failure while the startup deadline remains.
            failure = error
            status = None
        finally:
            await client.close()
        if status is not None:
            answered, failure = True, None
            failed, pending = _channel_readiness(status, channels, secrets_)
            if failed:
                raise lifecycle.LifecycleError(
                    "openclaw_channel_unavailable",
                    "One or more OpenClaw channel accounts cannot connect",
                    metadata={"accounts": failed},
                )
            if not pending:
                return
        await asyncio.sleep(
            min(CHANNEL_STATUS_INTERVAL_SECONDS, max(deadline - loop.time(), 0))
        )
    if not answered:
        # Without any reply, the status itself is missing.
        raise lifecycle.LifecycleError(
            "openclaw_channel_status_unavailable",
            "OpenClaw channel status could not be read",
            retryable=True,
        ) from failure
    raise lifecycle.LifecycleError(
        "openclaw_channel_start_timeout",
        "OpenClaw channel accounts did not connect before the startup timeout",
        retryable=True,
        metadata={"accounts": pending},
    )


async def _invoke_gateway(
    client: httpx.AsyncClient,
    url: str,
    *,
    messages: list[dict[str, str]],
    temperature: float | None,
    top_p: float | None,
    max_tokens: int | None,
    user: str,
    agent_id: str = "default",
) -> tuple[str, contract.AgentUsage]:
    text, usage = await openai_chat.invoke(
        client,
        url,
        model=f"openclaw/{agent_id}",
        messages=messages,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        user=user,
    )
    return text, _gateway_usage_evidence(usage)


def _gateway_usage_evidence(
    usage: contract.AgentUsage | None,
) -> contract.AgentUsage:
    # OpenClaw 2026.9.4's public endpoint falls back from aggregate usage to
    # the last model call, and synthesizes zero counters when both are missing.
    # The response does not identify which source it used.
    observed = (
        {
            key: value
            for key, value in {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "total_tokens": usage.total_tokens,
            }.items()
            if value is not None
        }
        if usage is not None
        else {}
    )
    gaps = ["scope_unverified"]
    if not observed:
        gaps.append("missing_usage")
    elif not any(observed.values()):
        gaps.append("zero_unverified")
    return contract.AgentUsage(
        extensions={OPENCLAW_USAGE_EVIDENCE: {"observed": observed, "gaps": gaps}}
    )


async def _command_output(
    command: Path,
    *args: str,
    env: dict[str, str],
    timeout: float,
    process_group: bool = False,
    on_failure: Callable[[str], None] | None = None,
) -> str:
    """Run one OpenClaw CLI command and return its standard output.

    ``on_failure`` may raise a more specific error from a failed command's output.
    With ``process_group``, the command runs in its own process group so a
    timeout or cancellation also stops any child it started, and reaping is
    bounded even if a descendant keeps the output pipes open.
    """
    own_group = process_group and os.name != "nt"
    process = await asyncio.create_subprocess_exec(
        str(command),
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
        start_new_session=own_group,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
    except TimeoutError as error:
        await _kill_and_reap(process, process_group=process_group)
        command_context = " ".join(args)
        raise lifecycle.LifecycleError(
            "openclaw_command_timeout",
            f"OpenClaw command timed out after {timeout:g} seconds: {command_context}",
            retryable=True,
            metadata={"command": command_context, "timeout_seconds": timeout},
        ) from error
    except asyncio.CancelledError:
        await _kill_and_reap(process, process_group=process_group)
        raise
    if process.returncode != 0:
        if on_failure is not None:
            on_failure(stdout.decode(errors="replace").strip())
        stderr_detail = stderr.decode(errors="replace").strip()
        stdout_detail = stdout.decode(errors="replace").strip()
        detail = stderr_detail or stdout_detail
        raise lifecycle.LifecycleError(
            "openclaw_command_failed",
            f"OpenClaw command failed: {' '.join(args)}",
            metadata={"detail": detail[-2000:]},
        )
    return stdout.decode(errors="replace").strip()


async def _apply_skill_status(
    skill_plan: openclaw_skills.SkillPlan,
    command: Path,
    *,
    agent_id: str,
    env: dict[str, str],
    timeout: float,
    rewrite: Callable[[], None] | None = None,
) -> None:
    """Refine the skill report with ``openclaw skills list`` for the agent.

    The list applies OpenClaw's own loading and eligibility rules to the
    generated configuration. Without it, the report keeps what Fabric found.
    The list names each skill's source but not its folder, so ``openclaw
    skills info`` locates the loaded copy of each name the list leaves open
    (:func:`~nemo_fabric_adapters.openclaw.skills.names_to_locate`).
    With ``rewrite``, which writes ``skill_plan.extra_dirs`` to the generated
    configuration, a winning copy OpenClaw refuses under an explicit
    duplicate policy is replaced by the next copy and the list runs again.
    """

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    listed = False
    while (remaining := deadline - loop.time()) > 0:
        try:
            status = json.loads(
                await _command_output(
                    command,
                    "skills",
                    "list",
                    "--json",
                    "--agent",
                    agent_id,
                    env=env,
                    timeout=remaining,
                    process_group=True,
                )
            )
        except (lifecycle.LifecycleError, OSError, ValueError):
            # Without the list, a left-out extension skill that may hide a
            # configured skill can't be ruled out.
            openclaw_skills.refuse_unlisted_extension_clashes(skill_plan)
            logger.warning(
                "OpenClaw could not list its skills; the skill report shows what "
                "NeMo Fabric configured",
                exc_info=True,
            )
            return
        located = await _locate_skills(
            command,
            openclaw_skills.names_to_locate(skill_plan, status),
            agent_id=agent_id,
            env=env,
            timeout=deadline - loop.time(),
        )
        listed = True
        if not openclaw_skills.apply_status(
            skill_plan, status, located=located, fallback=rewrite is not None
        ):
            return
        assert rewrite is not None
        rewrite()
    if not listed:
        # The deadline passed before any list ran.
        openclaw_skills.refuse_unlisted_extension_clashes(skill_plan)


async def _locate_skills(
    command: Path,
    names: list[str],
    *,
    agent_id: str,
    env: dict[str, str],
    timeout: float,
) -> dict[str, openclaw_skills.LocatedCopy]:
    """Return the copy ``openclaw skills info --json`` says loads, for each name.

    A few commands run at once. A name that cannot be located is left out,
    so the report keeps what the list and Fabric's own rules say about it.
    So is a name that starts with ``-``, which the command would read as an
    option.
    """

    names = [name for name in names if not name.startswith("-")]
    limit = asyncio.Semaphore(SKILL_INFO_CONCURRENCY)

    async def locate(name: str) -> openclaw_skills.LocatedCopy | None:
        async with limit:
            try:
                return openclaw_skills.located_copy(
                    json.loads(
                        await _command_output(
                            command,
                            "skills",
                            "info",
                            name,
                            "--json",
                            "--agent",
                            agent_id,
                            env=env,
                            timeout=timeout,
                            process_group=True,
                        )
                    )
                )
            except (lifecycle.LifecycleError, OSError, ValueError):
                logger.warning(
                    "OpenClaw could not show skill %r; the skill report may not "
                    "say which copy of it loads",
                    name,
                    exc_info=True,
                )
                return None

    if not names or timeout <= 0:
        return {}
    try:
        found = await asyncio.wait_for(
            asyncio.gather(*(locate(name) for name in names)), timeout=timeout
        )
    except TimeoutError:
        logger.warning("OpenClaw did not show its skills before the deadline")
        return {}
    return {name: where for name, where in zip(names, found) if where is not None}


async def _kill_and_reap(
    process: asyncio.subprocess.Process, *, process_group: bool = False
) -> None:
    """Kill a command (and its process group when requested) and reap it."""
    if process_group and os.name != "nt":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    if not process_group:
        await process.communicate()
        return
    try:
        await asyncio.wait_for(process.communicate(), timeout=COMMAND_REAP_SECONDS)
    except TimeoutError:
        # A descendant outside the group still holds the pipes; stop waiting.
        logger.warning("OpenClaw command output pipes stayed open after kill")


async def _capture_stream(
    stream: asyncio.StreamReader | None, tail: deque[str]
) -> None:
    if stream is None:
        return
    while line := await stream.readline():
        tail.append(line.decode(errors="replace").rstrip())


async def _parent_death_prefix(
    *, timeout: float = DEFAULT_STARTUP_TIMEOUT_SECONDS
) -> list[str]:
    """Return the ``setpriv`` prefix that signals the Gateway when the adapter dies.

    The prefix is used only when ``setpriv`` can run here. ``setpriv`` applies
    the capability state it reads, so a sandbox that forbids that, such as an
    OpenShell sandbox, makes it exit before running anything, even though the
    parent-death signal itself needs no capability. Without the prefix, the
    Gateway runs as on a host without ``setpriv``.
    """
    if sys.platform != "linux":
        return []
    setpriv = shutil.which("setpriv")
    if setpriv is None:
        return []
    prefix = [setpriv, "--pdeathsig", "SIGTERM", "--"]
    try:
        probe = await asyncio.create_subprocess_exec(
            *prefix,
            sys.executable,
            "-c",
            "",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError:
        return []
    try:
        returncode = await asyncio.wait_for(probe.wait(), timeout=timeout)
    except TimeoutError:
        await _kill_and_reap(probe)
        return []
    except asyncio.CancelledError:
        await _kill_and_reap(probe)
        raise
    return prefix if returncode == 0 else []


def _gateway_command(
    command: Path,
    *,
    port: int,
    prefix: list[str],
) -> list[str]:
    return [
        *prefix,
        str(command),
        "gateway",
        "run",
        "--port",
        str(port),
        "--bind",
        "loopback",
        "--auth",
        "token",
    ]


def _gateway_endpoint(value: Any) -> str:
    if not isinstance(value, str):
        raise lifecycle.LifecycleError(
            "openclaw_invalid_service_reference",
            "OpenClaw gateway_url must be a string",
        )
    endpoint = value.rstrip("/")
    parsed = urlsplit(endpoint)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise lifecycle.LifecycleError(
            "openclaw_invalid_service_reference",
            "OpenClaw gateway_url must use HTTP(S) without credentials, a query, or a fragment",
        )
    if parsed.scheme == "http":
        try:
            address = ipaddress.ip_address(parsed.hostname)
        except ValueError:
            address = None
        if address is None or not address.is_loopback:
            raise lifecycle.LifecycleError(
                "openclaw_invalid_service_reference",
                "OpenClaw HTTP gateway_url must use a literal loopback IP address",
            )
    return endpoint


def _write_service_connection(
    path: Path,
    *,
    gateway_url: str,
    token: str,
    agent_id: str,
    skills: dict[str, Any] | None = None,
    state_dir: str | None = None,
    relay: bool = False,
) -> None:
    connection: dict[str, Any] = {
        "gateway_url": gateway_url,
        "gateway_token": token,
        "agent_id": agent_id,
        **({"native_state_dir": state_dir} if state_dir is not None else {}),
    }
    if relay:
        # Connected runtimes check that the Gateway carries Relay telemetry.
        connection["relay"] = True
    if skills:
        # The prepared Gateway's skill report, for runtimes that connect to it.
        connection["skills"] = skills
    local_interfaces.write_private_file(path, json.dumps(connection) + "\n")


def _read_service_connection(
    path: Path,
) -> tuple[str, str, str, dict[str, Any] | None]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        gateway_url = _gateway_endpoint(value["gateway_url"])
        token = value["gateway_token"]
        agent_id = value["agent_id"]
        skills = value.get("skills")
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        raise lifecycle.LifecycleError(
            "openclaw_invalid_service_context",
            "OpenClaw service connection context is invalid",
        ) from error
    if (
        not isinstance(token, str)
        or not token
        or not isinstance(agent_id, str)
        or not agent_id
        or (skills is not None and not isinstance(skills, dict))
    ):
        raise lifecycle.LifecycleError(
            "openclaw_invalid_service_context",
            "OpenClaw service connection context is invalid",
        )
    return gateway_url, token, agent_id, skills


class OpenClawRuntime:
    """One OpenClaw Gateway lifecycle or runtime-scoped connection."""

    def __init__(self) -> None:
        """Create an unstarted runtime with no OpenClaw Gateway."""
        self._client: httpx.AsyncClient | None = None
        self._config: contract.AgentConfig | None = None
        self._context: contract.RuntimeContext | None = None
        self._command: Path | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._log_tasks: list[asyncio.Task[None]] = []
        self._stderr_tail: deque[str] = deque(maxlen=50)
        self._monitor_task: asyncio.Task[None] | None = None
        self._gateway_failure: lifecycle.LifecycleError | None = None
        self._gateway_failed = asyncio.Event()
        self._stopping = False
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._state_config_path: Path | None = None
        self._port: int | None = None
        self._token: str | None = None
        self._dashboard_token_path: Path | None = None
        self._interface_directory: Path | None = None
        self._gateway_url: str | None = None
        self._agent_id = "default"
        self._shutdown_timeout = DEFAULT_SHUTDOWN_TIMEOUT_SECONDS
        self._previous_signal_handlers: dict[int, Any] = {}
        self._signal_handler: Any = None
        self._windows_job: int | None = None
        self._service_host = False
        self._native_session: sessions.NativeSession | None = None
        self._session_client: gateway.SessionClient | None = None
        self._session_deadline: float | None = None
        self._active_invoke_task: asyncio.Task | None = None
        self._command_env: dict[str, str] | None = None
        self._mcp_transports: dict[str, str] = {}
        self._mcp_warned: set[str] = set()
        self._mcp_status_failed = False
        self._skills_report: dict[str, Any] | None = None
        self._relay_plugin: openclaw_relay.RelayPlugin | None = None
        self._relay_shared = False

    async def check(self, level: str) -> dict[str, Any]:
        """Check Gateway or runtime health using native endpoints.

        Gateway readiness follows native ``/readyz``, including configured
        channels. Runtime activity covers NeMo Fabric invocations. The health-channel
        caller supplies one deadline for every native request.
        """
        result: dict[str, Any] = {
            "outcome": "unknown",
            "reason_code": "probe_error",
            "activity": "unknown",
            "source": "fabric.adapter",
            "observed_at": None,
        }
        endpoints = {
            "live": ("/healthz", "fabric.adapter.liveness"),
            "active": ("/v1/models", "fabric.adapter.interface"),
            "ready": ("/readyz", "fabric.adapter.readiness"),
        }
        if level not in endpoints:
            return {
                **result,
                "outcome": "unsupported",
                "reason_code": "unsupported_level",
            }
        if self._stopping:
            return {**result, "reason_code": "observation_changed"}
        client, gateway_url = self._client, self._gateway_url
        context, config, agent_id = self._context, self._config, self._agent_id
        service_host = self._service_host
        if client is None or client.is_closed or gateway_url is None:
            return {**result, "reason_code": "runtime_unavailable"}
        if not service_host and (context is None or config is None):
            return {**result, "reason_code": "runtime_unavailable"}
        path, source = endpoints[level]

        def unchanged() -> bool:
            return (
                not self._stopping
                and self._client is client
                and self._gateway_url == gateway_url
                and self._context is context
                and self._config is config
                and self._agent_id == agent_id
                and self._service_host == service_host
            )

        def observed(outcome: str, reason: str | None) -> dict[str, Any]:
            if not unchanged():
                return {**result, "reason_code": "observation_changed"}
            if self._process is not None and self._process.returncode is not None:
                outcome, reason = "failed", "agent_exited"
            elif (
                not service_host
                and level != "live"
                and self._gateway_failure is not None
            ):
                outcome, reason = "failed", "endpoint_unavailable"
            return {
                **result,
                "outcome": outcome,
                "reason_code": reason,
                "activity": "unknown"
                if service_host
                else "stopped"
                if reason == "agent_exited"
                else "unknown"
                if config is not None
                and _native_chat_enabled(
                    config.harness.settings if config.harness else {}
                )
                else (
                    "busy"
                    if self._active_invoke_task is not None
                    and not self._active_invoke_task.done()
                    else "idle"
                ),
                "source": source,
                "observed_at": datetime.now(timezone.utc)
                .isoformat(timespec="milliseconds")
                .replace("+00:00", "Z"),
            }

        def unobserved(reason: str = "probe_error") -> dict[str, Any]:
            if not unchanged():
                return {**result, "reason_code": "observation_changed"}
            if self._process is not None and self._process.returncode is not None:
                return observed("failed", "agent_exited")
            return {**result, "reason_code": reason}

        if self._process is not None and self._process.returncode is not None:
            return observed("failed", "agent_exited")
        if not service_host and level != "live" and self._gateway_failure is not None:
            return observed("failed", "endpoint_unavailable")

        def unique(pairs):
            value = {}
            for key, item in pairs:
                if key in value:
                    raise ValueError("duplicate Gateway health field")
                value[key] = item
            return value

        paths = [path]
        if not service_host and level == "active":
            paths = ["/startupz", "/v1/models", "/v1/chat/completions"]
        for path in paths:
            try:
                async with client.stream(
                    "GET",
                    f"{gateway_url}{path}",
                    follow_redirects=False,
                    headers={"Accept-Encoding": "identity"},
                ) as response:
                    status = response.status_code
                    if path == "/v1/chat/completions":
                        # The Chat Completions route returns 405 with Allow: POST
                        # for GET requests. A disabled route returns 404 even when
                        # the Responses API serves /v1/models.
                        if status != 405:
                            return observed("failed", "endpoint_unavailable")
                        if response.headers.get("allow", "").strip() != "POST":
                            return unobserved()
                        continue
                    if status != 200 and not (level == "ready" and status == 503):
                        return observed("failed", "endpoint_unavailable")
                    if (
                        response.headers.get("content-encoding", "identity").lower()
                        != "identity"
                    ):
                        return unobserved()
                    body = bytearray()
                    async for chunk in response.aiter_raw(chunk_size=16 * 1024 + 1):
                        body.extend(chunk)
                        if len(body) > 16 * 1024:
                            return unobserved()
                    data = json.loads(body, object_pairs_hook=unique)
            except httpx.TimeoutException:
                return unobserved("probe_timeout")
            except (httpx.HTTPError, ValueError):
                return unobserved()
            if not unchanged():
                return {**result, "reason_code": "observation_changed"}
            if not isinstance(data, dict):
                return unobserved()
            if path in {"/healthz", "/startupz"}:
                valid = data.get("ok") is True and data.get("status") == (
                    "live" if path == "/healthz" else "started"
                )
            elif path == "/v1/models":
                models = data.get("data")
                valid = (
                    data.get("object") == "list"
                    and isinstance(models, list)
                    and all(
                        isinstance(model, dict)
                        and isinstance(model.get("id"), str)
                        and bool(model["id"])
                        and model.get("object") == "model"
                        for model in models
                    )
                )
                if (
                    valid
                    and not service_host
                    and not any(
                        model["id"] == f"openclaw/{agent_id.lower()}"
                        for model in models
                    )
                ):
                    return observed("failed", "endpoint_unavailable")
            else:
                if status == 503 and data.get("ready") is False:
                    return observed("failed", "health_failed")
                valid = status == 200 and data.get("ready") is True
            if not valid:
                return unobserved()
        return observed("passed", None)

    async def start(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Write the OpenClaw configuration and start or attach to the Gateway."""
        self._stopping = False
        config: contract.AgentConfig = payload["config"]
        context = contract.RuntimeContext.from_mapping(payload["runtime_context"])
        settings = config.harness.settings if config.harness else {}
        base_dir = Path(common_utils.base_dir(payload)).resolve()
        self._session_deadline = asyncio.get_running_loop().time() + _positive_setting(
            settings, "startup_timeout_seconds", DEFAULT_STARTUP_TIMEOUT_SECONDS
        )
        service = payload.get("service")
        if service is not None and not isinstance(service, dict):
            raise lifecycle.LifecycleError(
                "openclaw_invalid_service_context",
                "OpenClaw service context must be an object",
            )
        if service is not None and "interfaces" in settings:
            raise lifecycle.LifecycleError(
                "openclaw_interfaces_require_managed_runtime",
                "OpenClaw interfaces require a managed runtime",
                metadata={"field": "harness.settings.interfaces"},
            )
        _agent_id(settings)
        dashboard_port = _dashboard_port(settings)
        if native_interfaces.enabled(settings, "terminal") and os.name != "posix":
            raise lifecycle.LifecycleError(
                "openclaw_terminal_platform_unsupported",
                "Managed OpenClaw terminal requires POSIX",
            )
        native_interfaces.public_origins(settings)
        self._service_host = service is not None and service.get("operation") in {
            "prepare",
            "attach",
        }
        common_instructions.system_instruction(
            config, adapter="OpenClaw", supported_modes={"replace"}
        )
        model = _selected_model(config)
        if service is not None and service.get("operation") == "connect":
            try:
                if openclaw_relay.enabled(context):
                    openclaw_relay.validate_provider(context)
                    if not _service_has_relay(Path(service["connection_path"])):
                        raise lifecycle.LifecycleError(
                            "openclaw_relay_service_mismatch",
                            "Relay telemetry requires an OpenClaw service prepared "
                            "with Relay telemetry",
                            metadata={"field": "telemetry.providers"},
                        )
                    # The service's Gateway writes Relay output for every runtime.
                    self._relay_shared = True
                await self._connect_service_runtime(config, context, settings, service)
                if context.state_dir:
                    connection = json.loads(
                        Path(service["connection_path"]).read_text()
                    )
                    owned_state = connection.get("native_state_dir")
                    if not isinstance(owned_state, str):
                        raise lifecycle.LifecycleError(
                            "session_resume_unsupported",
                            "Caller-owned services do not expose retained session storage",
                        )
                    if Path(owned_state).resolve() != Path(context.state_dir).resolve():
                        raise lifecycle.LifecycleError(
                            "session_incompatible",
                            "Service session storage does not match the selected namespace",
                        )
                    self._session_client = gateway.SessionClient(
                        self._gateway_url, connection["gateway_token"]
                    )
                    self._native_session = await sessions.open_session(
                        context, self._agent_id, self._session_call
                    )
                    self._client.headers["x-openclaw-session-key"] = (
                        self._native_session.key
                    )
                    self._session_deadline = None
                    return self._native_session.start_output()
                return None
            except BaseException:
                await self.stop()
                raise
        if service is not None and service.get("operation") == "attach":
            if openclaw_relay.enabled(context):
                raise lifecycle.LifecycleError(
                    "openclaw_relay_requires_managed_gateway",
                    "NeMo Fabric can't load the Relay plugin into a caller-owned "
                    "OpenClaw Gateway; use a managed runtime or prepare_service()",
                    metadata={"field": "telemetry.providers"},
                )
            if context.state_dir or context.session_ref is not None:
                raise lifecycle.LifecycleError(
                    "session_resume_unsupported",
                    "Caller-owned services do not expose retained session storage",
                )
            return await self._attach_service(config, context, settings, service)
        if context.state_dir:
            _dashboard_token_path(context, base_dir).unlink(missing_ok=True)
        child_env = common_utils.virtualenv_subprocess_env()
        child_env.update(context.environment.env)
        if model.api_key_env is not None and not child_env.get(model.api_key_env):
            raise lifecycle.LifecycleError(
                "openclaw_missing_api_key",
                f"OpenClaw API key environment variable {model.api_key_env} is not set",
            )
        # Values pass to the Gateway unchanged, so placeholders such as
        # OpenShell's resolve at its egress boundary rather than here.
        channel_config = _channel_config(settings, agent_id=_agent_id(settings))
        missing_channel_secrets = sorted(
            name
            for name in _channel_secret_env_names(channel_config)
            if not child_env.get(name)
        )
        unused_fallbacks = _unused_channel_fallbacks(
            channel_config, _channel_secret_env_names(channel_config)
        )
        if model.api_key_env in unused_fallbacks:
            # OpenClaw would read the model key as a channel credential and
            # start a default account the configuration never selected.
            raise lifecycle.LifecycleError(
                "openclaw_invalid_configuration",
                "The model API key variable is also an OpenClaw channel "
                "credential variable; use another variable name",
                metadata={"field": "models.api_key_env", "env": model.api_key_env},
            )
        for name in unused_fallbacks:
            child_env.pop(name, None)
        if missing_channel_secrets:
            raise lifecycle.LifecycleError(
                "openclaw_missing_channel_secret",
                "One or more OpenClaw channel secret environment variables are not set",
                metadata={"environment_variables": missing_channel_secrets},
            )
        command = _resolve_command(settings, base_dir)
        startup_timeout = _positive_setting(
            settings, "startup_timeout_seconds", DEFAULT_STARTUP_TIMEOUT_SECONDS
        )
        # One deadline covers every startup step, so start ends within it.
        startup_deadline = asyncio.get_running_loop().time() + startup_timeout
        self._session_deadline = startup_deadline

        def startup_remaining() -> float:
            return max(startup_deadline - asyncio.get_running_loop().time(), 0.0)

        version_output = await _command_output(
            command, "--version", env=child_env, timeout=startup_remaining()
        )
        version = _validate_openclaw_version(version_output)
        if version != "2026.9.34" and "heartbeat" in settings.get("agents", {}).get(
            "defaults", {}
        ):
            raise lifecycle.LifecycleError(
                "openclaw_unsupported_heartbeat",
                f"OpenClaw {version} retired agents.defaults.heartbeat. Run "
                "openclaw doctor --fix offline to convert an existing heartbeat "
                "monitor into a saved scheduled job, then remove "
                "harness.settings.agents.defaults.heartbeat and manage the job "
                "through OpenClaw automations.",
                metadata={"field": "harness.settings.agents.defaults.heartbeat"},
            )
        from nemo_fabric_adapters.common.provenance import record_version

        record_version(
            "openclaw",
            version,
            "adapter:openclaw_startup_version",
            participant="service",
            origin="observed",
            kind="component",
        )
        relay_plugin = (
            openclaw_relay.prepare(
                payload, config, context, base_dir=base_dir, env=child_env
            )
            if openclaw_relay.enabled(context)
            else None
        )
        # An outer OpenClaw exec can start Fabric. Only jobs started by
        # this Gateway should carry its exec marker during shutdown.
        if relay_plugin is not None and child_env.get("OPENCLAW_SHELL") == "exec":
            child_env.pop("OPENCLAW_SHELL")
        # Reading skills may run node, so keep it off the event loop. The
        # folder scans count against the startup deadline too, not only node.
        try:
            skill_plan = await asyncio.wait_for(
                asyncio.to_thread(
                    _skill_plan,
                    config,
                    context,
                    base_dir=base_dir,
                    command=command,
                    env=child_env,
                    timeout=min(
                        openclaw_skills.READER_TIMEOUT_SECONDS, startup_remaining()
                    ),
                ),
                timeout=startup_remaining(),
            )
        except TimeoutError as error:
            raise lifecycle.LifecycleError(
                "openclaw_skills_start_timeout",
                "OpenClaw skills were not read before the startup timeout",
                retryable=True,
            ) from error

        if dashboard_port is None:
            port = _select_port(settings)
        else:
            port = dashboard_port
            for candidate in (port, port + 2):
                if not _port_available(candidate):
                    raise lifecycle.LifecycleError(
                        "openclaw_interface_port_unavailable",
                        f"OpenClaw dashboard port {candidate} is already in use",
                        metadata={
                            "field": "harness.settings.interfaces.dashboard.port",
                            "port": candidate,
                        },
                    )

        # Generate a one-time use token for the OpenClaw gateway
        token = secrets.token_urlsafe(48)
        token_env = "OPENCLAW_GATEWAY_TOKEN"

        temp_dir = tempfile.TemporaryDirectory(prefix="nemo-fabric-openclaw-")
        state_dir = (
            Path(context.state_dir)
            if context.state_dir
            else Path(temp_dir.name) / "state"
        )
        state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        state_dir.chmod(0o700)
        if context.session_ref is not None and not context.state_dir:
            temp_dir.cleanup()
            raise lifecycle.LifecycleError(
                "session_storage_required", "Durable sessions require retained storage"
            )
        generated = _openclaw_config(
            config,
            context,
            base_dir=base_dir,
            port=port,
            token_env=token_env,
            dashboard=dashboard_port is not None,
            skill_plan=skill_plan,
            openclaw_version=version,
            relay_plugin=relay_plugin,
        )
        _copy_shared_config_plugin(generated.get("plugins", {}), state_dir)
        plugin_section = generated.get("plugins", {})
        if context.state_dir:
            # The agent's plugin commands write through the include.
            state_config = openclaw_plugins.state_folder(state_dir)
            plugin_section = openclaw_plugins.prepare(
                state_config,
                generated.pop("plugins", {}),
                openclaw_version=version,
                # Checked before plugins.json is written, so a conflict
                # leaves the retained settings as they were.
                check=(
                    lambda merged, record: openclaw_relay.check_effective_plugins(
                        merged, relay_plugin, record
                    )
                )
                if relay_plugin is not None
                else None,
            )
            generated["plugins"] = dict(openclaw_plugins.INCLUDE)
            config_path = state_config / openclaw_plugins.CONFIG_FILE
            self._state_config_path = config_path
        else:
            config_path = Path(temp_dir.name) / "openclaw.json"
            if relay_plugin is not None:
                openclaw_relay.check_effective_plugins(plugin_section, relay_plugin)

        def write_config() -> None:
            text = json.dumps(generated, indent=2) + "\n"
            if context.state_dir:
                local_interfaces.write_private_file(config_path, text)
            else:
                config_path.write_text(text, encoding="utf-8")
                config_path.chmod(0o600)

        write_config()
        child_env.update(
            {
                "OPENCLAW_CONFIG_PATH": str(config_path),
                "OPENCLAW_STATE_DIR": str(state_dir),
                token_env: token,
                "DO_NOT_TRACK": "1",  # opt out of tracking
            }
        )
        if not context.state_dir:
            child_env["OPENCLAW_CONFIG_READONLY"] = "1"
        self._temp_dir = temp_dir
        try:
            self._shutdown_timeout = _positive_setting(
                settings, "shutdown_timeout_seconds", DEFAULT_SHUTDOWN_TIMEOUT_SECONDS
            )
            # OpenClaw loads only the selected shipped skills, from a copy that
            # lives and is removed with this runtime.
            bundled_dir = openclaw_skills.stage_bundled(
                skill_plan, Path(temp_dir.name) / "bundled"
            )
            if bundled_dir is not None:
                child_env[openclaw_skills.BUNDLED_SKILLS_ENV] = str(bundled_dir)
            await _command_output(
                command,
                "config",
                "validate",
                "--json",
                env=child_env,
                timeout=startup_remaining(),
                on_failure=lambda output: _raise_plugin_config_issues(
                    output,
                    settings,
                    load_paths=plugin_section.get("load", {}).get("paths"),
                    relay_path=str(relay_plugin.path) if relay_plugin else None,
                ),
            )
            if skill_plan.needs_status:

                def rewrite_skills() -> None:
                    generated["skills"] = _skills_section(config, base_dir, skill_plan)
                    write_config()

                await _apply_skill_status(
                    skill_plan,
                    command,
                    agent_id=_agent_id(settings),
                    env=child_env,
                    timeout=min(SKILL_STATUS_TIMEOUT_SECONDS, startup_remaining()),
                    rewrite=rewrite_skills,
                )
            skill_plan.warn()
            if os.name == "nt":
                try:
                    self._windows_job = _windows_job.create_kill_on_close_job()
                except OSError as error:
                    raise lifecycle.LifecycleError(
                        "openclaw_process_supervision_failed",
                        "OpenClaw could not create a Windows Job Object",
                    ) from error
            gateway_command = _gateway_command(
                command,
                port=port,
                prefix=await _parent_death_prefix(timeout=startup_remaining()),
            )
            inherited_lock: tuple[int, ...] = ()
            if os.name != "nt" and "FABRIC_STATE_LOCK_FD" in child_env:
                try:
                    descriptor = int(child_env["FABRIC_STATE_LOCK_FD"])
                    if descriptor < 3:
                        raise ValueError("invalid writer lock")
                    os.fstat(descriptor)
                    inherited_lock = (descriptor,)
                except (ValueError, OSError) as error:
                    raise lifecycle.LifecycleError(
                        "session_lock_invalid", "Inherited state lock is unavailable"
                    ) from error
            self._process = await asyncio.create_subprocess_exec(
                *gateway_command,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=child_env,
                start_new_session=os.name != "nt",
                **({"pass_fds": inherited_lock} if inherited_lock else {}),
            )
            if self._windows_job is not None:
                try:
                    _windows_job.assign_process(self._windows_job, self._process.pid)
                except OSError as error:
                    raise lifecycle.LifecycleError(
                        "openclaw_process_supervision_failed",
                        "OpenClaw Gateway could not join the Windows Job Object",
                    ) from error
            self._log_tasks = [
                asyncio.create_task(
                    _capture_stream(self._process.stdout, deque(maxlen=10))
                ),
                asyncio.create_task(
                    _capture_stream(self._process.stderr, self._stderr_tail)
                ),
            ]
            self._install_signal_handlers()
            await self._wait_started(port, token, startup_remaining())
            await _check_plugins(
                port, token, _requested_plugins(settings), timeout=startup_remaining()
            )
            if relay_plugin is not None:
                relay_plugin.status = await _verify_relay(
                    port, token, timeout=startup_remaining()
                )
                self._relay_plugin = relay_plugin
            # Check the instruction hook before waiting on chat channels, so a
            # start that will fail on it does not sit through channel readiness.
            if SHARED_CONFIG_PLUGIN in plugin_section.get("entries", {}):
                await self._verify_shared_configuration(
                    port, token, _agent_id(settings), startup_remaining()
                )
            await _wait_for_channels(
                port,
                token,
                _enabled_channels(channel_config),
                secrets_=[
                    child_env[name]
                    for name in _channel_secret_env_names(channel_config)
                    if child_env.get(name)
                ],
                timeout=startup_remaining(),
            )
            if dashboard_port is not None:
                token_path = _dashboard_token_path(context, base_dir)
                local_interfaces.write_private_file(token_path, token)
                self._dashboard_token_path = token_path
            if _native_interfaces_enabled(settings):
                self._interface_directory = _dashboard_token_path(
                    context, base_dir
                ).parent
                native_interfaces.publish(
                    self._interface_directory,
                    runtime_id=context.runtime_id,
                    port=port,
                    token=token,
                    command=command,
                    workspace=str(
                        Path(context.environment.workspace or base_dir).resolve()
                    ),
                    agent_id=_agent_id(settings),
                    dashboard=dashboard_port is not None,
                    terminal=native_interfaces.enabled(settings, "terminal"),
                )
            self._client = httpx.AsyncClient(
                headers={"authorization": f"Bearer {token}"},
                http2=True,
                trust_env=False,
                timeout=httpx.Timeout(
                    connect=_positive_setting(
                        settings,
                        "connect_timeout_seconds",
                        DEFAULT_CONNECT_TIMEOUT_SECONDS,
                    ),
                    read=_read_timeout(settings),
                    write=DEFAULT_READ_TIMEOUT_SECONDS,
                    pool=DEFAULT_CONNECT_TIMEOUT_SECONDS,
                ),
            )
            self._monitor_task = asyncio.create_task(
                self._monitor_gateway(self._process, self._client, port)
            )
        except asyncio.CancelledError:
            try:
                await self.stop()
            except Exception:
                logger.error(
                    "OpenClaw cleanup failed after startup cancellation", exc_info=True
                )
            raise
        except BaseException:
            await self.stop()
            raise

        self._config = config
        self._context = context
        self._command = command
        self._command_env = child_env
        self._skills_report = skill_plan.report()
        self._mcp_transports = {
            name: server["transport"]
            for name, server in generated.get("mcp", {}).get("servers", {}).items()
        }
        self._port = port
        self._token = token
        self._gateway_url = f"http://127.0.0.1:{port}"
        self._agent_id = _agent_id(settings)
        self._session_client = gateway.SessionClient(self._gateway_url, token)
        if service is not None and service.get("operation") == "prepare":
            connection_path = Path(service["connection_path"])
            _write_service_connection(
                connection_path,
                gateway_url=self._gateway_url,
                token=token,
                agent_id=self._agent_id,
                skills=self._skills_report,
                state_dir=str(state_dir) if context.state_dir else None,
                relay=relay_plugin is not None,
            )
            return self._service_info(
                self._gateway_url,
                self._agent_id,
                openclaw_version=version,
            )
        try:
            self._native_session = await sessions.open_session(
                context, self._agent_id, self._session_call, recover_orphaned=True
            )
            if self._native_session:
                self._client.headers["x-openclaw-session-key"] = (
                    self._native_session.key
                )
                self._session_deadline = None
                return self._native_session.start_output()
        except BaseException:
            await self.stop()
            raise
        return None

    async def _session_call(
        self, method: str, params: dict[str, Any]
    ) -> dict[str, Any]:
        if self._session_client is None:
            raise lifecycle.LifecycleError(
                "session_resume_unsupported", "Native session management is unavailable"
            )
        timeout = (
            min(
                15.0,
                max(self._session_deadline - asyncio.get_running_loop().time(), 0.0),
            )
            if self._session_deadline is not None
            else 15.0
        )
        return await self._session_client.call(method, params, timeout=timeout)

    def _client_for(self, settings: dict[str, Any], token: str) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            headers={"authorization": f"Bearer {token}"},
            http2=True,
            trust_env=False,
            timeout=httpx.Timeout(
                connect=_positive_setting(
                    settings, "connect_timeout_seconds", DEFAULT_CONNECT_TIMEOUT_SECONDS
                ),
                read=_read_timeout(settings),
                write=DEFAULT_READ_TIMEOUT_SECONDS,
                pool=DEFAULT_CONNECT_TIMEOUT_SECONDS,
            ),
        )

    async def _probe_gateway(
        self,
        client: httpx.AsyncClient,
        gateway_url: str,
        agent_id: str,
    ) -> str:
        try:
            response = await client.get(f"{gateway_url}/startupz")
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise lifecycle.LifecycleError(
                "openclaw_service_unavailable",
                "OpenClaw Gateway startup check failed",
                retryable=True,
            ) from error
        try:
            response = await client.get(f"{gateway_url}/v1/models")
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            if error.response.status_code in {401, 403}:
                raise lifecycle.LifecycleError(
                    "openclaw_service_authentication_failed",
                    "OpenClaw Gateway rejected the configured token",
                ) from error
            raise lifecycle.LifecycleError(
                "openclaw_service_incompatible",
                "OpenClaw Gateway does not expose the required model inventory",
            ) from error
        except httpx.RequestError as error:
            raise lifecycle.LifecycleError(
                "openclaw_service_unavailable",
                "OpenClaw Gateway model inventory request failed",
                retryable=True,
            ) from error
        try:
            models = response.json()["data"]
            model_ids = {
                model["id"]
                for model in models
                if isinstance(model, dict) and isinstance(model.get("id"), str)
            }
        except (KeyError, TypeError, ValueError) as error:
            raise lifecycle.LifecycleError(
                "openclaw_service_incompatible",
                "OpenClaw Gateway returned an invalid model inventory",
            ) from error
        if f"openclaw/{agent_id}" not in model_ids:
            raise lifecycle.LifecycleError(
                "openclaw_agent_not_found",
                f"OpenClaw Gateway does not expose agent {agent_id!r}",
                metadata={"agent_id": agent_id},
            )
        try:
            response = await client.get(f"{gateway_url}/startupz")
            response.raise_for_status()
            version = response.json()["version"]
            if not isinstance(version, str):
                raise TypeError("version is not a string")
            validated = _validate_openclaw_version(f"OpenClaw {version}")
            from nemo_fabric_adapters.common.provenance import record_version

            record_version(
                "openclaw",
                validated,
                "service:startupz",
                participant="service",
                kind="component",
            )
            return validated
        except lifecycle.LifecycleError:
            raise
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
            raise lifecycle.LifecycleError(
                "openclaw_service_incompatible",
                "OpenClaw Gateway did not report a supported version",
            ) from error

    async def _connect_service_runtime(
        self,
        config: contract.AgentConfig,
        context: contract.RuntimeContext,
        settings: dict[str, Any],
        service: dict[str, Any],
    ) -> None:
        gateway_url, token, agent_id, skills = _read_service_connection(
            Path(service["connection_path"])
        )
        if settings.get("agent_id") is not None and agent_id != _agent_id(settings):
            raise lifecycle.LifecycleError(
                "openclaw_invalid_service_reference",
                "OpenClaw service reference agent_id conflicts with harness.settings.agent_id",
            )
        client = self._client_for(settings, token)
        try:
            await self._probe_gateway(client, gateway_url, agent_id)
        except BaseException:
            await client.aclose()
            raise
        self._client = client
        self._config = config
        self._context = context
        self._gateway_url = gateway_url
        self._agent_id = agent_id
        self._skills_report = skills

    async def _attach_service(
        self,
        config: contract.AgentConfig,
        context: contract.RuntimeContext,
        settings: dict[str, Any],
        service: dict[str, Any],
    ) -> dict[str, Any]:
        _validate_attach_config(config)
        reference = service.get("reference")
        if (
            not isinstance(reference, dict)
            or reference.get("adapter_id") != OPENCLAW_ADAPTER_ID
        ):
            raise lifecycle.LifecycleError(
                "openclaw_invalid_service_reference",
                f"OpenClaw service adapter_id must be {OPENCLAW_ADAPTER_ID}",
            )
        if reference.get("service_type") != OPENCLAW_SERVICE_TYPE:
            raise lifecycle.LifecycleError(
                "openclaw_invalid_service_reference",
                f"OpenClaw service_type must be {OPENCLAW_SERVICE_TYPE}",
            )
        connection = (
            reference.get("connection") if isinstance(reference, dict) else None
        )
        if not isinstance(connection, dict):
            raise lifecycle.LifecycleError(
                "openclaw_invalid_service_reference",
                "OpenClaw service reference is missing connection settings",
            )
        unsupported_connection = sorted(
            set(connection) - {"gateway_url", "gateway_token_env", "agent_id"}
        )
        if unsupported_connection:
            raise lifecycle.LifecycleError(
                "openclaw_invalid_service_reference",
                "OpenClaw service reference contains unsupported connection fields",
                metadata={"fields": unsupported_connection},
            )
        gateway_url = _gateway_endpoint(connection.get("gateway_url", ""))
        token_env = connection.get("gateway_token_env")
        if not isinstance(token_env, str) or not token_env:
            raise lifecycle.LifecycleError(
                "openclaw_invalid_service_reference",
                "OpenClaw service reference requires gateway_token_env",
            )
        token = context.environment.env.get(token_env) or os.environ.get(token_env)
        if not token:
            raise lifecycle.LifecycleError(
                "openclaw_missing_gateway_token",
                f"OpenClaw Gateway token environment variable {token_env} is not set",
            )
        agent_id = connection.get("agent_id", _agent_id(settings))
        if not isinstance(agent_id, str) or not agent_id:
            raise lifecycle.LifecycleError(
                "openclaw_invalid_service_reference",
                "OpenClaw service reference agent_id must be a non-empty string",
            )
        configured_agent_id = settings.get("agent_id")
        if configured_agent_id is not None and agent_id != _agent_id(settings):
            raise lifecycle.LifecycleError(
                "openclaw_invalid_service_reference",
                "OpenClaw service reference agent_id conflicts with harness.settings.agent_id",
            )
        client = self._client_for(settings, token)
        try:
            openclaw_version = await self._probe_gateway(client, gateway_url, agent_id)
            _write_service_connection(
                Path(service["connection_path"]),
                gateway_url=gateway_url,
                token=token,
                agent_id=agent_id,
            )
        except BaseException:
            await client.aclose()
            raise
        self._client = client
        self._config = config
        self._context = context
        self._gateway_url = gateway_url
        self._agent_id = agent_id
        return self._service_info(
            gateway_url,
            agent_id,
            openclaw_version=openclaw_version,
        )

    @staticmethod
    def _service_info(
        gateway_url: str,
        agent_id: str,
        *,
        openclaw_version: str | None = None,
    ) -> dict[str, Any]:
        info: dict[str, Any] = {
            "adapter_id": OPENCLAW_ADAPTER_ID,
            "service_type": OPENCLAW_SERVICE_TYPE,
            "connection": {"gateway_url": gateway_url, "agent_id": agent_id},
            "metadata": {},
        }
        if openclaw_version is not None:
            info["metadata"]["openclaw_version"] = openclaw_version
        return info

    def _record_gateway_failure(
        self,
        code: str,
        message: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if self._gateway_failure is not None:
            return
        self._gateway_failure = lifecycle.LifecycleError(
            code,
            message,
            metadata=metadata,
        )
        self._gateway_failed.set()

    def _record_gateway_exit(self, returncode: int) -> None:
        metadata: dict[str, Any] = {"exit_code": returncode}
        detail = "\n".join(self._stderr_tail)[-2000:]
        if detail:
            metadata["detail"] = detail
        self._record_gateway_failure(
            "openclaw_gateway_exited",
            f"OpenClaw Gateway exited unexpectedly with exit status {returncode}",
            metadata=metadata,
        )

    async def _monitor_gateway(
        self,
        process: asyncio.subprocess.Process,
        client: httpx.AsyncClient,
        port: int,
    ) -> None:
        process_wait = asyncio.create_task(process.wait())
        failed_health_checks = 0
        try:
            while True:
                done, _ = await asyncio.wait(
                    {process_wait}, timeout=HEALTH_CHECK_INTERVAL_SECONDS
                )
                if process_wait in done:
                    returncode = process_wait.result()
                    if not self._stopping:
                        await asyncio.sleep(0)
                        self._record_gateway_exit(returncode)
                    return
                try:
                    # Keep shutdown cancellation on the monitor task. Python
                    # 3.11 wait_for can lose cancellation as a reply completes.
                    async with asyncio.timeout(HEALTH_CHECK_TIMEOUT_SECONDS):
                        response = await client.get(f"http://127.0.0.1:{port}/startupz")
                    healthy = response.status_code == 200
                except (httpx.RequestError, TimeoutError):
                    healthy = False
                failed_health_checks = 0 if healthy else failed_health_checks + 1
                if failed_health_checks >= HEALTH_CHECK_FAILURE_THRESHOLD:
                    self._record_gateway_failure(
                        "openclaw_gateway_unhealthy",
                        "OpenClaw Gateway failed consecutive health checks",
                        metadata={"failed_health_checks": failed_health_checks},
                    )
                    return
        finally:
            if not process_wait.done():
                process_wait.cancel()
            await asyncio.gather(process_wait, return_exceptions=True)

    async def _invoke_monitored_gateway(
        self,
        client: httpx.AsyncClient,
        url: str,
        *,
        messages: list[dict[str, str]],
        temperature: float | None,
        top_p: float | None,
        max_tokens: int | None,
        user: str,
        agent_id: str,
    ) -> tuple[str, contract.AgentUsage | None]:
        if self._gateway_failure is not None:
            raise self._gateway_failure
        invoke_task = asyncio.create_task(
            _invoke_gateway(
                client,
                url,
                messages=messages,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                user=user,
                agent_id=agent_id,
            )
        )
        self._active_invoke_task = invoke_task
        failure_task = asyncio.create_task(self._gateway_failed.wait())
        try:
            await asyncio.wait(
                {invoke_task, failure_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if self._gateway_failure is not None:
                raise self._gateway_failure
            return await invoke_task
        finally:
            for task in (invoke_task, failure_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(invoke_task, failure_task, return_exceptions=True)
            if self._active_invoke_task is invoke_task:
                self._active_invoke_task = None

    def _install_signal_handlers(self) -> None:
        if os.name == "nt":
            return
        if threading.current_thread() is not threading.main_thread():
            raise lifecycle.LifecycleError(
                "openclaw_process_supervision_failed",
                "OpenClaw signal supervision requires the adapter main thread",
            )

        def handle_signal(signum: int, _frame: FrameType | None) -> None:
            self._forward_gateway_signal(signum)
            raise SystemExit(128 + signum)

        self._signal_handler = handle_signal
        for signum in (signal.SIGINT, signal.SIGTERM):
            self._previous_signal_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, handle_signal)

    def _restore_signal_handlers(self) -> None:
        if self._signal_handler is None:
            return
        for signum, previous in self._previous_signal_handlers.items():
            if signal.getsignal(signum) is self._signal_handler:
                signal.signal(signum, previous)
        self._previous_signal_handlers = {}
        self._signal_handler = None

    def _forward_gateway_signal(self, signum: int) -> None:
        process = self._process
        if process is None or process.returncode is not None:
            return
        common_utils.signal_process_group(process.pid, signum)

    async def _wait_started(self, port: int, token: str, timeout: float) -> None:
        deadline = asyncio.get_running_loop().time() + timeout
        async with httpx.AsyncClient(
            headers={"authorization": f"Bearer {token}"}, timeout=1.0, trust_env=False
        ) as client:
            while asyncio.get_running_loop().time() < deadline:
                process = self._process
                if process is None or process.returncode is not None:
                    detail = "\n".join(self._stderr_tail)
                    raise lifecycle.LifecycleError(
                        "openclaw_gateway_start_failed",
                        "OpenClaw Gateway exited before becoming ready",
                        metadata={"detail": detail[-2000:]},
                    )
                try:
                    # A request can't outlast the startup deadline.
                    response = await asyncio.wait_for(
                        client.get(f"http://127.0.0.1:{port}/startupz"),
                        timeout=deadline - asyncio.get_running_loop().time(),
                    )
                    if response.status_code == 200:
                        return
                except (httpx.RequestError, TimeoutError):
                    pass
                await asyncio.sleep(0.05)
        raise lifecycle.LifecycleError(
            "openclaw_gateway_start_timeout",
            "OpenClaw Gateway did not finish startup before the startup timeout",
            retryable=True,
        )

    async def _verify_shared_configuration(
        self, port: int, token: str, agent_id: str, timeout: float
    ) -> None:
        try:
            async with asyncio.timeout(timeout):
                async with httpx.AsyncClient(
                    headers={"authorization": f"Bearer {token}"},
                    timeout=min(timeout, 5.0),
                    trust_env=False,
                ) as client:
                    response = await client.get(
                        f"http://127.0.0.1:{port}/fabric/shared-config/health"
                    )
                    response.raise_for_status()
                    status = response.json()
                    if status == {"ready": True, "agent_id": agent_id.lower()}:
                        return
        except (httpx.HTTPError, ValueError, TimeoutError):
            pass
        raise lifecycle.LifecycleError(
            "openclaw_shared_configuration_unavailable",
            "OpenClaw shared instruction plugin or before_prompt_build hook is unavailable for the selected agent",
            metadata={"field": "instructions.system", "agent_id": agent_id},
        )

    async def invoke(
        self,
        request: contract.AgentRunRequest,
        context: contract.RuntimeContext,
    ) -> contract.AgentRunResult:
        """Run one Gateway turn and report skills and MCP availability with its result."""
        if self._stopping:
            raise lifecycle.LifecycleError(
                "host_stopping", "OpenClaw runtime cleanup is pending"
            )
        gateway_url = self._gateway_url
        if gateway_url is None and self._port is not None:
            gateway_url = f"http://127.0.0.1:{self._port}"
        if self._client is None or self._config is None or gateway_url is None:
            raise lifecycle.LifecycleError(
                "openclaw_not_started", "OpenClaw runtime is not started"
            )
        if self._process is not None and self._process.returncode is not None:
            self._record_gateway_exit(self._process.returncode)
        if self._gateway_failure is not None:
            raise self._gateway_failure
        if self._context is None or context.runtime_id != self._context.runtime_id:
            raise lifecycle.LifecycleError(
                "openclaw_runtime_mismatch",
                "OpenClaw invocation does not match the active runtime",
            )
        messages: list[dict[str, str]] = []
        instruction = (
            self._config.instructions.system if self._config.instructions else None
        )
        if instruction is not None and not _native_chat_enabled(
            self._config.harness.settings if self._config.harness else {}
        ):
            messages.append({"role": "system", "content": instruction.content})
        messages.append(
            {
                "role": "user",
                "content": common_utils.normalize_user_input(request.input),
            }
        )
        model = _selected_model(self._config)
        deadline = lifecycle.invocation_deadline(context)
        native_session = self._native_session
        turn_started = False
        turn_finished = False
        try:
            async with asyncio.timeout_at(deadline):
                if native_session:
                    ready = await native_session.begin_turn(
                        context, acknowledge_recovery=request.acknowledge_recovery
                    )
                    if not ready:
                        return contract.AgentRunResult(
                            status=contract.AgentRunStatus.FAILED,
                            output={},
                            session_id=native_session.session_id,
                            error=contract.AgentRunError(
                                code="session_recovery_required",
                                message="Inspect native and external state before explicitly continuing",
                                retryable=False,
                            ),
                        )
                    turn_started = True
                if self._relay_plugin is not None:
                    self._relay_plugin.invoked = True
                text, usage = await self._invoke_monitored_gateway(
                    self._client,
                    f"{gateway_url}/v1/chat/completions",
                    messages=messages,
                    temperature=model.temperature,
                    top_p=model.top_p,
                    max_tokens=model.max_tokens,
                    user=context.runtime_id,
                    agent_id=self._agent_id,
                )
                if native_session:
                    turn_finished = await native_session.finish_turn()
        except lifecycle.LifecycleError:
            raise
        except httpx.HTTPStatusError as error:
            return contract.AgentRunResult(
                status=contract.AgentRunStatus.FAILED,
                output={
                    **self._skills_output(),
                    **await self._mcp_output(context.runtime_id, deadline),
                    **self._relay_output(),
                },
                session_id=native_session.session_id if native_session else None,
                error=contract.AgentRunError(
                    code="openclaw_http_error",
                    message=f"OpenClaw Gateway returned HTTP status {error.response.status_code}",
                    retryable=error.response.status_code >= 500
                    or error.response.status_code == 429,
                ),
            )
        except httpx.RequestError as error:
            raise lifecycle.LifecycleError(
                "openclaw_transport_failed",
                "OpenClaw Gateway request could not be completed",
                retryable=False,
            ) from error
        except TimeoutError:
            return contract.AgentRunResult(
                status=contract.AgentRunStatus.FAILED,
                output={**self._skills_output(), **self._relay_output()},
                session_id=native_session.session_id if native_session else None,
                error=contract.AgentRunError(
                    code="timeout",
                    message="OpenClaw invocation timed out",
                    retryable=False,
                ),
            )
        except Exception as error:
            raise lifecycle.LifecycleError(
                "openclaw_invalid_response",
                "OpenClaw Gateway returned an invalid response",
            ) from error
        finally:
            if native_session and turn_started and not turn_finished:
                native_session.recovery_required = True
        recovery_error = (
            contract.AgentRunError(
                code="session_recovery_required",
                message="Native turn completion could not be confirmed. Inspect native and external state before explicitly continuing.",
                retryable=False,
            )
            if native_session and not turn_finished
            else None
        )
        return contract.AgentRunResult(
            status=contract.AgentRunStatus.FAILED
            if recovery_error
            else contract.AgentRunStatus.SUCCEEDED,
            error=recovery_error,
            output={
                "response": text,
                **self._skills_output(),
                **await self._mcp_output(context.runtime_id, deadline),
                **self._relay_output(),
            },
            session_id=self._native_session.session_id
            if self._native_session
            else None,
            usage=usage,
        )

    def _relay_output(self) -> dict[str, Any]:
        """Return the Relay output blocks for an invocation, if Relay is on."""

        if self._relay_plugin is not None:
            return openclaw_relay.output(self._relay_plugin)
        if self._relay_shared:
            # The service's Gateway owns the plugin and its output files.
            return {
                "relay_runtime": {
                    "enabled": True,
                    "emitter": openclaw_relay.EMITTER,
                    "gateway": "service",
                }
            }
        return {}

    def _skills_output(self) -> dict[str, Any]:
        """Return the ``skills`` output block computed at start."""

        report = self._skills_report
        return {"skills": copy.deepcopy(report)} if report else {}

    async def _mcp_output(self, user: str, deadline: float) -> dict[str, Any]:
        """Return the ``mcp`` output block from OpenClaw's own session tool inventory.

        OpenClaw connects MCP servers per session, skips a server that fails to
        start, and retries it on a later run. Its ``tools.effective`` Gateway
        method reports the current failures without reconnecting any server.
        """

        command, env, port = self._command, self._command_env, self._port
        if not self._mcp_transports or command is None or env is None or port is None:
            return {}
        # Leave room to reap a killed status command before the invocation deadline.
        timeout = min(
            MCP_STATUS_TIMEOUT_SECONDS,
            deadline - asyncio.get_running_loop().time() - COMMAND_REAP_SECONDS,
        )
        if timeout <= 0:
            return {}
        try:
            inventory = json.loads(
                await _command_output(
                    command,
                    "gateway",
                    "call",
                    "tools.effective",
                    "--json",
                    "--port",
                    str(port),
                    "--params",
                    json.dumps(
                        {
                            "sessionKey": self._native_session.key
                            if self._native_session
                            else _session_key(self._agent_id, user)
                        }
                    ),
                    env=env,
                    timeout=timeout,
                    process_group=True,
                )
            )
        except (lifecycle.LifecycleError, OSError, ValueError):
            if not self._mcp_status_failed:
                self._mcp_status_failed = True
                logger.warning(
                    "OpenClaw could not report MCP server availability", exc_info=True
                )
            return {}
        unavailable = _unavailable_mcp_servers(inventory, self._mcp_transports)
        mcp_availability.warn(
            "OpenClaw",
            [entry for entry in unavailable if entry["name"] not in self._mcp_warned],
        )
        self._mcp_warned.update(entry["name"] for entry in unavailable)
        block = mcp_availability.output_block(unavailable)
        return {"mcp": block} if block else {}

    async def stop(self) -> None:
        """Stop the owned Gateway and release runtime state."""
        cancellation: asyncio.CancelledError | None = None
        self._stopping = True
        if self._interface_directory is not None:
            if native_interfaces.remove(self._interface_directory):
                self._interface_directory = None
        token_path = self._dashboard_token_path
        if token_path is not None:
            try:
                token_path.unlink(missing_ok=True)
            except OSError:
                # Keep the path so a later stop can retry.
                logger.error(
                    "OpenClaw could not remove its dashboard token at %s",
                    token_path,
                    exc_info=True,
                )
            else:
                self._dashboard_token_path = None
        try:
            self._restore_signal_handlers()
        except Exception:
            logger.error(
                "OpenClaw could not restore signal handlers during cleanup",
                exc_info=True,
            )
        monitor_task, self._monitor_task = self._monitor_task, None
        try:
            if monitor_task is not None:
                if not monitor_task.done():
                    monitor_task.cancel()
                await asyncio.gather(monitor_task, return_exceptions=True)
        except asyncio.CancelledError as error:
            cancellation = cancellation or error
        except Exception:
            logger.error("OpenClaw could not stop its monitor task", exc_info=True)
        client, self._client = self._client, None
        try:
            if client is not None:
                await client.aclose()
        except asyncio.CancelledError as error:
            cancellation = cancellation or error
        except Exception:
            logger.error("OpenClaw could not close its HTTP client", exc_info=True)
        session_client, self._session_client = self._session_client, None
        try:
            if session_client is not None:
                await session_client.close()
        except asyncio.CancelledError as error:
            cancellation = cancellation or error
        process = self._process
        try:
            if process is not None and process.returncode is None:
                if os.name == "nt":
                    process.terminate()
                else:
                    common_utils.signal_process_group(process.pid, signal.SIGTERM)
                try:
                    plugin = self._relay_plugin
                    async with asyncio.timeout(self._shutdown_timeout):
                        if (
                            plugin is not None
                            and relay_artifacts.atif_enabled(plugin.plugin_config)
                            and sys.platform in {"linux", "darwin"}
                        ):
                            await _exec_cleanup.drain(process, self._shutdown_timeout)
                        else:
                            await process.wait()
                except (TimeoutError, asyncio.CancelledError) as error:
                    if isinstance(error, asyncio.CancelledError):
                        cancellation = cancellation or error
                finally:
                    if os.name == "nt":
                        if process.returncode is None:
                            process.kill()
                    else:
                        # Descendants can retain captured pipes after the leader
                        # exits. Escalate the group, but never fall back to the
                        # reaped leader's potentially reused PID.
                        common_utils.signal_process_group(
                            process.pid,
                            signal.SIGKILL,
                            fallback_to_pid=process.returncode is None,
                        )
                try:
                    # A descendant can retain these pipes even after the
                    # leader is killed. Leave time for the rest of cleanup
                    # within the host's default stop deadline.
                    await asyncio.wait_for(
                        process.wait(), timeout=min(self._shutdown_timeout, 1.0)
                    )
                except TimeoutError as error:
                    if process.returncode is None:
                        raise lifecycle.LifecycleError(
                            "cleanup_unconfirmed",
                            "OpenClaw Gateway cleanup could not be confirmed",
                        ) from error
                    logger.warning(
                        "OpenClaw Gateway cleanup timed out; descendants may "
                        "retain captured pipes"
                    )
                except asyncio.CancelledError as error:
                    cancellation = cancellation or error
        except Exception as error:
            raise lifecycle.LifecycleError(
                "cleanup_unconfirmed", "OpenClaw Gateway cleanup could not be confirmed"
            ) from error
        self._process = None
        relay_plugin, self._relay_plugin = self._relay_plugin, None
        self._relay_shared = False
        try:
            # The plugin writes ATIF while the Gateway shuts down.
            if relay_plugin is not None and process is not None:
                await openclaw_relay.check_atif_after_stop(relay_plugin)
        except asyncio.CancelledError as error:
            cancellation = cancellation or error
        except Exception:
            logger.error("OpenClaw could not check its Relay trajectory", exc_info=True)
        windows_job, self._windows_job = self._windows_job, None
        try:
            if windows_job is not None:
                _windows_job.close_job(windows_job)
        except Exception:
            logger.error(
                "OpenClaw could not close its Windows Job Object", exc_info=True
            )
        log_tasks, self._log_tasks = self._log_tasks, []
        try:
            for task in log_tasks:
                if not task.done():
                    task.cancel()
            if log_tasks:
                await asyncio.gather(*log_tasks, return_exceptions=True)
        except asyncio.CancelledError as error:
            cancellation = cancellation or error
        except Exception:
            logger.error("OpenClaw could not stop log-capture tasks", exc_info=True)
        temp_dir, self._temp_dir = self._temp_dir, None
        try:
            if temp_dir is not None:
                temp_dir.cleanup()
        except Exception:
            logger.error(
                "OpenClaw could not remove its temporary Gateway configuration",
                exc_info=True,
            )
        try:
            if self._state_config_path is not None:
                openclaw_plugins.remove_config(self._state_config_path)
                self._state_config_path = None
        except Exception:
            logger.error(
                "OpenClaw could not remove its retained Gateway configuration",
                exc_info=True,
            )
        self._native_session = None
        self._session_deadline = None
        self._config = None
        self._context = None
        self._command = None
        self._command_env = None
        self._skills_report = None
        self._mcp_transports = {}
        self._port = None
        self._token = None
        self._gateway_url = None
        self._agent_id = "default"
        self._gateway_failure = None
        self._gateway_failed.clear()
        if process is not None and process.returncode is None:
            self._process = process
        if cancellation is not None:
            raise cancellation
        if self._process is not None:
            raise lifecycle.LifecycleError(
                "openclaw_stop_failed",
                "OpenClaw Gateway is still running after process cleanup",
                metadata={"pid": self._process.pid},
            )


def main() -> None:
    lifecycle.serve(OpenClawRuntime, config_loader=contract.AgentConfig.from_mapping)


# Selected software reported by the shared lifecycle host; no dependency scan.
PROVENANCE_PACKAGES = (
    (
        "adapter",
        "nemo-fabric-adapters-openclaw",
        "nemo_fabric_adapters.openclaw.adapter",
    ),
)

if __name__ == "__main__":
    main()
