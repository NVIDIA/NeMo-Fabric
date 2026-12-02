#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run Codex through its native Python SDK and the Fabric adapter contract."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import queue
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from collections.abc import Callable
from typing import Any

import tomli_w

from openai_codex import (
    ApprovalMode,
    AsyncCodex,
    CodexConfig,
    CodexError,
    JsonRpcError,
    Sandbox,
    TransportClosedError,
    is_retryable_error,
)
from openai_codex.generated.v2_all import (
    ListMcpServerStatusResponse,
    McpAuthStatus,
    McpServerOauthLoginCompletedNotification,
    McpServerOauthLoginResponse,
    McpServerStartupState,
    McpServerStatusUpdatedNotification,
    SkillMetadata,
    SkillsConfigWriteResponse,
    SkillsExtraRootsSetResponse,
    SkillsListResponse,
    ThreadReadResponse,
)
from openai_codex.types import Personality, ReasoningEffort, TurnStatus

from nemo_fabric_adapter_contract.codec import ContractValidationError
from nemo_fabric_adapter_contract.models import AgentConfig
from nemo_fabric_adapter_contract.models import AgentModelConfig
from nemo_fabric_adapter_contract.models import AgentRunError
from nemo_fabric_adapter_contract.models import AgentRunRequest
from nemo_fabric_adapter_contract.models import AgentRunResult
from nemo_fabric_adapter_contract.models import AgentRunStatus
from nemo_fabric_adapter_contract.models import AgentUsage
from nemo_fabric_adapter_contract.models import McpAuthenticationConfig
from nemo_fabric_adapter_contract.models import McpOAuth2Config
from nemo_fabric_adapter_contract.models import McpServiceAccountConfig
from nemo_fabric_adapter_contract.models import RuntimeContext
from nemo_fabric_adapters.common import instructions as common_instructions
from nemo_fabric_adapters.common import relay_version
from nemo_fabric_adapters.common import mcp_availability
import nemo_fabric_adapters.common.relay_gateway as relay_gateway
from nemo_fabric_adapters.common.relay_http import (
    RelayHttpModelError,
    relay_http_model_config,
)
import nemo_fabric_adapters.common.relay_hooks as relay_hooks
import nemo_fabric_adapters.common.relay_artifacts as relay_artifacts
import nemo_fabric_adapters.common.utils as common_utils
from nemo_fabric_adapters.common import lifecycle


INTERRUPT_TIMEOUT_SECONDS = 5.0
MCP_STARTUP_STATUS_METHOD = "mcpServer/startupStatus/updated"
CLOCK_RESOLUTION_SECONDS = time.get_clock_info("monotonic").resolution
SANDBOXES = {
    "read-only": Sandbox.read_only,
    "workspace-write": Sandbox.workspace_write,
    "danger-full-access": Sandbox.full_access,
}
APPROVAL_MODES = {
    "auto_review": ApprovalMode.auto_review,
    "deny_all": ApprovalMode.deny_all,
}


async def _open_authorization_url(authorization_url: str) -> bool:
    """Open a Codex OAuth authorization URL in a process that cancellation can kill.

    ``webbrowser.open`` can block, and a worker thread cannot be cancelled.
    """
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        "import sys, webbrowser; sys.exit(0 if webbrowser.open(sys.argv[1]) else 1)",
        authorization_url,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=True,  # POSIX only: lets cancellation kill launcher children.
    )
    try:
        return await process.wait() == 0
    finally:
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            await process.wait()


INHERITED_ENV_NAMES = {
    "APPDATA",
    "CODEX_HOME",
    "CODEX_SQLITE_HOME",
    "COMSPEC",
    "DBUS_SESSION_BUS_ADDRESS",
    "HOME",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "LOCALAPPDATA",
    "NO_PROXY",
    "OPENAI_API_KEY",
    "PATH",
    "PATHEXT",
    "SHELL",
    "SSL_CERT_DIR",
    "SSL_CERT_FILE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "TMPDIR",
    "USERPROFILE",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_RUNTIME_DIR",
    "http_proxy",
    "https_proxy",
    "no_proxy",
}
LOGGER = logging.getLogger(__name__)
USAGE_FIELDS = {
    "input_tokens": "inputTokens",
    "cached_input_tokens": "cachedInputTokens",
    "output_tokens": "outputTokens",
    "total_tokens": "totalTokens",
}


@dataclass(frozen=True)
class CodexRelaySettings:
    """Runtime-scoped Relay state consumed by the Codex SDK adapter."""

    gateway: relay_gateway.RelayGatewayLaunch
    plugin_config: dict[str, Any]


class CodexAdapterError(Exception):
    """Expected adapter error with a stable public code."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.metadata = metadata or {}


class AdapterInputError(CodexAdapterError):
    """Invalid Fabric invocation input."""


class AdapterConfigError(CodexAdapterError):
    """Invalid Codex adapter configuration."""


class AdapterRelayError(CodexAdapterError):
    """NeMo Relay setup or lifecycle failure."""


def _mapping(value: Any, *, name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise AdapterConfigError(
            "codex_invalid_configuration", f"{name} must be a mapping"
        )
    return value


def _settings(config: AgentConfig) -> dict[str, Any]:
    return config.harness.settings if config.harness else {}


def request_prompt(request: AgentRunRequest) -> str:
    value = request.input
    if not isinstance(value, str):
        raise AdapterInputError("codex_invalid_request", "Codex input must be text")
    return value


def _mcp_transport(transport: str) -> str:
    """Return the adapter's normalized spelling of an MCP transport."""
    return transport.strip().lower().replace("_", "-")


def _native_mcp_servers(config: AgentConfig) -> dict[str, dict[str, Any]]:
    """Translate Fabric MCP servers into Codex ``mcp_servers`` configuration."""
    servers = config.mcp.servers if config.mcp else {}
    result: dict[str, dict[str, Any]] = {}
    for name, server in sorted(servers.items()):
        target = os.path.expandvars(server.url).strip()
        if not target:
            raise AdapterConfigError(
                "codex_invalid_configuration",
                f"MCP server {name} URL is required",
            )
        normalized_transport = _mcp_transport(server.transport)
        if normalized_transport == "stdio":
            result[name] = {
                "command": target,
                "args": server.args,
            }
            if env := server.env:
                result[name]["env"] = env
        elif normalized_transport in {"http", "streamable-http"}:
            result[name] = {"url": target}
        else:
            raise AdapterConfigError(
                "codex_invalid_configuration",
                f"unsupported Codex MCP transport: {server.transport}",
            )
        if headers := server.custom_headers:
            try:
                headers = common_utils.expand_http_headers(name, headers)
            except ValueError as error:
                raise AdapterConfigError(
                    "codex_invalid_configuration", str(error)
                ) from error
            result[name]["http_headers"] = headers
        if authentication := server.authentication:
            oauth = _mcp_oauth_config(name, authentication)
            if oauth.client_secret_env:
                raise AdapterConfigError(
                    "codex_invalid_configuration",
                    f"MCP server {name} authentication.client_secret_env is not supported by Codex",
                )
            if oauth.client_id:
                raise AdapterConfigError(
                    "codex_invalid_configuration",
                    f"MCP server {name} authentication.client_id is not supported by Codex",
                )
            if oauth.client_name:
                raise AdapterConfigError(
                    "codex_invalid_configuration",
                    f"MCP server {name} authentication.client_name is not supported by Codex",
                )
            if oauth.token_endpoint_auth_method:
                raise AdapterConfigError(
                    "codex_invalid_configuration",
                    f"MCP server {name} authentication.token_endpoint_auth_method is not supported by Codex",
                )
            result[name]["auth"] = "oauth"
            if oauth.scopes:
                result[name]["scopes"] = list(oauth.scopes)
    return result


def _mcp_oauth_config(name: str, value: McpAuthenticationConfig) -> McpOAuth2Config:
    if isinstance(value, McpServiceAccountConfig):
        raise AdapterConfigError(
            "codex_invalid_configuration",
            f"MCP server {name!r} service_account authentication is not supported by Codex",
        )
    return value


def _mcp_oauth_callback_url(config: AgentConfig) -> str | None:
    values = {
        oauth.redirect_uri
        for name, server in (config.mcp.servers if config.mcp else {}).items()
        if (authentication := server.authentication)
        and (oauth := _mcp_oauth_config(name, authentication)).redirect_uri
    }
    if len(values) > 1:
        raise AdapterConfigError(
            "codex_invalid_configuration",
            "Codex supports only one MCP OAuth callback URL per adapter process",
        )
    return next(iter(values)) if values else None


def _native_skill_paths(config: AgentConfig, base_dir: str) -> list[Path]:
    values = config.skills.paths if config.skills else []

    paths: list[Path] = []
    names: set[str] = set()
    config_root = Path(base_dir)
    for value in values:
        skill_path = Path(value)
        if not skill_path.is_absolute():
            skill_path = config_root / skill_path
        skill_path = skill_path.resolve()
        skill_file = skill_path / "SKILL.md"
        if not skill_path.is_dir() or not skill_file.is_file():
            raise AdapterConfigError(
                "codex_invalid_configuration",
                "NeMo Fabric skill path must be a directory containing SKILL.md: "
                f"{skill_path}",
            )
        name = skill_path.name
        if not name or name in names:
            raise AdapterConfigError(
                "codex_invalid_configuration",
                f"NeMo Fabric skill names must be unique: {name}",
            )
        names.add(name)
        paths.append(skill_path)
    return paths


async def _register_skill_roots(codex: AsyncCodex, skill_paths: list[Path]) -> None:
    if not skill_paths:
        return

    # The pinned SDK does not yet wrap the app-server's process-scoped
    # skills/extraRoots/set request. Keep the pinned-SDK compatibility seam
    # here so arbitrary Fabric skill paths become discoverable without
    # modifying the consumer workspace.
    await codex.models()
    client = getattr(codex, "_client", None)
    request = getattr(client, "request", None)
    if not callable(request):
        raise AdapterConfigError(
            "codex_invalid_configuration",
            "Codex SDK does not expose the required skill registration request",
        )
    await request(
        "skills/extraRoots/set",
        {"extraRoots": [str(path) for path in skill_paths]},
        response_model=SkillsExtraRootsSetResponse,
    )


def _explicit_skill_discovery(config: AgentConfig) -> bool:
    mode = _settings(config).get("skill_discovery", "native")
    if mode not in ("native", "explicit"):
        raise AdapterConfigError(
            "codex_invalid_configuration", "skill_discovery must be native or explicit"
        )
    if mode == "native":
        return False
    if _selected_model_config(config).api_key_env is None:
        raise AdapterConfigError(
            "codex_invalid_configuration",
            "explicit skill discovery requires models.<name>.api_key_env for a private Codex home",
        )
    if _settings(config).get("config_overrides"):
        raise AdapterConfigError(
            "codex_invalid_configuration",
            "explicit skill discovery does not support Codex config_overrides",
        )
    return True


# Both skills/list and the thread must use the same discovery controls.
_EXPLICIT_SKILL_CONFIG = {
    "skills": {"bundled": {"enabled": False}, "include_instructions": True},
    "features": {
        "plugins": False,
        "executor_capability_discovery": False,
        "skip_host_skill_discovery": False,
        "multi_agent": False,
        "multi_agent_v2": {"enabled": False},
    },
    "orchestrator": {"skills": {"enabled": False}},
}


async def _skill_inventory(
    codex: AsyncCodex, cwd: Path, allowed: frozenset[Path], *, configure: bool = False
) -> list[dict[str, str]]:
    request = getattr(getattr(codex, "_client", None), "request", None)
    if not callable(request):
        raise AdapterConfigError(
            "codex_skill_inventory_unverified",
            "The pinned Codex app-server skill inventory requests are unavailable",
        )

    async def enabled() -> list[SkillMetadata]:
        response = await request(
            "skills/list",
            {"cwds": [str(cwd)], "forceReload": True},
            response_model=SkillsListResponse,
        )
        if (
            len(response.data) != 1
            or Path(response.data[0].cwd).resolve() != cwd.resolve()
            or response.data[0].errors
        ):
            raise AdapterConfigError(
                "codex_skill_inventory_unverified",
                "Codex could not resolve a complete skill inventory for the workspace",
            )
        return [skill for skill in response.data[0].skills if skill.enabled]

    try:
        skills = await enabled()
        if configure:
            rejected = [
                skill
                for skill in skills
                if Path(skill.path.root).resolve() not in allowed
            ]
            for skill in rejected:
                await request(
                    "skills/config/write",
                    {"path": skill.path.root, "enabled": False},
                    response_model=SkillsConfigWriteResponse,
                )
            if rejected:
                skills = await enabled()
        paths = [Path(skill.path.root).resolve() for skill in skills]
    except TimeoutError:
        raise
    except (CodexError, ValueError, OSError) as error:
        raise AdapterConfigError(
            "codex_skill_inventory_unverified",
            "Codex could not configure or read the explicit skill inventory",
        ) from error
    names = [skill.name for skill in skills]
    if (
        set(paths) != allowed
        or len(paths) != len(allowed)
        or len(set(names)) != len(names)
        or any(skill.plugin_id is not None for skill in skills)
    ):
        raise AdapterConfigError(
            "codex_skill_inventory_mismatch",
            "Codex enabled skills differ from the configured paths or have ambiguous names. "
            "Check the skill paths or start a fresh runtime after changing the workspace inventory.",
        )
    return [
        {"name": skill.name, "origin": "external"}
        for skill in sorted(skills, key=lambda s: s.name)
    ]


def _mcp_oauth_servers(
    config: AgentConfig,
) -> dict[str, McpOAuth2Config]:
    result: dict[str, McpOAuth2Config] = {}
    for name, server in (config.mcp.servers if config.mcp else {}).items():
        authentication = server.authentication
        if not authentication:
            continue
        result[name] = _mcp_oauth_config(name, authentication)
    return result


def _codex_protocol_client(codex: AsyncCodex) -> Any:
    client = getattr(codex, "_client", None)
    if not callable(getattr(client, "request", None)) or not callable(
        getattr(client, "next_notification", None)
    ):
        raise AdapterConfigError(
            "codex_invalid_configuration",
            "Codex SDK does not expose the required MCP OAuth requests",
        )
    return client


def _codex_global_notifications(codex: AsyncCodex) -> queue.Queue[Any] | None:
    """Return the SDK queue of app-server notifications not scoped to a turn.

    Returns ``None`` when the SDK does not expose it; the runtime then runs
    without reporting unavailable MCP servers instead of failing to start.
    """

    sync_client = getattr(getattr(codex, "_client", None), "_sync", None)
    router = getattr(sync_client, "_router", None)
    notifications = getattr(router, "_global_notifications", None)
    if not isinstance(notifications, queue.Queue):
        print(
            "NeMo Fabric Codex: this Codex SDK does not expose MCP startup "
            "status; unavailable MCP servers are not reported",
            file=sys.stderr,
        )
        return None
    return notifications


class CodexMcpStartupStatuses:
    """Track the startup status Codex reports for each configured MCP server.

    Codex starts the configured servers itself when the thread starts and
    leaves out the tools of servers that fail, so the runtime keeps running.
    Each server's outcome arrives as an ``mcpServer/startupStatus/updated``
    notification for the thread; this keeps the latest one per server.
    """

    def __init__(
        self,
        thread_id: str,
        transports: dict[str, str],
        notifications: queue.Queue[Any],
    ) -> None:
        """Track startup statuses for this thread's configured MCP servers."""
        self._thread_id = thread_id
        self._transports = transports
        self._notifications = notifications
        self._latest: dict[str, McpServerStatusUpdatedNotification] = {}
        self._reported: set[str] = set()

    def observe(self, notification: Any) -> None:
        """Record a notification when it is a startup status for this thread."""

        payload = getattr(notification, "payload", None)
        if (
            getattr(notification, "method", None) == MCP_STARTUP_STATUS_METHOD
            and isinstance(payload, McpServerStatusUpdatedNotification)
            and payload.thread_id in {None, self._thread_id}
            and payload.name in self._transports
        ):
            self._latest[payload.name] = payload

    def _drain(self) -> None:
        # The SDK routes notifications that carry no turn to this queue and
        # nothing else consumes them between invocations.
        """Record pending startup statuses without blocking."""
        while True:
            try:
                item = self._notifications.get_nowait()
            except queue.Empty:
                return
            if isinstance(item, BaseException):
                # Leave the transport failure for the next SDK waiter.
                self._notifications.put(item)
                return
            self.observe(item)

    def unavailable(self) -> list[dict[str, str]]:
        """Return the configured servers whose latest startup attempt failed."""

        self._drain()
        entries = []
        for name, status in sorted(self._latest.items()):
            if status.status is not McpServerStartupState.failed:
                continue
            reason = (
                mcp_availability.AUTHENTICATION_REQUIRED
                if status.failure_reason is not None
                else mcp_availability.FAILED
            )
            entries.append(
                mcp_availability.unavailable_server(
                    name, self._transports[name], reason
                )
            )
        mcp_availability.warn(
            "Codex", [entry for entry in entries if entry["name"] not in self._reported]
        )
        self._reported = {entry["name"] for entry in entries}
        return entries


async def _mcp_auth_statuses(
    client: Any, *, thread_id: str, timeout: float
) -> dict[str, McpAuthStatus]:
    statuses: dict[str, McpAuthStatus] = {}
    seen_cursors: set[str] = set()
    cursor: str | None = None
    try:
        async with asyncio.timeout(timeout):
            while True:
                params: dict[str, Any] = {
                    "detail": "toolsAndAuthOnly",
                    "threadId": thread_id,
                }
                if cursor is not None:
                    params["cursor"] = cursor
                try:
                    response = await client.request(
                        "mcpServerStatus/list",
                        params,
                        response_model=ListMcpServerStatusResponse,
                    )
                except TimeoutError as error:
                    raise AdapterConfigError(
                        "codex_mcp_authentication_failed",
                        "Codex MCP status listing request timed out",
                    ) from error
                statuses.update(
                    {server.name: server.auth_status for server in response.data}
                )
                cursor = response.next_cursor
                if cursor is None:
                    return statuses
                if cursor in seen_cursors:
                    raise AdapterConfigError(
                        "codex_mcp_authentication_failed",
                        "Codex MCP status listing returned a repeated cursor",
                    )
                seen_cursors.add(cursor)
    except TimeoutError as error:
        raise AdapterConfigError(
            "codex_mcp_authentication_failed",
            "Codex MCP status listing timed out",
        ) from error


async def _login_mcp_server(
    client: Any,
    *,
    name: str,
    scopes: list[str] | None,
    thread_id: str,
    timeout: float,
    observe: Callable[[Any], None] | None = None,
) -> None:
    """Run Codex's OAuth login for one MCP server and wait for completion."""
    params: dict[str, Any] = {
        "name": name,
        "threadId": thread_id,
        "timeoutSecs": math.ceil(timeout),  # Cast to an int
    }
    if scopes:
        params["scopes"] = scopes
    try:
        async with asyncio.timeout(timeout):
            response = await client.request(
                "mcpServer/oauth/login",
                params,
                response_model=McpServerOauthLoginResponse,
            )
            opened = await _open_authorization_url(response.authorization_url)
            if not opened:
                raise AdapterConfigError(
                    "codex_mcp_authentication_failed",
                    f"Codex could not open a browser to authenticate MCP server {name!r}",
                )

            while True:
                notification = await client.next_notification()
                completed = notification.payload
                if (
                    notification.method == "mcpServer/oauthLogin/completed"
                    and isinstance(completed, McpServerOauthLoginCompletedNotification)
                    and completed.name == name
                    and completed.thread_id in {None, thread_id}
                ):
                    if completed.success:
                        return
                    raise AdapterConfigError(
                        "codex_mcp_authentication_failed",
                        f"Codex MCP OAuth login failed for server {name!r}",
                    )
                if observe is not None:
                    observe(notification)
    except TimeoutError as error:
        raise AdapterConfigError(
            "codex_mcp_authentication_failed",
            f"Codex MCP OAuth login timed out for server {name!r}",
        ) from error


async def _authenticate_mcp_servers(
    codex: AsyncCodex,
    thread: Any,
    config: AgentConfig,
    invocation_deadline: float,
    observe: Callable[[Any], None] | None = None,
) -> None:
    """Log in to every configured OAuth MCP server that needs it."""
    oauth_servers = _mcp_oauth_servers(config)
    if not oauth_servers:
        return

    client = _codex_protocol_client(codex)
    thread_id = str(thread.id)
    try:
        statuses = await _mcp_auth_statuses(
            client,
            thread_id=thread_id,
            timeout=_remaining_timeout(invocation_deadline),
        )
        for name, oauth in oauth_servers.items():
            status = statuses.get(name)
            if status in {McpAuthStatus.o_auth, McpAuthStatus.bearer_token}:
                continue
            if status is None:
                raise AdapterConfigError(
                    "codex_mcp_authentication_failed",
                    f"Codex did not report a status for MCP server {name!r}",
                )
            if status != McpAuthStatus.not_logged_in:
                raise AdapterConfigError(
                    "codex_mcp_authentication_failed",
                    f"Codex MCP server {name!r} does not support the configured OAuth login",
                )
            await _login_mcp_server(
                client,
                name=name,
                scopes=list(oauth.scopes) or None,
                thread_id=thread_id,
                timeout=min(
                    _remaining_timeout(invocation_deadline),
                    oauth.authorization_timeout_seconds,
                ),
                observe=observe,
            )
    except CodexAdapterError as error:
        # asyncio fires timers up to one clock tick early, so allow that tolerance.
        if _remaining_timeout(invocation_deadline) <= CLOCK_RESOLUTION_SECONDS:
            # Fabric's deadline, not the authentication step, ended the invocation.
            raise CodexAdapterError("timeout", "Codex invocation timed out") from error
        raise
    except (CodexError, RuntimeError, OSError) as error:
        raise AdapterConfigError(
            "codex_mcp_authentication_failed",
            "Codex MCP OAuth login could not be completed",
        ) from error


def _remaining_timeout(deadline: float) -> float:
    return max(0.0, deadline - asyncio.get_running_loop().time())


def resolve_cwd(context: RuntimeContext, base_dir: str) -> Path:
    path = Path(context.environment.workspace or base_dir)
    if not path.is_absolute():
        path = Path(base_dir) / path
    return path.resolve()


def _selected_model_config(config: AgentConfig) -> AgentModelConfig:
    model = config.models.get("default")
    if model is None and len(config.models) == 1:
        model = next(iter(config.models.values()))
    if model is None:
        raise AdapterConfigError(
            "codex_invalid_configuration",
            "Codex requires a default model or exactly one model",
        )
    return model


def selected_model(config: AgentConfig) -> str:
    model = _selected_model_config(config)
    return (
        model.model.removeprefix("openai/")
        if model.provider == "openai"
        else model.model
    )


def custom_model_provider_config(
    config: AgentConfig, context: RuntimeContext
) -> dict[str, Any]:
    model_config = _selected_model_config(config)
    provider = model_config.provider
    if provider == "openai":
        return {}
    api_key_env = model_config.api_key_env
    if api_key_env is None:
        raise AdapterConfigError(
            "codex_invalid_configuration",
            "selected model api_key_env is required for a custom "
            "Responses-compatible provider",
        )
    if not (context.environment.env.get(api_key_env) or os.environ.get(api_key_env)):
        raise AdapterConfigError(
            "codex_invalid_configuration",
            f"{api_key_env} is required for the selected model provider",
        )
    base_url = model_config.base_url
    if not base_url:
        raise AdapterConfigError(
            "codex_invalid_configuration",
            "selected model base_url is required for a custom "
            "Responses-compatible provider",
        )
    return {
        "model_providers": {
            provider: {
                "name": provider,
                "base_url": base_url.rstrip("/"),
                "env_key": api_key_env,
                "wire_api": "responses",
            }
        }
    }


def openai_model_provider_config(config: AgentConfig) -> dict[str, Any]:
    model_config = _selected_model_config(config)
    if model_config.provider != "openai":
        return {}
    base_url = model_config.base_url
    return {"openai_base_url": base_url.rstrip("/")} if base_url else {}


def sandbox(config: AgentConfig) -> Sandbox:
    value = _settings(config).get("sandbox", "read-only")
    try:
        return SANDBOXES[value]
    except (KeyError, TypeError) as error:
        raise AdapterConfigError(
            "codex_invalid_configuration",
            f"sandbox must be one of: {', '.join(sorted(SANDBOXES))}",
        ) from error


def approval_mode(config: AgentConfig) -> ApprovalMode:
    value = _settings(config).get("approval_mode", "auto_review")
    try:
        return APPROVAL_MODES[value]
    except (KeyError, TypeError) as error:
        raise AdapterConfigError(
            "codex_invalid_configuration",
            f"approval_mode must be one of: {', '.join(sorted(APPROVAL_MODES))}",
        ) from error


def _optional_string(settings: dict[str, Any], name: str) -> str | None:
    value = settings.get(name)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise AdapterConfigError(
            "codex_invalid_configuration",
            f"harness.settings.{name} must be a non-empty string",
        )
    return value


def child_environment(
    config: AgentConfig,
    context: RuntimeContext,
    base_dir: str,
    *,
    relay_gateway_url: str | None = None,
) -> dict[str, str]:
    values = dict.fromkeys(os.environ, "")
    values.update(
        {name: os.environ[name] for name in INHERITED_ENV_NAMES if name in os.environ}
    )
    telemetry_env = context.telemetry.env if context.telemetry else {}
    values.update(telemetry_env)
    model_config = _selected_model_config(config)
    api_key_env = model_config.api_key_env
    if api_key_env is not None and api_key_env in os.environ:
        values[api_key_env] = os.environ[api_key_env]
    configured = context.environment.env
    values.update(configured)
    if model_config.provider == "openai" and api_key_env is not None:
        if api_key_env in values:
            values["OPENAI_API_KEY"] = values[api_key_env]
    if model_config.provider != "openai":
        codex_home = state_dir(context, base_dir) / "custom-provider-home"
        values["CODEX_HOME"] = str(codex_home)
    # The SDK overlays this mapping on the parent environment. An empty
    # originator is still treated as an override by Codex and produces invalid
    # initialize metadata ("/<version>"). Use the official SDK client identity
    # without inheriting the identity of a parent Codex process.
    values["CODEX_INTERNAL_ORIGINATOR_OVERRIDE"] = "codex_python_sdk"
    if relay_gateway_url is not None:
        values["NEMO_RELAY_GATEWAY_URL"] = relay_gateway_url
    return values


def _artifact_root(context: RuntimeContext, base_dir: str) -> Path:
    root = context.artifacts.root
    if root:
        return Path(str(root))
    return Path(base_dir) / "artifacts" / "codex"


def state_dir(context: RuntimeContext, base_dir: str) -> Path:
    return _artifact_root(context, base_dir) / ".fabric" / "codex"


def _merge_config(target: dict[str, Any], layer: dict[str, Any]) -> None:
    for key, value in layer.items():
        existing = target.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            _merge_config(existing, value)
        else:
            target[key] = value


def _json_value(value: Any, *, name: str) -> Any:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise AdapterConfigError(
            "codex_invalid_configuration", f"{name} must be JSON-compatible"
        ) from error
    return value


def _apply_config_overrides(config: dict[str, Any], overrides: dict[str, Any]) -> None:
    for dotted_key, value in sorted(overrides.items()):
        if not isinstance(dotted_key, str):
            raise AdapterConfigError(
                "codex_invalid_configuration",
                "config_overrides keys must be strings",
            )
        parts = dotted_key.split(".")
        if any(not part for part in parts):
            raise AdapterConfigError(
                "codex_invalid_configuration",
                f"invalid Codex config override key {dotted_key!r}",
            )
        target = config
        for part in parts[:-1]:
            existing = target.setdefault(part, {})
            if not isinstance(existing, dict):
                raise AdapterConfigError(
                    "codex_invalid_configuration",
                    f"Codex config override {dotted_key!r} conflicts with {part!r}",
                )
            target = existing
        target[parts[-1]] = _json_value(value, name=f"config_overrides.{dotted_key}")


def native_codex_telemetry_config(context: RuntimeContext) -> dict[str, Any]:
    telemetry = context.telemetry
    if telemetry is None or "native" not in telemetry.metadata.get(
        "telemetry_providers", []
    ):
        return {}

    telemetry_config = telemetry.metadata.get("native_config", {})
    if not isinstance(telemetry_config, dict):
        raise AdapterConfigError(
            "codex_invalid_configuration",
            "runtime_context.telemetry.metadata.native_config must be a mapping",
        )
    for component in telemetry_config.get("components") or []:
        if (
            not isinstance(component, dict)
            or component.get("kind") != "observability"
            or not component.get("enabled", True)
        ):
            continue
        component_config = component.get("config") or {}
        opentelemetry = component_config.get("opentelemetry") or {}
        if not isinstance(opentelemetry, dict) or not opentelemetry.get("enabled"):
            continue

        otel: dict[str, Any] = {}
        resource_attributes = opentelemetry.get("resource_attributes") or {}
        environment = resource_attributes.get("deployment.environment")
        if environment is not None:
            otel["environment"] = environment

        endpoint = opentelemetry.get("endpoint")
        if endpoint:
            transport = opentelemetry.get("transport", "http_binary")
            exporters = {
                "http_binary": ("otlp-http", "binary"),
                "grpc": ("otlp-grpc", "grpc"),
                "http_json": ("otlp-http", "json"),
            }
            try:
                exporter, protocol = exporters[transport]
            except (KeyError, TypeError) as error:
                raise AdapterConfigError(
                    "codex_invalid_configuration",
                    f"unsupported Codex native OpenTelemetry transport {transport!r}",
                ) from error
            otel["trace_exporter"] = {
                exporter: {"endpoint": endpoint, "protocol": protocol}
            }
        return {"otel": otel}
    return {}


def prepare_codex_relay(
    agent_name: str,
    config: AgentConfig,
    context: RuntimeContext,
    base_dir: str,
) -> CodexRelaySettings | None:
    """Generate invocation-scoped Relay gateway configuration."""

    if context.telemetry is None or not context.telemetry.relay_enabled:
        return None
    command = os.environ.get("FABRIC_TEST_NEMO_RELAY_COMMAND", "nemo-relay")
    try:
        executable = relay_gateway.resolve_relay_command(
            Path(base_dir).resolve(), command
        )
    except FileNotFoundError as error:
        raise AdapterRelayError(
            "codex_relay_unavailable", "NeMo Relay CLI executable was not found"
        ) from error

    try:
        contract = relay_gateway.relay_cli_contract(executable)
        http_config = relay_http_model_config(_settings(config), contract)
        plugin_config = common_utils.load_relay_plugin_config(
            {
                "agent_name": agent_name,
                "base_dir": base_dir,
                "config": config.to_mapping(),
                "runtime_context": context.to_mapping(),
            }
        )
        relay_version.validate_atif_options(contract.version, plugin_config)
        config_path, plugin_config_path = common_utils.write_relay_configs(
            # Codex execution remains SDK-owned; Relay runs only as a gateway.
            relay_config=http_config,
            plugin_config=plugin_config,
        )
    except relay_version.RelayAtifOptionsUnsupported as error:
        raise AdapterRelayError(
            "codex_relay_atif_options_unsupported", str(error)
        ) from error
    except RelayHttpModelError as error:
        raise AdapterRelayError(
            "codex_relay_invalid_http_model_hosts", str(error)
        ) from error
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        raise AdapterRelayError(
            "codex_relay_configuration_failed",
            "NeMo Relay runtime configuration is unavailable",
        ) from error
    if config_path is None or plugin_config_path is None:
        raise AdapterRelayError(
            "codex_relay_configuration_failed",
            "NeMo Relay runtime configuration is unavailable",
        )

    base_url = _selected_model_config(config).base_url
    port = relay_gateway.find_available_tcp_port()
    bind = f"127.0.0.1:{port}"
    return CodexRelaySettings(
        gateway=relay_gateway.RelayGatewayLaunch(
            executable=executable,
            config_path=config_path,
            bind=bind,
            url=f"http://{bind}",
            log_path=config_path.parent / "gateway.log",
            openai_base_url=base_url.rstrip("/") if base_url else None,
        ),
        plugin_config=plugin_config,
    )


def thread_config(
    config: AgentConfig,
    context: RuntimeContext,
    relay: CodexRelaySettings | None,
) -> dict[str, Any]:
    """Build request-scoped Codex config without writing a user profile."""

    result = native_codex_telemetry_config(context)
    _merge_config(result, custom_model_provider_config(config, context))
    _merge_config(result, openai_model_provider_config(config))
    mcp_servers = _native_mcp_servers(config)
    if mcp_servers:
        result["mcp_servers"] = mcp_servers
    # Keep the pre-0.154 behavior of waiting for configured MCP servers, so
    # every startup outcome is known before a turn's result is reported.
    result["mcp_optional_startup_grace_ms"] = 0
    if callback_url := _mcp_oauth_callback_url(config):
        result["mcp_oauth_callback_url"] = callback_url
    overrides = _mapping(
        _settings(config).get("config_overrides"),
        name="harness.settings.config_overrides",
    )
    _apply_config_overrides(result, overrides)
    if _explicit_skill_discovery(config):
        result.update(
            {
                key: {**result.get(key, {}), **value}
                for key, value in _EXPLICIT_SKILL_CONFIG.items()
            }
        )
    if relay is not None:
        provider = _selected_model_config(config).provider
        transport_config = (
            {"openai_base_url": relay.gateway.url}
            if provider == "openai"
            else {
                "model_providers": {
                    provider: {
                        "base_url": relay.gateway.url,
                    }
                }
            }
        )
        _merge_config(
            result,
            {
                **transport_config,
                "features": {
                    "hooks": True,
                    # Relay disables delegated multi-agent execution because
                    # Codex encrypts delegated task content before it reaches
                    # the gateway, making those spans opaque.
                    "multi_agent_v2": {"enabled": False},
                },
                "hooks": relay_hooks.render_relay_hooks(
                    "codex", relay.gateway.executable
                )["hooks"],
                # This runtime-only request override is the SDK-native equivalent
                # of the former non-interactive CLI flag. Fabric generated and
                # vetted every hook command above.
                "bypass_hook_trust": True,
            },
        )
    return result


def sdk_config(
    config: AgentConfig,
    context: RuntimeContext,
    base_dir: str,
    relay: CodexRelaySettings | None,
) -> CodexConfig:
    codex_bin = os.environ.get("FABRIC_TEST_CODEX_BIN")
    if codex_bin:
        path = Path(codex_bin)
        if not path.is_absolute():
            path = (Path(base_dir) / path).resolve()
        codex_bin = str(path)
    return CodexConfig(
        codex_bin=codex_bin,
        cwd=str(resolve_cwd(context, base_dir)),
        env=child_environment(
            config,
            context,
            base_dir,
            relay_gateway_url=relay.gateway.url if relay is not None else None,
        ),
    )


def _personality(config: AgentConfig) -> Personality | None:
    value = _optional_string(_settings(config), "personality")
    if value is None:
        return None
    try:
        return Personality(value)
    except ValueError as error:
        raise AdapterConfigError(
            "codex_invalid_configuration", "personality is invalid"
        ) from error


def _reasoning_effort(config: AgentConfig) -> ReasoningEffort | None:
    value = _optional_string(_settings(config), "reasoning_effort")
    if value is None:
        return None
    # The SDK accepts unknown strings; only its declared members are supported.
    if value not in tuple(ReasoningEffort):
        raise AdapterConfigError(
            "codex_invalid_configuration", "reasoning_effort is invalid"
        )
    return ReasoningEffort(value)


def _output_schema(config: AgentConfig) -> dict[str, Any] | None:
    value = _settings(config).get("output_schema")
    if value is None:
        return None
    return _mapping(_json_value(value, name="output_schema"), name="output_schema")


def validate_runtime_payload(
    config: AgentConfig, context: RuntimeContext, base_dir: str
) -> str:
    """Validate runtime-owned configuration before starting SDK or Relay processes."""

    settings = _settings(config)
    _native_skill_paths(config, base_dir)
    _explicit_skill_discovery(config)
    fabric_runtime_id = context.runtime_id
    resolve_cwd(context, base_dir)
    selected_model(config)
    sandbox(config)
    approval_mode(config)
    for name in (
        "developer_instructions",
        "service_tier",
    ):
        _optional_string(settings, name)
    _personality(config)
    _reasoning_effort(config)
    _output_schema(config)
    child_environment(config, context, base_dir)
    thread_config(config, context, None)
    return fabric_runtime_id


def _json_safe(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return _json_safe(value.model_dump(mode="json", by_alias=True))
    if is_dataclass(value) and not isinstance(value, type):
        return _json_safe(asdict(value))
    if isinstance(value, Enum):
        return _json_safe(value.value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise AdapterConfigError(
        "codex_invalid_configuration", "Codex SDK result is not JSON-safe"
    )


def _failure(
    code: str,
    message: str,
    *,
    retryable: bool = False,
    **metadata: Any,
) -> dict[str, Any]:
    error: dict[str, Any] = {
        "code": code,
        "message": message,
        "retryable": retryable,
    }
    if metadata:
        error["metadata"] = metadata
    return {
        "harness": "codex",
        "adapter": "sdk",
        "mode": "codex_sdk_runtime",
        "response": None,
        "completed": False,
        "failed": True,
        "error": error,
        "events": [],
    }


def adapter_failure(error: CodexAdapterError) -> dict[str, Any]:
    return _failure(error.code, error.message, **error.metadata)


def sdk_failure(error: BaseException) -> dict[str, Any]:
    if isinstance(error, TimeoutError):
        # Only Fabric's invocation deadline is reported as `timeout`.
        return _failure("codex_timed_out", "Codex SDK request timed out")
    if isinstance(error, TransportClosedError):
        return _failure(
            "codex_connection_failed", "Codex SDK runtime connection closed"
        )
    if isinstance(error, CodexError):
        metadata = {"sdk_error": type(error).__name__}
        if isinstance(error, JsonRpcError):
            metadata["jsonrpc_code"] = error.code
        return _failure(
            "codex_sdk_failed",
            "Codex SDK request failed",
            retryable=is_retryable_error(error),
            **metadata,
        )
    if isinstance(error, OSError):
        return _failure(
            "codex_runtime_unavailable", "Codex SDK runtime could not start"
        )
    return _failure(
        "codex_turn_failed",
        str(error) or "Codex turn failed",
    )


def _normalize_usage(
    value: Any, cumulative_totals: dict[str, int]
) -> AgentUsage | None:
    """Difference thread totals, never the last model response, into invocation usage."""
    if not isinstance(value, dict):
        cumulative_totals.clear()
        return None
    cumulative = isinstance(value.get("total"), dict)
    counters = value["total"] if cumulative else value
    observed = {
        name: count
        for name, alias in USAGE_FIELDS.items()
        if isinstance((count := counters.get(name, counters.get(alias))), int)
        and not isinstance(count, bool)
        and 0 <= count <= (1 << 64) - 1
    }
    if cumulative:
        tokens = {
            name: count - cumulative_totals[name]
            for name, count in observed.items()
            if name in cumulative_totals and count >= cumulative_totals[name]
        }
    else:
        tokens = observed
    # Missing snapshots invalidate the baseline; the next snapshot only rebaselines.
    cumulative_totals.clear()
    if cumulative:
        cumulative_totals.update(observed)
    if not tokens:
        return None
    return AgentUsage(**tokens, input_tokens_include_cache=True)


def _agent_run_result(
    output: dict[str, Any], cumulative_totals: dict[str, int] | None = None
) -> AgentRunResult:
    normalized = dict(output)
    failed = bool(normalized.pop("failed", False))
    reported_error = normalized.pop("error", None)
    error = None
    if failed:
        reported = reported_error if isinstance(reported_error, dict) else {}
        metadata = reported.get("metadata")
        error = AgentRunError(
            code=str(reported.get("code") or "codex_turn_failed"),
            message=str(reported.get("message") or "Codex invocation failed"),
            retryable=bool(reported.get("retryable", False)),
            extensions=metadata if isinstance(metadata, dict) else {},
        )
    baseline = (
        dict.fromkeys(USAGE_FIELDS, 0)
        if cumulative_totals is None
        else cumulative_totals
    )
    agent_usage = _normalize_usage(normalized.get("usage"), baseline)
    return AgentRunResult(
        status=AgentRunStatus.FAILED if failed else AgentRunStatus.SUCCEEDED,
        output=normalized,
        error=error,
        usage=agent_usage,
    )


def normalize_result(
    config: AgentConfig,
    context: RuntimeContext,
    base_dir: str,
    *,
    thread_id: str,
    result: Any,
) -> dict[str, Any]:
    status = _json_safe(result.status)
    completed = (
        result.status == TurnStatus.completed and result.final_response is not None
    )
    error = None
    if not completed:
        message = (
            result.error.message
            if result.error is not None
            else "Codex invocation did not return a final response"
        )
        error = {
            "code": "codex_turn_incomplete",
            "message": message,
            "retryable": False,
            "metadata": {"status": status},
        }
    return {
        "harness": "codex",
        "adapter": "sdk",
        "mode": "codex_sdk_runtime",
        "cwd": str(resolve_cwd(context, base_dir)),
        "model": selected_model(config),
        "thread_id": thread_id,
        "turn_id": result.id,
        "turn_status": status,
        "response": result.final_response,
        "usage": _json_safe(result.usage),
        "started_at": result.started_at,
        "completed_at": result.completed_at,
        "duration_ms": result.duration_ms,
        "completed": completed,
        "failed": not completed,
        "error": error,
        "events": [_json_safe(item) for item in result.items],
        "state_dir": str(state_dir(context, base_dir)),
    }


async def _interrupt_turn(handle: Any) -> None:
    if handle is None:
        return
    try:
        async with asyncio.timeout(INTERRUPT_TIMEOUT_SECONDS):
            await handle.interrupt()
    except (TimeoutError, CodexError, RuntimeError, OSError):
        # The SDK process is closed immediately afterwards, which is the final
        # cancellation boundary if the runtime cannot acknowledge interrupt.
        pass


def _thread_options(
    config: AgentConfig,
    context: RuntimeContext,
    base_dir: str,
    relay: CodexRelaySettings | None,
) -> dict[str, Any]:
    settings = _settings(config)
    instruction = common_instructions.system_instruction(
        config,
        adapter="Codex",
        supported_modes={"replace"},
    )
    return {
        "approval_mode": approval_mode(config),
        "base_instructions": instruction.content if instruction else None,
        "config": thread_config(config, context, relay) or None,
        "cwd": str(resolve_cwd(context, base_dir)),
        "developer_instructions": _optional_string(settings, "developer_instructions"),
        "model": selected_model(config),
        "model_provider": _selected_model_config(config).provider,
        "personality": _personality(config),
        "sandbox": sandbox(config),
        "service_tier": _optional_string(settings, "service_tier"),
    }


async def _open_thread(
    codex: AsyncCodex,
    config: AgentConfig,
    context: RuntimeContext,
    base_dir: str,
    *,
    relay: CodexRelaySettings | None,
) -> Any:
    options = _thread_options(config, context, base_dir, relay)
    return await codex.thread_start(**options)


async def _invoke_thread(
    config: AgentConfig,
    context: RuntimeContext,
    base_dir: str,
    request: AgentRunRequest,
    thread: Any,
    invocation_deadline: float,
) -> tuple[dict[str, Any], bool]:
    """Run one turn and report whether the connected SDK transport remains usable."""

    handle = None
    deadline = asyncio.timeout_at(invocation_deadline)
    try:
        async with deadline:
            handle = await thread.turn(
                request_prompt(request),
                effort=_reasoning_effort(config),
                output_schema=_output_schema(config),
            )
            result = await handle.run()
            return (
                normalize_result(
                    config, context, base_dir, thread_id=thread.id, result=result
                ),
                True,
            )
    except TimeoutError as error:
        await _interrupt_turn(handle)
        if deadline.expired():
            return _failure("timeout", "Codex invocation timed out"), False
        return sdk_failure(error), False
    except CodexAdapterError:
        raise
    except (CodexError, RuntimeError, OSError) as error:
        return sdk_failure(error), False


def _relay_output(
    output: dict[str, Any],
    relay: CodexRelaySettings,
    *,
    artifacts: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    output["relay_runtime"] = {
        "enabled": True,
        "emitter": "codex-sdk/nemo-relay",
        "config_path": os.environ.get("FABRIC_RELAY_CONFIG_PATH"),
        "gateway_config_path": str(relay.gateway.config_path),
        "gateway_url": relay.gateway.url,
        "gateway_log_path": str(relay.gateway.log_path),
    }
    output["relay_artifacts"] = (
        common_utils.collect_relay_artifacts(relay.plugin_config)
        if artifacts is None
        else artifacts
    )
    return output


def _start_relay_gateway(
    context: RuntimeContext,
    base_dir: str,
    relay: CodexRelaySettings | None,
) -> subprocess.Popen[Any] | None:
    if relay is None:
        return None
    try:
        return relay_gateway.start_relay_gateway(
            launch=relay.gateway, cwd=resolve_cwd(context, base_dir)
        )
    except relay_gateway.RelayGatewayError as error:
        raise AdapterRelayError(
            "codex_relay_start_failed",
            "NeMo Relay gateway failed to start",
            metadata={"gateway_log_path": str(relay.gateway.log_path)},
        ) from error


def _cleanup_relay(
    relay: CodexRelaySettings | None,
    process: subprocess.Popen[Any] | None,
) -> AdapterRelayError | None:
    if process is None:
        return None
    try:
        relay_gateway.stop_relay_gateway(process)
    except relay_gateway.RelayGatewayError:
        return AdapterRelayError(
            "codex_relay_stop_failed",
            "NeMo Relay gateway failed to stop",
            metadata={
                "gateway_log_path": str(relay.gateway.log_path)
                if relay is not None
                else ""
            },
        )
    return None


def _as_lifecycle_error(error: CodexAdapterError) -> lifecycle.LifecycleError:
    return lifecycle.LifecycleError(
        error.code,
        error.message,
        metadata=error.metadata,
    )


def _runtime_context(payload: dict[str, Any]) -> RuntimeContext:
    try:
        return RuntimeContext.from_mapping(payload.get("runtime_context"))
    except ContractValidationError as error:
        raise lifecycle.LifecycleError(
            "codex_invalid_runtime_context",
            "Codex runtime context is invalid",
        ) from error


class CodexRuntime:
    """One Codex app-server client and thread owned by a Fabric runtime."""

    def __init__(self) -> None:
        """Create an unstarted runtime with no Codex client or thread."""
        self._config: AgentConfig | None = None
        self._context: RuntimeContext | None = None
        self._base_dir: str | None = None
        self._fabric_runtime_id: str | None = None
        self._client: AsyncCodex | None = None
        self._thread: Any = None
        self._relay: CodexRelaySettings | None = None
        self._gateway_process: subprocess.Popen[Any] | None = None
        self._private_home: tempfile.TemporaryDirectory | None = None
        self._allowed_skill_files: frozenset[Path] | None = None
        self._loaded_skills: list[dict[str, str]] | None = None
        self._mcp_authentication_checked = False
        self._mcp_statuses: CodexMcpStartupStatuses | None = None
        self._unusable = False
        self._usage_totals: dict[str, int] = dict.fromkeys(USAGE_FIELDS, 0)
        self._active_invoke_task: asyncio.Task | None = None
        self._health_task: asyncio.Task | None = None
        self._health_lock = asyncio.Lock()

    async def start(self, payload: dict[str, Any]) -> None:
        """Start the Codex app-server, open the thread and track MCP startup."""
        if self._client is not None:
            raise lifecycle.LifecycleError(
                "codex_runtime_already_started",
                "Codex runtime is already started",
            )

        try:
            agent_config = payload["config"]
            context = _runtime_context(payload)
            base_dir = common_utils.base_dir(payload)
            fabric_runtime_id = validate_runtime_payload(
                agent_config, context, base_dir
            )
            relay = prepare_codex_relay(
                common_utils.agent_name(payload), agent_config, context, base_dir
            )
            self._relay = relay
            self._gateway_process = _start_relay_gateway(context, base_dir, relay)
            client_config = sdk_config(agent_config, context, base_dir, relay)
            model_config = _selected_model_config(agent_config)
            api_key_env = model_config.api_key_env
            api_key = None
            explicit_skills = _explicit_skill_discovery(agent_config)
            skill_paths = _native_skill_paths(agent_config, base_dir)
            if model_config.provider == "openai" and api_key_env is not None:
                api_key = client_config.env.get(api_key_env)
                if not api_key:
                    raise AdapterConfigError(
                        "codex_invalid_configuration",
                        f"{api_key_env} is required for Codex API-key authentication",
                    )
            if api_key is not None or explicit_skills:
                self._private_home = tempfile.TemporaryDirectory(
                    prefix="nemo-fabric-codex-"
                )
                private_home = Path(self._private_home.name).resolve()
                if private_home.is_relative_to(
                    _artifact_root(context, base_dir).resolve()
                ):
                    raise AdapterConfigError(
                        "codex_invalid_configuration",
                        "Temporary Codex credential directory must be outside artifacts",
                    )
                client_config.env["CODEX_HOME"] = str(private_home)
                if explicit_skills:
                    client_config.env["CODEX_SQLITE_HOME"] = str(private_home)
                    with (private_home / "config.toml").open("wb") as file:
                        tomli_w.dump(_EXPLICIT_SKILL_CONFIG, file)
            elif model_config.provider != "openai":
                await asyncio.to_thread(
                    Path(client_config.env["CODEX_HOME"]).mkdir,
                    parents=True,
                    exist_ok=True,
                )
            client = AsyncCodex(config=client_config)
            self._client = client
            if api_key is not None:
                await client.login_api_key(api_key)
            await _register_skill_roots(client, skill_paths)
            allowed_skill_files = (
                frozenset((path / "SKILL.md").resolve() for path in skill_paths)
                if explicit_skills
                else None
            )
            if allowed_skill_files is not None:
                # An explicit empty inventory still needs an initialized server.
                if not skill_paths:
                    await client.models()
                await _skill_inventory(
                    client,
                    resolve_cwd(context, base_dir),
                    allowed_skill_files,
                    configure=True,
                )
            thread = await _open_thread(
                client,
                agent_config,
                context,
                base_dir,
                relay=relay,
            )
            mcp_servers = agent_config.mcp.servers if agent_config.mcp else {}
            notifications = _codex_global_notifications(client) if mcp_servers else None
            mcp_statuses = (
                CodexMcpStartupStatuses(
                    str(thread.id),
                    {
                        name: _mcp_transport(server.transport)
                        for name, server in mcp_servers.items()
                    },
                    notifications,
                )
                if notifications is not None
                else None
            )
        except CodexAdapterError as error:
            await self._cleanup_failed_start()
            raise _as_lifecycle_error(error) from error
        except (CodexError, RuntimeError, OSError) as error:
            await self._cleanup_failed_start()
            reported = sdk_failure(error)["error"]
            raise lifecycle.LifecycleError(
                reported["code"],
                reported["message"],
                retryable=reported["retryable"],
                metadata=reported.get("metadata"),
            ) from error
        except BaseException:
            await self._cleanup_failed_start()
            raise

        self._config = agent_config
        self._context = context
        self._base_dir = base_dir
        self._fabric_runtime_id = fabric_runtime_id
        self._thread = thread
        self._allowed_skill_files = allowed_skill_files
        self._mcp_statuses = mcp_statuses
        self._usage_totals = dict.fromkeys(USAGE_FIELDS, 0)

    async def check(self, level: str) -> dict[str, Any]:
        """Observe the owned app-server process and its current native thread status."""
        result = {
            "outcome": "unknown",
            "reason_code": "probe_error",
            "activity": "unknown",
            "source": "fabric.adapter",
            "observed_at": None,
        }
        sources = {
            "live": "fabric.adapter.liveness",
            "active": "fabric.adapter.interface",
            "ready": "fabric.adapter.readiness",
        }
        if level not in sources:
            return {
                **result,
                "outcome": "unsupported",
                "reason_code": "unsupported_level",
            }
        client, thread, context = self._client, self._thread, self._context
        config, runtime_id = self._config, self._fabric_runtime_id
        if client is None or thread is None or context is None or config is None:
            return {**result, "reason_code": "runtime_unavailable"}
        native = getattr(client, "_client", None)
        transport = getattr(native, "_sync", None)
        process = getattr(transport, "_proc", None)
        if process is None:
            return result
        thread_id, unusable = thread.id, self._unusable
        initialized, thread_owner = client._initialized, thread._codex

        def observed(outcome: str, reason: str | None) -> dict[str, Any]:
            if (
                self._client is not client
                or self._thread is not thread
                or self._context is not context
                or self._config is not config
                or self._fabric_runtime_id != runtime_id
                or client._client is not native
                or native._sync is not transport
                or transport._proc is not process
                or thread.id != thread_id
                or thread._codex is not thread_owner
            ):
                return {**result, "reason_code": "observation_changed"}
            if process.poll() is not None:
                outcome, reason = "failed", "agent_exited"
            elif self._unusable != unusable or client._initialized != initialized:
                return {**result, "reason_code": "observation_changed"}
            return {
                **result,
                "outcome": outcome,
                "reason_code": reason,
                "activity": "stopped"
                if reason == "agent_exited"
                else (
                    "busy"
                    if self._active_invoke_task is not None
                    and not self._active_invoke_task.done()
                    else "idle"
                ),
                "source": sources[level],
                "observed_at": datetime.now(timezone.utc)
                .isoformat(timespec="milliseconds")
                .replace("+00:00", "Z"),
            }

        if process.poll() is not None or level == "live":
            return observed("passed", None)
        if client._initialized is not True or thread._codex is not client:
            return observed("unknown", "probe_error")
        if unusable:
            return observed("failed", "endpoint_unavailable")
        # The pinned SDK waits in a worker thread without a request timeout.
        # Retain one request across caller cancellation and discard late replies.
        async with self._health_lock:
            try:
                if self._health_task is not None and not self._health_task.done():
                    await asyncio.wait({self._health_task})
                current = observed("unknown", "probe_error")
                if current["reason_code"] in {"observation_changed", "agent_exited"}:
                    return current
                task = asyncio.create_task(thread.read(include_turns=False))
                self._health_task = task
                task.add_done_callback(
                    lambda done: None if done.cancelled() else done.exception()
                )
                await asyncio.wait({task})
                if task.cancelled():
                    return observed("unknown", "probe_error")
                response = task.result()
            except Exception:
                return observed("unknown", "probe_error")
        if (
            not isinstance(response, ThreadReadResponse)
            or response.thread.id != thread_id
        ):
            return observed("unknown", "probe_error")
        status = response.thread.status.root.type
        if status == "notLoaded":
            return observed("failed", "session_closed")
        if status not in {"idle", "active", "systemError"}:
            return observed("unknown", "probe_error")
        if level == "ready" and status == "systemError":
            return observed("failed", "health_failed")
        return observed("passed", None)

    async def invoke(
        self,
        request: AgentRunRequest,
        runtime_context: RuntimeContext,
    ) -> AgentRunResult:
        invocation = asyncio.current_task()
        self._active_invoke_task = invocation
        try:
            return await self._invoke(request, runtime_context)
        finally:
            if self._active_invoke_task is invocation:
                self._active_invoke_task = None

    async def _invoke(
        self,
        request: AgentRunRequest,
        runtime_context: RuntimeContext,
    ) -> AgentRunResult:
        """Run one Codex turn and normalize its result."""
        if (
            self._config is None
            or self._context is None
            or self._base_dir is None
            or self._client is None
            or self._thread is None
            or self._fabric_runtime_id is None
        ):
            raise lifecycle.LifecycleError(
                "codex_runtime_not_started",
                "Codex runtime is not started",
            )
        config = self._config
        context = self._context
        base_dir = self._base_dir
        if runtime_context.runtime_id != self._fabric_runtime_id:
            raise lifecycle.LifecycleError(
                "codex_runtime_mismatch",
                "Codex invocation does not match the connected runtime",
            )
        self._loaded_skills = None
        if self._unusable:
            return self._run_result(
                _failure(
                    "codex_runtime_unavailable",
                    "Codex runtime cannot accept another invocation after a runtime failure",
                ),
                None,
            )

        invocation_deadline = lifecycle.invocation_deadline(runtime_context)
        try:
            request_prompt(request)
            _reasoning_effort(config)
            _output_schema(config)
            if not self._mcp_authentication_checked:
                await _authenticate_mcp_servers(
                    self._client,
                    self._thread,
                    config,
                    invocation_deadline,
                    self._mcp_statuses.observe
                    if self._mcp_statuses is not None
                    else None,
                )
                self._mcp_authentication_checked = True
            if self._allowed_skill_files is not None:
                deadline = asyncio.timeout_at(invocation_deadline)
                try:
                    async with deadline:
                        self._loaded_skills = await _skill_inventory(
                            self._client,
                            resolve_cwd(context, base_dir),
                            self._allowed_skill_files,
                        )
                except TimeoutError as error:
                    self._unusable = True
                    output = (
                        _failure("timeout", "Codex invocation timed out")
                        if deadline.expired()
                        else sdk_failure(error)
                    )
                    if self._relay is not None:
                        output = _relay_output(output, self._relay)
                    return self._run_result(output, self._usage_totals)
            relay = self._relay
            atif_before = (
                relay_artifacts.snapshot_atif_files(relay.plugin_config)
                if relay is not None
                and relay_artifacts.expects_local_atif(relay.plugin_config)
                else None
            )
            output, usable = await _invoke_thread(
                config,
                runtime_context,
                base_dir,
                request,
                self._thread,
                invocation_deadline,
            )
            if (
                output.get("completed")
                and relay is not None
                and atif_before is not None
            ):
                atif_timeout = min(
                    relay_artifacts.ATIF_FINALIZATION_TIMEOUT_SECONDS,
                    _remaining_timeout(invocation_deadline),
                )
                finalized = await relay_artifacts.wait_for_finalized_atif(
                    relay.plugin_config, atif_before, timeout_seconds=atif_timeout
                )
                if finalized is None:
                    self._unusable = True
                    failure = adapter_failure(
                        AdapterRelayError(
                            "codex_relay_atif_timeout",
                            "NeMo Relay did not finalize an ATIF artifact before the deadline",
                            metadata={"timeout_seconds": atif_timeout},
                        )
                    )
                    failure["usage"] = output.get("usage")
                    return self._run_result(
                        _relay_output(failure, relay, artifacts=[]), self._usage_totals
                    )
        except AdapterRelayError as error:
            output = adapter_failure(error)
            usable = False
        except CodexAdapterError as error:
            output = adapter_failure(error)
            usable = True

        self._unusable = not usable
        if self._relay is not None:
            output = _relay_output(output, self._relay)
        return self._run_result(output, self._usage_totals)

    def _run_result(
        self, output: dict[str, Any], cumulative_totals: dict[str, int] | None
    ) -> AgentRunResult:
        # Report the current state on every result. Absent when every
        # configured server started, so clean runs keep their shape.
        """Build the run result, adding the current MCP availability report."""
        if self._mcp_statuses is not None and (
            mcp := mcp_availability.output_block(self._mcp_statuses.unavailable())
        ):
            output = {**output, "mcp": mcp}
        if self._loaded_skills is not None:
            output = {**output, "skills": {"loaded": self._loaded_skills}}
        return _agent_run_result(output, cumulative_totals)

    async def stop(self) -> None:
        """Stop the Codex client and release runtime state."""
        client = self._client
        self._client = None
        self._config = None
        self._context = None
        self._base_dir = None
        self._thread = None
        self._fabric_runtime_id = None
        self._allowed_skill_files = None
        self._loaded_skills = None
        self._mcp_authentication_checked = False
        self._mcp_statuses = None
        self._unusable = True
        self._usage_totals.clear()

        close_error: BaseException | None = None
        try:
            if client is not None:
                await client.close()
        except BaseException as error:
            if not isinstance(error, asyncio.CancelledError):
                LOGGER.exception("Codex SDK client failed to close")
            close_error = error
        finally:
            cleanup_error = _cleanup_relay(self._relay, self._gateway_process)
            self._relay = None
            self._gateway_process = None
            if self._private_home is not None:
                self._private_home.cleanup()
                self._private_home = None

        if isinstance(close_error, asyncio.CancelledError):
            raise close_error
        if close_error is not None:
            if cleanup_error is not None:
                LOGGER.error(
                    "Codex Relay cleanup also failed during close: %s",
                    cleanup_error.code,
                )
            raise lifecycle.LifecycleError(
                "codex_sdk_stop_failed",
                "Codex SDK runtime failed to stop",
            ) from close_error
        if cleanup_error is not None:
            raise _as_lifecycle_error(cleanup_error)

    async def _cleanup_failed_start(self) -> None:
        client = self._client
        self._client = None
        if client is not None:
            try:
                await client.close()
            except Exception:
                LOGGER.exception("Codex SDK cleanup after start failure also failed")
        cleanup_error = _cleanup_relay(self._relay, self._gateway_process)
        self._relay = None
        self._gateway_process = None
        if self._private_home is not None:
            self._private_home.cleanup()
            self._private_home = None
        if cleanup_error is not None:
            LOGGER.error(
                "Codex Relay cleanup after start failure also failed: %s",
                cleanup_error.code,
            )


def main() -> None:
    """Serve the persistent local-host lifecycle protocol."""

    lifecycle.serve(CodexRuntime, config_loader=AgentConfig.from_mapping)


# Selected software reported by the shared lifecycle host; no dependency scan.
PROVENANCE_PACKAGES = (
    ("adapter", "nemo-fabric-adapters-codex", "nemo_fabric_adapters.codex.adapter"),
)
PROVENANCE_HARNESS = "codex"

PROVENANCE_PACKAGES += (("framework", "openai-codex", "openai_codex"),)

if __name__ == "__main__":
    main()
