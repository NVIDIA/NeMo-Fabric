#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hermes adapter for Fabric.

This adapter maps Fabric's normalized config into Hermes' native Python SDK
surface and invokes the installed Hermes runtime.
"""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
from functools import partial
import copy
import inspect
import logging
import os
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, redirect_stdout
from dataclasses import dataclass
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any, Protocol, TypeVar

import nemo_fabric_adapters.common.utils as common_utils
from nemo_fabric_adapter_contract.models import AgentConfig
from nemo_fabric_adapter_contract.models import AgentModelConfig
from nemo_fabric_adapter_contract.models import AgentRunError
from nemo_fabric_adapter_contract.models import AgentRunRequest
from nemo_fabric_adapter_contract.models import AgentRunResult
from nemo_fabric_adapter_contract.models import AgentRunStatus
from nemo_fabric_adapter_contract.models import RuntimeContext
from nemo_fabric_adapters.common import instructions as common_instructions
from nemo_fabric_adapters.hermes import sessions
from nemo_fabric_adapters.hermes.steering import ContextObservation
from nemo_fabric_adapters.common.relay_version import RelayAtifOptionsUnsupported
from nemo_fabric_adapters.common import lifecycle
from nemo_fabric_adapters.common import mcp_availability
from nemo_fabric_adapters.hermes import configuration
from nemo_fabric_adapters.hermes import interfaces
from nemo_fabric_adapters.hermes import plugins
from nemo_fabric_adapters.hermes import plugin_environment
from nemo_fabric_adapters.hermes import skills
from nemo_fabric_adapters.hermes import telemetry

# Default agent loop budget when FabricConfig.runtime.max_turns is unset.
# The actual internal hermes default  as of v0.21 is `sys.maxsize`
DEFAULT_MAX_ITERATIONS: int = configuration.DEFAULT_MAX_ITERATIONS
LOGGER = logging.getLogger(__name__)
T = TypeVar("T")
_INSPECT_PLUGINS_IN_TURN = ContextVar("inspect_plugins_in_turn", default=True)
hermes_mcp_server_config = configuration.hermes_mcp_server_config


def main() -> None:
    """Serve the persistent local-host lifecycle protocol."""

    lifecycle.serve(HermesRuntime, config_loader=AgentConfig.from_mapping)


# How long to wait for MCP servers to reconnect and list their tools after an
# interactive sign-in.
MCP_RECONNECT_WAIT_SECONDS = 60.0
MCP_RECONNECT_POLL_SECONDS = 0.25


class _ProbeMcpServer(Protocol):
    def __call__(
        self, name: str, config: dict[str, Any], *, connect_timeout: float
    ) -> list[tuple[str, str]]: ...


class _RefreshAgentMcpTools(Protocol):
    def __call__(self, agent: Any, *, quiet_mode: bool) -> set[str]: ...


@dataclass(frozen=True)
class _HermesMcpOAuthApi:
    server_ready: Callable[[str], bool] | None
    discover_mcp_tools: Callable[[], list[str]]
    force_interactive_oauth: Callable[[], AbstractContextManager[None]]
    get_mcp_status: Callable[[], list[dict[str, Any]]]
    login_connect_timeout: Callable[[dict[str, Any]], float] | None
    probe_server: _ProbeMcpServer | None
    reconnect_server: Callable[[str], bool] | None
    refresh_agent_mcp_tools: _RefreshAgentMcpTools


def _hermes_mcp_oauth_api() -> _HermesMcpOAuthApi:
    """Resolve the Hermes MCP functions used for interactive OAuth sign-in.

    Hermes moved these out of ``tools.mcp_tool`` into separate modules; the
    older layout is still accepted. ``probe_server`` is ``None`` on Hermes
    versions without the interactive login probe, which then fall back to an
    interactive discovery pass.
    """

    from tools.mcp_oauth import force_interactive_oauth

    try:
        from tools.mcp_tool_discovery import discover_mcp_tools
        from tools.mcp_tool_discovery import get_mcp_status
    except ModuleNotFoundError as error:
        if error.name != "tools.mcp_tool_discovery":
            raise
        from tools.mcp_tool import discover_mcp_tools
        from tools.mcp_tool import get_mcp_status
    try:
        from tools.mcp_tool_agent import refresh_agent_mcp_tools
    except ModuleNotFoundError as error:
        if error.name != "tools.mcp_tool_agent":
            raise
        from tools.mcp_tool import refresh_agent_mcp_tools
    try:
        # Hermes's own ``hermes mcp login`` and dashboard sign-in use these.
        from hermes_cli.mcp_config import _probe_single_server as probe_server
        from tools.mcp_oauth import login_connect_timeout
        from tools.mcp_tool_loop import reconnect_mcp_server as reconnect_server
    except ImportError:
        probe_server = login_connect_timeout = reconnect_server = None
    return _HermesMcpOAuthApi(
        server_ready=_hermes_server_ready_check(),
        discover_mcp_tools=discover_mcp_tools,
        force_interactive_oauth=force_interactive_oauth,
        get_mcp_status=get_mcp_status,
        login_connect_timeout=login_connect_timeout,
        probe_server=probe_server,
        reconnect_server=reconnect_server,
        refresh_agent_mcp_tools=refresh_agent_mcp_tools,
    )


def _hermes_server_ready_check() -> Callable[[str], bool] | None:
    """Return a check for whether Hermes finished connecting a server and listing its tools.

    Hermes reports a server as connected before it lists the server's tools, and
    sets the server's ``_ready`` event only after tool discovery completes. This
    reads that event through the same registry Hermes's ``reconnect_mcp_server``
    uses. Returns ``None`` when this Hermes does not expose it.
    """

    try:
        import tools.mcp_tool as core
        from tools.mcp_tool_scope import _resolve_server_key
    except ImportError:
        return None
    if not all(hasattr(core, name) for name in ("_lock", "_servers")):
        return None

    def server_ready(name: str) -> bool:
        with core._lock:
            server = core._servers.get(_resolve_server_key(name))
        ready = getattr(server, "_ready", None)
        return (
            server is not None
            and getattr(server, "session", None) is not None
            and ready is not None
            and ready.is_set()
        )

    return server_ready


class HermesRuntime:
    """SDK and native Hermes execution owned by one Fabric runtime."""

    def __init__(self) -> None:
        """Create an unstarted runtime with no Hermes agent."""
        self._started = False
        self._sdk_enabled = True
        self._owns_mcp = False
        self._stopping = False
        self._turn_control_lock = threading.Lock()
        self._control_invocation_id: str | None = None
        self._steer_observations: dict[str, ContextObservation] = {}
        self._steer_observation_invocation_id: str | None = None
        self._cancelled_invocation_id: str | None = None
        self._health_lock = asyncio.Lock()
        self._health_task: asyncio.Task[Any] | None = None
        self._agent_config: AgentConfig | None = None
        self._runtime_id: str | None = None
        self._settings: dict[str, Any] = {}
        self._model_config: AgentModelConfig | None = None
        self._previous_model_alias: tuple[str, str | None] | None = None
        self._previous_messaging_environment: dict[str, str] | None = None
        self._hermes_home: Path | None = None
        self._hermes_config_path: Path | None = None
        self._hermes_config: dict[str, Any] = {}
        self._enabled_toolsets: list[str] | None = None
        self._mcp_authentication_checked = False
        self._mcp_unavailable: list[dict[str, str]] = []
        self._skills_report: dict[str, Any] | None = None
        # The staged bundled-skill folder, and HERMES_BUNDLED_SKILLS before
        # this runtime set it (None when unset); see _stage_bundled_skills.
        self._bundled_stage: Path | None = None
        self._bundled_env: str | None = None
        self._conversation_history: list[dict[str, Any]] | None = None
        self._native_session: sessions.NativeSession | None = None
        self._session_db: Any = None
        self._agent: Any = None
        self._relay_plugin_config: dict[str, Any] | None = None
        self._relay_plugin_config_path: Path | None = None
        self._active_invoke_task: asyncio.Task[tuple[dict[str, Any], str]] | None = None
        self._preparation_cancel_notify: Callable[[], None] | None = None
        self._preparation_cancellation: threading.Event | None = None
        self._preparation_cancel_wait: asyncio.Event | None = None
        self._interfaces = interfaces.InterfaceChildren()
        self._mounted_plugin_links: list[Path] = []
        self._runtime_context: RuntimeContext | None = None
        self._plugin_monitor: plugin_environment.PluginMonitor | None = None
        self._restore_plugin_guard: Any = None
        self._restore_plugin_diagnostics: Any = None
        self._plugin_validation_error: lifecycle.LifecycleError | None = None

    async def start(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Apply shared configuration and start the selected SDK/native backends.

        SDK execution remains enabled by default. A native-only runtime skips
        SDK agent, database, and MCP initialization; failed startup cleans up
        any resources already created.
        """
        if self._started:
            raise lifecycle.LifecycleError(
                "hermes_runtime_already_started",
                "Hermes runtime is already started",
            )

        self._stopping = False
        # Count SDK preparation toward the health deadline of enabled interfaces.
        started_at = asyncio.get_running_loop().time()
        try:
            agent_config = payload.get("config")
            if not isinstance(agent_config, AgentConfig):
                raise lifecycle.LifecycleError(
                    "hermes_invalid_config",
                    "Hermes requires a validated AgentConfig",
                )
            common_instructions.system_instruction(
                agent_config,
                adapter="Hermes",
                supported_modes={"replace"},
            )
            runtime_context = RuntimeContext.from_mapping(
                payload.get("runtime_context")
            )
            telemetry.validate_hermes_telemetry_provider(runtime_context)
            relay_release = (
                telemetry.validate_hermes_relay_compatibility()
                if runtime_context.telemetry and runtime_context.telemetry.relay_enabled
                else None
            )
            relay_enabled = relay_release is not None
            relay_plugin_config = None
            if relay_release is not None:
                try:
                    relay_plugin_config = telemetry.load_hermes_relay_plugin_config(
                        relay_release
                    )
                except RelayAtifOptionsUnsupported as error:
                    raise lifecycle.LifecycleError(
                        "hermes_relay_atif_options_unsupported", str(error)
                    ) from error
            self._agent_config = agent_config
            self._runtime_context = runtime_context
            self._settings = configuration._settings(agent_config)
            interface_ports = interfaces.interface_ports(self._settings)
            messaging_platforms = configuration.messaging_platforms(self._settings)
            # Imports in the embedded SDK can load profile dotenv. The gateway
            # must inherit the caller's environment before Hermes reads that state.
            gateway_environment = dict(os.environ) if messaging_platforms else None
            if gateway_environment is not None:
                self._previous_messaging_environment = {
                    name: value
                    for name, value in gateway_environment.items()
                    if name.startswith(configuration.MESSAGING_ENV_PREFIXES)
                }
                configuration.validate_messaging(
                    self._settings, messaging_platforms, gateway_environment
                )
            native_backends = set(interface_ports)
            if messaging_platforms and "api" not in native_backends:
                native_backends.add("gateway")
            self._sdk_enabled = self._settings.get("sdk", {}).get("enabled", True)
            if runtime_context.session_ref is not None and not self._sdk_enabled:
                raise lifecycle.LifecycleError(
                    "session_resume_unsupported",
                    "SessionRef resume requires the Hermes SDK backend",
                )
            if not self._sdk_enabled and not native_backends:
                raise lifecycle.LifecycleError(
                    "hermes_no_execution_path",
                    "Enable the Hermes SDK, a native interface, or a messaging channel",
                )
            model_config = configuration._selected_model(agent_config)
            self._model_config = model_config
            api_key_env = configuration._api_key_env(model_config)
            if messaging_platforms and api_key_env == "HERMES_CONFIG_BACKEND":
                raise lifecycle.LifecycleError(
                    "hermes_invalid_model_key_env",
                    "HERMES_CONFIG_BACKEND is reserved for Hermes configuration",
                )
            native_key_env = configuration.native_model_key_env(
                model_config, messaging_enabled=gateway_environment is not None
            )
            self._runtime_id = runtime_context.runtime_id
            self._hermes_home = _hermes_home(
                runtime_context, common_utils.base_dir(payload)
            )
            self._hermes_home.mkdir(parents=True, exist_ok=True)
            os.environ["HOME"] = str(self._hermes_home)
            os.environ["HERMES_HOME"] = str(self._hermes_home)
            retained = plugins.merge_native_section(self._hermes_home, self._settings)
            plugins.validate_persistence(
                agent_config,
                runtime_context,
                [
                    *(name for _, name in plugins.enabled_ids(self._settings)),
                    *plugins.effective_enabled(retained),
                ],
            )
            # An abruptly ended runtime can leave credentials and attachment
            # records in a kept Hermes home.
            token_path = self._hermes_home / "interfaces" / "api.token"
            try:
                for name in ("tui.json", "tui.token", "api.token", "agent-config.json"):
                    token_path.with_name(name).unlink(missing_ok=True)
            except OSError as error:
                raise lifecycle.LifecycleError(
                    "hermes_interface_cleanup_failed",
                    "Hermes interface files could not be removed",
                ) from error
            if native_backends:
                # Refuse before Hermes's setup, whose MCP discovery can take
                # minutes and outlast the caller's start deadline.
                interfaces.require_supported_platform()
            if gateway_environment is not None:
                gateway_key = gateway_environment.get(api_key_env)
                if not gateway_key:
                    raise RuntimeError(
                        f"{api_key_env} is required in the Hermes messaging runtime environment"
                    )
                gateway_environment = configuration.messaging_child_environment(
                    gateway_environment,
                    messaging_platforms,
                    self._hermes_home,
                    self._settings,
                    agent_config,
                )
                gateway_environment[native_key_env] = gateway_key
                if api_key_env != native_key_env:
                    self._previous_model_alias = (
                        native_key_env,
                        os.environ.get(native_key_env),
                    )
                    os.environ[native_key_env] = gateway_key
            native_environments = (
                (os.environ, gateway_environment)
                if gateway_environment is not None
                else (os.environ,)
            )
            for native_environment in native_environments:
                native_environment.setdefault("HERMES_YOLO_MODE", "1")
                native_environment.setdefault("HERMES_ACCEPT_HOOKS", "1")
                native_environment["HERMES_SESSION_SOURCE"] = "fabric"
                native_environment["TERMINAL_ENV"] = "local"
                native_environment.setdefault(
                    "TERMINAL_TIMEOUT", str(self._settings.get("terminal_timeout", 60))
                )

            # Check skills.directories and the bundled-skill names where the
            # task's folders are mounted, before anything starts.
            skill_plan = skills.plan_skills(
                agent_config,
                base_dir=common_utils.base_dir(payload),
                hermes_home=self._hermes_home,
            )
            # Finish the manifest update of an earlier start that removed a
            # copy and then failed, before anything reads the manifest.
            try:
                await _run_to_completion(
                    skills.finish_pending_removals, self._hermes_home
                )
            except OSError as error:
                record = self._hermes_home / "skills" / skills.PENDING_MANIFEST
                raise lifecycle.LifecycleError(
                    "hermes_skill_invalid",
                    "The Hermes home's bundled manifest could not be updated for "
                    "a copy removed at an earlier start",
                    metadata={
                        "field": "skills.bundled",
                        "reason": "excluded_bundled_skill_not_removed",
                        "paths": [str(record)],
                    },
                ) from error
            # A kept home can hold Hermes's earlier copy of a left-out bundled
            # skill; a changed one fails start here.
            skill_plan.stale_copies = await asyncio.to_thread(
                skills.excluded_copies, skill_plan, self._hermes_home
            )

            # Check plugins.external before anything starts; link them into the
            # home before any Hermes discovery reads it.
            mounted_plugins = plugins.plan_mounted(
                self._settings, common_utils.base_dir(payload)
            )
            # Owned before staging, so stop removes them after a cancelled start.
            self._mounted_plugin_links = []
            await _run_to_completion(
                plugins.stage_mounted,
                mounted_plugins,
                self._hermes_home,
                self._mounted_plugin_links,
            )

            if relay_plugin_config is not None:
                relay_payload = {**payload, "config": agent_config.to_mapping()}
                self._relay_plugin_config_path = (
                    telemetry.write_hermes_relay_plugin_config(
                        relay_plugin_config, relay_payload
                    )
                )
                self._relay_plugin_config = relay_plugin_config
                for native_environment in native_environments:
                    for name in telemetry.HERMES_RELAY_ENV_NAMES:
                        native_environment.pop(name, None)
                    native_environment["HERMES_NEMO_RELAY_PLUGINS_TOML"] = str(
                        self._relay_plugin_config_path
                    )

            (
                self._hermes_config_path,
                self._hermes_config,
            ) = configuration.write_hermes_config(
                agent_config,
                self._hermes_home,
                # Workspace belongs to the per-runtime context, not AgentConfig.
                workspace=str(runtime_context.environment.workspace or "."),
                relay_enabled=relay_enabled,
                interfaces=native_backends,
                skill_plan=skill_plan,
            )
            # Resolve host dependencies before Hermes boot can select an environment.
            self._restore_plugin_diagnostics = plugins.sanitize_native_diagnostics()
            package_prep_started = asyncio.get_running_loop().time()
            await _run_to_completion(
                partial(plugin_environment.prepare, relay_enabled=relay_enabled),
                self._hermes_home,
            )
            # Managed package preparation has a separate allowance from interface readiness.
            started_at += asyncio.get_running_loop().time() - package_prep_started
            plugin_environment.bootstrap()
            self._hermes_config["plugins"] = plugins.read_native_section(
                self._hermes_home
            )
            self._plugin_monitor = plugin_environment.PluginMonitor(
                self._hermes_home,
                enabled=self._settings.get("plugins", {}).get("auto_inspect", True),
            )
            if skill_plan.structured:
                # Before the agent or any interface reads its skills. The
                # interfaces inherit HERMES_BUNDLED_SKILLS through the
                # environment below, so their own sync reads the same folder.
                if skill_plan.excluded_bundled:
                    await self._stage_bundled_skills(skill_plan)
                    if gateway_environment is not None:
                        gateway_environment[skills.BUNDLED_SKILLS_ENV] = str(
                            self._bundled_stage
                        )
                if native_backends:
                    # Each interface process runs Hermes's bundled sync at
                    # start, after this report. Run the same sync first, so
                    # the report observes what the interfaces load; their
                    # sync then finds nothing to copy.
                    skill_plan.sync = True
                self._skills_report = await _prepare_skills(
                    skill_plan, self._hermes_home
                )
            api_key = (
                gateway_environment[native_key_env]
                if gateway_environment is not None
                else os.environ.get(api_key_env)
            )
            if not api_key:
                raise RuntimeError(f"{api_key_env} is required for Hermes mode")

            if self._sdk_enabled:
                from hermes_cli.config import load_config
                from hermes_cli.plugins import discover_plugins
                from hermes_state import SessionDB

                with plugin_environment.guard_support_discovery(self._hermes_home):
                    from run_agent import AIAgent

                with redirect_stdout(StringIO()):
                    if relay_enabled:
                        common_utils.reject_ambient_relay_plugin_config()
                    plugin_environment.verify_enabled_support(self._hermes_home)
                    discover_plugins(force=True)
                    # Before MCP discovery, which can take minutes.
                    plugins.check_loaded_plugins(self._settings)
                    from hermes_cli.plugins import get_plugin_manager

                    manager = get_plugin_manager()
                    effective = plugins.read_native_section(self._hermes_home)
                    plugins.check_enabled(
                        [
                            ("Hermes retained plugins", name)
                            for name in plugins.effective_enabled(effective)
                        ],
                        manager.list_plugins(),
                        effective.get("disabled", []),
                    )
                    self._restore_plugin_guard = plugins.install_tool_guard(
                        manager, lambda name, args: self._guard_plugin_tool(name, args)
                    )
                    self._plugin_monitor.capture_loaded_sources()
                    loaded_hermes_config = load_config()
                    # Hermes 0.12+ no longer discovers MCP tools as an import side effect
                    # (#16856). Fabric is a Hermes host: discover after config.yaml exists
                    # and before AIAgent resolves mcp-* toolsets.
                    # discover_mcp_tools uses a blocking 120s wait, wrapping it in
                    # asyncio.to_thread to avoid blocking the loop.
                    if self._hermes_config.get("mcp_servers"):
                        self._owns_mcp = True
                        try:
                            from tools.mcp_tool_discovery import discover_mcp_tools
                        except ModuleNotFoundError as error:
                            if error.name != "tools.mcp_tool_discovery":
                                raise
                            from tools.mcp_tool import discover_mcp_tools

                        await asyncio.to_thread(discover_mcp_tools)
                        await self._refresh_unavailable_mcp_servers()

                    self._enabled_toolsets = configuration.resolve_hermes_toolsets(
                        agent_config, loaded_hermes_config
                    )
                    if (
                        runtime_context.session_ref is not None
                        and not (self._hermes_home / "state.db").is_file()
                    ):
                        raise lifecycle.LifecycleError(
                            "session_not_found",
                            "Native session database was not found in retained storage",
                        )
                    self._session_db = SessionDB()
                    self._native_session = sessions.open_session(
                        self._session_db, runtime_context
                    )
                    self._conversation_history = (
                        self._native_session.history if self._native_session else None
                    )
                    self._agent = AIAgent(
                        **filter_supported_kwargs(
                            AIAgent,
                            base_url=model_config.base_url,
                            api_key=api_key,
                            provider=model_config.provider,
                            model=model_config.model,
                            **configuration.agent_behavior_kwargs(
                                agent_config, self._enabled_toolsets
                            ),
                            quiet_mode=True,
                            skip_context_files=True,
                            skip_memory=True,
                            platform="fabric",
                            session_id=self._native_session.native_id
                            if self._native_session
                            else self._runtime_id,
                            session_db=self._session_db,
                            step_callback=self._inspect_tool_batch,
                        )
                    )
            elif plugins.configured(self._settings):
                # The interfaces discover plugins in their own processes;
                # discover here too, so a missing plugin fails start.
                from hermes_cli.plugins import discover_plugins

                with redirect_stdout(StringIO()):
                    plugin_environment.verify_enabled_support(self._hermes_home)
                    discover_plugins(force=True)
                plugins.check_loaded_plugins(self._settings)
            if native_backends:
                if messaging_platforms or "api" in interface_ports:
                    self._hermes_config.update(
                        configuration.gateway_configuration(
                            self._settings,
                            self._hermes_home,
                            api_enabled="api" in interface_ports,
                        )
                    )
                    plugins.write_native_config(
                        self._hermes_home, common_utils.dump_yaml(self._hermes_config)
                    )
                environment = dict(os.environ)
                if gateway_environment is not None:
                    environment[native_key_env] = api_key
                if (
                    str(model_config.provider or "").lower() == "openai"
                    and not model_config.base_url
                ):
                    # An ambient endpoint must not redirect the configured key.
                    environment.pop("OPENAI_BASE_URL", None)
                    if gateway_environment is not None:
                        gateway_environment.pop("OPENAI_BASE_URL", None)
                provider_key_env = configuration.PROVIDER_DEFAULT_API_KEY_ENV.get(
                    str(model_config.provider or "").lower()
                )
                if provider_key_env:
                    # Hermes's own processes read a provider's key from its
                    # default variable, not from api_key_env.
                    environment[provider_key_env] = api_key
                    if gateway_environment is not None:
                        gateway_environment[provider_key_env] = gateway_environment[
                            native_key_env
                        ]
                await self._interfaces.start(
                    interface_ports,
                    hermes_home=self._hermes_home,
                    token_path=token_path,
                    timeout=max(
                        interfaces.startup_timeout(self._settings)
                        - (asyncio.get_running_loop().time() - started_at),
                        0.0,
                    ),
                    environment=environment,
                    agent_config=agent_config,
                    messaging_platforms=messaging_platforms,
                    gateway_environment=gateway_environment,
                    workspace=str(runtime_context.environment.workspace or "."),
                    terminal_enabled=self._settings.get("interfaces", {})
                    .get("terminal", {})
                    .get("enabled", True)
                    if "terminal" in self._settings.get("interfaces", {})
                    else False,
                )
            self._agent_config = agent_config
            self._started = True
            return self._native_session.start_output() if self._native_session else None
        except BaseException:
            await self.stop()
            raise

    async def invoke(
        self,
        request: AgentRunRequest,
        runtime_context: RuntimeContext,
    ) -> AgentRunResult:
        """Invoke the embedded agent and return its normalized result.

        Native-only runtimes reject SDK invocation without constructing an
        agent. Enabled SDK runtimes retain their conversation between calls.
        """
        if self._started and not self._sdk_enabled:
            return AgentRunResult(
                status=AgentRunStatus.FAILED,
                output=self._skills_output(),
                error=AgentRunError(
                    code="hermes_sdk_disabled",
                    message="Embedded Hermes SDK execution is disabled; use an enabled native interface",
                ),
            )
        agent_config = self._agent_config
        model_config = self._model_config
        if (
            not self._started
            or self._agent is None
            or agent_config is None
            or model_config is None
        ):
            raise lifecycle.LifecycleError(
                "hermes_runtime_not_started",
                "Hermes runtime is not started",
            )
        if runtime_context.runtime_id != self._runtime_id:
            raise lifecycle.LifecycleError(
                "hermes_runtime_mismatch",
                "Hermes invocation does not match the active runtime",
            )

        if self._active_invoke_task is not None:
            return AgentRunResult(
                status=AgentRunStatus.FAILED,
                output=None,
                error=AgentRunError(
                    code="hermes_invocation_in_progress",
                    message="Hermes runtime already has an active invocation",
                    retryable=True,
                ),
            )

        if self._native_session and self._native_session.recovery_required:
            if not request.acknowledge_recovery:
                return AgentRunResult(
                    status=AgentRunStatus.FAILED,
                    session_id=self._native_session.session_id,
                    output=None,
                    error=AgentRunError(
                        code="session_recovery_required",
                        message="Inspect the restored state and explicitly acknowledge recovery before a new invocation.",
                        retryable=False,
                    ),
                )
            self._native_session.recovery_required = False

        observe_changes = (
            request.context.get("_fabric_hermes_skip_plugin_restart") is not True
        )
        user_message = common_utils.normalize_user_input(request.input)
        instructions = agent_config.instructions
        system_prompt = (
            instructions.system.content
            if instructions and instructions.system
            else None
        )

        invocation_timed_out = False
        invocation_cancelled = False
        preparation_cancelled = asyncio.Event()
        preparation_cancel_requested = threading.Event()
        preparation_cancelled_at: float | None = None
        loop = asyncio.get_running_loop()

        def notify_preparation_cancel() -> None:
            nonlocal preparation_cancelled_at
            if preparation_cancelled_at is None:
                preparation_cancelled_at = time.time() * 1000
            preparation_cancel_requested.set()
            loop.call_soon_threadsafe(preparation_cancelled.set)

        def run_hermes_turn() -> tuple[dict[str, Any], str]:
            nonlocal invocation_timed_out, invocation_cancelled
            with self._turn_control_lock:
                self._preparation_cancel_notify = None
                if self._cancelled_invocation_id == runtime_context.invocation_id:
                    invocation_cancelled = True
                    invocation_timed_out = (
                        runtime_context.deadline_millis is not None
                        and (
                            preparation_cancelled_at
                            if preparation_cancelled_at is not None
                            else time.time() * 1000
                        )
                        >= runtime_context.deadline_millis
                    )
                    return {
                        "interrupted": True,
                        "completed": False,
                        "messages": self._conversation_history or [],
                    }, ""
            if observe_changes:
                pause = self._plugin_restart(before_invocation=True)
                if pause is not None:
                    return {"_fabric_plugin_pause": pause.output["plugin_restart"]}, ""
            native_session = self._native_session
            completed = False
            if self._relay_plugin_config is not None:
                common_utils.reject_ambient_relay_plugin_config()
            token = _INSPECT_PLUGINS_IN_TURN.set(observe_changes)
            try:
                try:
                    if native_session:
                        native_session.begin_turn(runtime_context)
                    try:
                        result = _invoke_hermes_turn(
                            agent=self._agent,
                            system_prompt=system_prompt,
                            user_message=user_message,
                            conversation_history=self._conversation_history,
                            task_id=runtime_context.request_id,
                        )
                    except plugin_environment.PluginPause as pause:
                        messages, _ = self._session_db.get_resume_conversations(
                            str(self._agent.session_id)
                        )
                        result = (
                            {
                                "messages": messages,
                                "partial": True,
                                "completed": False,
                                "_fabric_plugin_pause": pause.observation,
                            },
                            "",
                        )
                    invocation_timed_out = (
                        runtime_context.deadline_millis is not None
                        and time.time() * 1000 >= runtime_context.deadline_millis
                    )
                finally:
                    # Close admission in the native worker before result/Relay finalization.
                    # Native cleanup drops guidance that the completed turn did not consume.
                    with self._turn_control_lock:
                        invocation_cancelled = (
                            self._cancelled_invocation_id
                            == runtime_context.invocation_id
                        )
                        self._cancelled_invocation_id = None
                        self._control_invocation_id = None
                        self._agent.clear_interrupt(hard_cancel=True)
                if native_session:
                    completed = native_session.finish_turn(
                        str(self._agent.session_id), result[0]
                    )
                return result
            finally:
                _INSPECT_PLUGINS_IN_TURN.reset(token)
                if native_session:
                    native_session.recovery_required = not completed
                if self._relay_plugin_config is not None:
                    # Hermes writes TOML-configured ATIF at its session-finalization
                    # boundary for every supported Relay version. Fabric defines
                    # each invoke as an artifact-complete boundary, so finalize
                    # through Hermes' lifecycle instead of reaching into Relay
                    # directly.
                    telemetry.finalize_hermes_relay_session(str(self._agent.session_id))

        # Hermes' upstream Relay integration drives async Relay hooks from its
        # synchronous agent loop. Run that loop outside this lifecycle server's
        # event-loop thread so Hermes can own its Relay event loop.
        def open_control() -> None:
            with self._turn_control_lock:
                self._control_invocation_id = runtime_context.invocation_id
                self._cancelled_invocation_id = None
                self._steer_observations.clear()
                self._steer_observation_invocation_id = runtime_context.invocation_id
                self._preparation_cancel_notify = notify_preparation_cancel
                self._preparation_cancellation = preparation_cancel_requested
                self._preparation_cancel_wait = preparation_cancelled

        def close_control() -> None:
            with self._turn_control_lock:
                if self._control_invocation_id == runtime_context.invocation_id:
                    self._preparation_cancel_notify = None
                    self._preparation_cancellation = None
                    self._preparation_cancel_wait = None
                    self._control_invocation_id = None
                    self._cancelled_invocation_id = None
                    self._agent.clear_interrupt(hard_cancel=True)

        async def prepare_and_run() -> tuple[dict[str, Any], str]:
            try:
                try:
                    if not preparation_cancel_requested.is_set():
                        await self._authenticate_mcp_servers()
                except Exception:
                    if not preparation_cancel_requested.is_set():
                        raise
                    # The cancelled invocation already owns its terminal result.
                return await asyncio.to_thread(run_hermes_turn)
            finally:
                # Preparation remains owned until authentication and its worker finish.
                await asyncio.to_thread(close_control)

        # Publish the selected turn before preparation can yield to cancellation.
        open_control()
        invoke_task = asyncio.create_task(prepare_and_run())
        self._active_invoke_task = invoke_task

        def clear_active_invoke_task(
            completed_task: asyncio.Task[tuple[dict[str, Any], str]],
        ) -> None:
            if self._active_invoke_task is completed_task:
                self._active_invoke_task = None
            if not completed_task.cancelled():
                completed_task.exception()

        invoke_task.add_done_callback(clear_active_invoke_task)
        preparation_waiter = asyncio.create_task(preparation_cancelled.wait())
        try:
            await asyncio.wait(
                {invoke_task, preparation_waiter}, return_when=asyncio.FIRST_COMPLETED
            )
            if preparation_cancel_requested.is_set():
                invocation_cancelled = True
                invocation_timed_out = (
                    runtime_context.deadline_millis is not None
                    and preparation_cancelled_at is not None
                    and preparation_cancelled_at >= runtime_context.deadline_millis
                )
                result, adapter_stdout = (
                    {
                        "interrupted": True,
                        "completed": False,
                        "messages": self._conversation_history or [],
                    },
                    "",
                )
            else:
                result, adapter_stdout = await asyncio.shield(invoke_task)
            # Authentication can finish later; freeze evidence for this result now.
            cancelled_at_result = invocation_cancelled
            timed_out_at_result = invocation_timed_out
        finally:
            preparation_waiter.cancel()
            await asyncio.gather(preparation_waiter, return_exceptions=True)
            if invoke_task.done() and self._active_invoke_task is invoke_task:
                self._active_invoke_task = None
        messages = result.get("messages") or []
        if isinstance(messages, list):
            self._conversation_history = messages
        if pause := result.get("_fabric_plugin_pause"):
            return self._plugin_pause_result(
                pause, before_invocation=pause.get("before_invocation", False)
            )
        unavailable_mcp_servers = (
            list(self._mcp_unavailable)
            if preparation_cancel_requested.is_set()
            else await self._refresh_unavailable_mcp_servers()
        )
        reported_error = result.get("error")
        interrupted = bool(result.get("interrupted")) and not bool(
            result.get("completed")
        )
        timed_out = interrupted and (
            timed_out_at_result
            or (
                isinstance(reported_error, dict)
                and reported_error.get("code") == "timeout"
            )
        )
        native_reason = result.get("turn_exit_reason")
        native_failure = (
            bool(reported_error)
            or bool(result.get("failed"))
            or bool(result.get("partial"))
            or bool(result.get("interrupt_message"))
            or (
                isinstance(native_reason, str)
                and native_reason.startswith(
                    (
                        "interrupted_by_system(",
                        "interrupted_during_api_call(",
                    )
                )
            )
        )
        cancelled = (
            interrupted and cancelled_at_result and not timed_out and not native_failure
        )
        if interrupted and not cancelled and not timed_out and not reported_error:
            reported_error = {
                "code": "hermes_interrupted",
                "message": result.get("interrupt_message")
                or native_reason
                or "Hermes interrupted the invocation.",
            }
        if timed_out:
            reported_error = {
                "code": "timeout",
                "message": "The invocation deadline expired.",
            }
        failed = (
            timed_out
            or bool(result.get("failed"))
            or bool(result.get("partial"))
            or bool(reported_error)
        )
        if isinstance(reported_error, str) and reported_error:
            reported_error = {
                "code": "hermes_reported_failure",
                "message": reported_error,
                "retryable": False,
                "metadata": {},
            }

        output = {
            "harness": "hermes",
            "adapter": "python",
            "mode": "hermes",
            "model": model_config.model,
            "base_url": model_config.base_url,
            "response": result.get("response") or result.get("final_response"),
            "completed": bool(result.get("completed")),
            "interrupted": bool(result.get("interrupted")),
            "api_calls": result.get("api_calls"),
            "messages": messages,
            "message_count": len(messages),
            "adapter_stdout": adapter_stdout,
            "hermes_home": str(self._hermes_home),
            "hermes_config_path": str(self._hermes_config_path),
            "hermes_native_config": configuration.summarize_hermes_config(
                self._hermes_config
            ),
            "enabled_toolsets": self._enabled_toolsets,
        }
        if self._relay_plugin_config is not None:
            output["relay_runtime"] = {
                "enabled": True,
                "config_path": os.environ.get("FABRIC_RELAY_CONFIG_PATH"),
                "plugin_config_path": str(self._relay_plugin_config_path),
                "emitter": "hermes-agent/nemo-relay",
            }
            output["relay_artifacts"] = common_utils.collect_relay_artifacts(
                self._relay_plugin_config
            )
        # Absent when every configured server is usable, so clean runs keep their shape.
        if mcp := mcp_availability.output_block(unavailable_mcp_servers):
            output["mcp"] = mcp
        output.update(self._skills_output())
        try:
            output["plugins"] = self._observed_plugins()
        except Exception:
            output["plugins"] = []
            output["plugin_error"] = {
                "code": "hermes_plugin_state_unavailable",
                "message": "Hermes plugin state could not be inspected",
            }
        if self._plugin_validation_error is not None:
            output["plugin_error"] = {
                "code": self._plugin_validation_error.code,
                "message": self._plugin_validation_error.message,
            }
        error = None
        if cancelled:
            error = AgentRunError(
                code="turn_cancelled",
                message="The active turn was cancelled by the caller.",
                extensions={"effects": "unknown"},
            )
        if failed and not cancelled:
            if isinstance(reported_error, dict):
                metadata = reported_error.get("metadata")
                provider = (
                    metadata.get("provider") if isinstance(metadata, dict) else None
                )
                error = AgentRunError(
                    code=str(reported_error.get("code") or "hermes_reported_failure"),
                    message=str(
                        reported_error.get("message")
                        or "Hermes did not complete the invocation"
                    ),
                    retryable=bool(reported_error.get("retryable", False)),
                    extensions={"provider": provider}
                    if isinstance(provider, str)
                    else {},
                )
            else:
                error = AgentRunError(
                    code="hermes_reported_failure",
                    message="Hermes did not complete the invocation",
                )
        return AgentRunResult(
            session_id=self._native_session.session_id
            if self._native_session
            else None,
            status=AgentRunStatus.CANCELLED
            if cancelled
            else AgentRunStatus.FAILED
            if failed
            else AgentRunStatus.SUCCEEDED,
            output=output,
            error=error,
        )

    def _guard_plugin_tool(
        self,
        tool_name: str = "",
        tool_args: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, str] | None:
        if self._agent_config is None or self._runtime_context is None:
            return None
        return plugins.validate_enabling_tool(
            self._agent_config,
            self._runtime_context,
            tool_name,
            tool_args or kwargs.get("args") or {},
        )

    def _observed_plugins(self) -> list[dict[str, Any]]:
        if self._hermes_home is None:
            return []
        if (
            self._hermes_config_path is not None
            and not self._hermes_config_path.is_file()
        ):
            raise lifecycle.LifecycleError(
                "hermes_plugin_state_unavailable",
                "Hermes plugin configuration is unavailable",
            )
        from hermes_cli.plugins import get_plugin_manager

        section = plugins.read_native_section(self._hermes_home)
        return plugins.observed_plugins(
            plugins.effective_enabled(section),
            get_plugin_manager().list_plugins(),
            disabled=section.get("disabled", []),
        )

    def _plugin_observation(self) -> dict[str, Any] | None:
        if (
            self._plugin_monitor is None
            or self._agent_config is None
            or self._runtime_context is None
        ):
            return None
        try:
            observed = self._plugin_monitor.check()
            if observed is not None:
                self._plugin_validation_error = None
            if not observed or not observed["restart_required"]:
                return None
            plugins.validate_persistence(
                self._agent_config,
                self._runtime_context,
                [row["name"] for row in observed["plugins"]],
            )
            return observed
        except lifecycle.LifecycleError as error:
            # A missing prerequisite never interrupts the running native agent.
            self._plugin_validation_error = error
            return None
        except (OSError, ValueError):
            return None

    def _inspect_tool_batch(
        self, api_call_count: int, tool_round: list[dict[str, Any]]
    ) -> None:
        if not _INSPECT_PLUGINS_IN_TURN.get():
            return
        if tool_round and all(row.get("result") is not None for row in tool_round):
            if getattr(self._agent, "_incremental_persistence_failed", False):
                return
            if observation := self._plugin_observation():
                raise plugin_environment.PluginPause(observation)

    def _plugin_pause_result(
        self,
        observation: dict[str, Any],
        *,
        before_invocation: bool,
    ) -> AgentRunResult:
        return AgentRunResult(
            status=AgentRunStatus.FAILED,
            session_id=self._native_session.session_id
            if self._native_session
            else None,
            output={
                # Conversation and plugin inventories remain in native storage.
                # Keep the lifecycle signal independent of user-output size.
                "plugin_restart": {
                    "fingerprint": observation["fingerprint"],
                    "before_invocation": before_invocation,
                },
            },
            error=AgentRunError(
                code="hermes_plugin_restart_required",
                message="A committed plugin change requires cold resume",
            ),
        )

    def _plugin_restart(self, *, before_invocation: bool) -> AgentRunResult | None:
        observation = self._plugin_observation()
        if observation is None:
            return None
        return self._plugin_pause_result(
            observation,
            before_invocation=before_invocation,
        )

    async def _stage_bundled_skills(self, plan: skills.SkillPlan) -> None:
        """Point Hermes's sync at a folder holding only the selected bundled skills.

        Hermes's sync, the adapter's and each native interface's, copies the
        skills in ``HERMES_BUNDLED_SKILLS`` into the home, so a left-out
        bundled skill never reaches it. The folder lasts until stop, which
        removes it and restores the variable.
        """

        self._bundled_env = os.environ.get(skills.BUNDLED_SKILLS_ENV)
        stage = Path(tempfile.mkdtemp(prefix="nemo-fabric-hermes-bundled-"))
        self._bundled_stage = stage
        try:
            await _run_to_completion(skills.stage_bundled, plan, stage)
        except OSError as error:
            raise lifecycle.LifecycleError(
                "hermes_skill_invalid",
                "Hermes's selected bundled skills could not be staged",
                metadata={"field": plan.selection_field, "reason": "stage_failed"},
            ) from error
        os.environ[skills.BUNDLED_SKILLS_ENV] = str(stage)
        if skills.bundled_dir().resolve() != stage.resolve():
            # This Hermes doesn't read the variable, so its sync would copy
            # the left-out skills; refuse rather than load them.
            raise lifecycle.LifecycleError(
                "hermes_skill_invalid",
                "This Hermes release can't leave out bundled skills: its sync "
                f"ignores {skills.BUNDLED_SKILLS_ENV}",
                metadata={
                    "field": plan.selection_field,
                    "reason": "bundled_selection_unsupported",
                },
            )

    def _restore_bundled_skills(self) -> None:
        stage, self._bundled_stage = self._bundled_stage, None
        if stage is None:
            return
        if self._bundled_env is None:
            os.environ.pop(skills.BUNDLED_SKILLS_ENV, None)
        else:
            os.environ[skills.BUNDLED_SKILLS_ENV] = self._bundled_env
        self._bundled_env = None
        shutil.rmtree(stage, ignore_errors=True)

    def _skills_output(self) -> dict[str, Any]:
        """Return ``{"skills": report}`` for a run result, or nothing.

        Present only with skills.directories or skills.bundled. Each result
        gets its own copy of the report.
        """

        if not self._skills_report:
            return {}
        return {"skills": copy.deepcopy(self._skills_report)}

    async def _refresh_unavailable_mcp_servers(self) -> list[dict[str, str]]:
        """Read Hermes's current status of the configured MCP servers.

        Hermes keeps running when a server fails to connect, so this reports
        its current state: a server that has since connected is no longer
        reported. Hermes records why a connect failed
        only as a message, which is never reported, so every failure is
        ``failed``. Servers that are still connecting, or that Hermes has not
        attempted yet, are not reported.
        """

        configured = self._hermes_config.get("mcp_servers") or {}
        agent_config = self._agent_config
        if not configured or agent_config is None or agent_config.mcp is None:
            self._mcp_unavailable = []
            return []

        try:
            try:
                from tools.mcp_tool_discovery import get_mcp_status
            except ModuleNotFoundError as error:
                if error.name != "tools.mcp_tool_discovery":
                    raise
                from tools.mcp_tool import get_mcp_status

            statuses = await asyncio.to_thread(get_mcp_status, configured)
        except Exception:
            # The report is diagnostic: omit it rather than fail start or a turn.
            LOGGER.warning("Hermes MCP server status could not be observed")
            self._mcp_unavailable = []
            return []
        servers = agent_config.mcp.servers
        unavailable = [
            mcp_availability.unavailable_server(
                name,
                servers[name].transport.strip().lower(),
                mcp_availability.FAILED,
            )
            for status in statuses
            if status.get("status") == "failed"
            and (name := status.get("name")) in servers
        ]
        reported = {entry["name"] for entry in self._mcp_unavailable}
        mcp_availability.warn(
            "Hermes",
            [entry for entry in unavailable if entry["name"] not in reported],
        )
        self._mcp_unavailable = unavailable
        return unavailable

    async def _authenticate_mcp_servers(self) -> None:
        cancel_requested = self._preparation_cancellation

        def cancelled() -> bool:
            return cancel_requested is not None and cancel_requested.is_set()

        if cancelled():
            return
        if self._mcp_authentication_checked:
            return

        oauth_server_names = {
            name
            for name, server in (self._hermes_config.get("mcp_servers") or {}).items()
            if server.get("auth") == "oauth"
        }
        if not oauth_server_names:
            self._mcp_authentication_checked = True
            return

        api = _hermes_mcp_oauth_api()
        servers = self._hermes_config.get("mcp_servers") or {}

        statuses = {
            status["name"]: status
            for status in await asyncio.to_thread(api.get_mcp_status)
        }
        if cancelled():
            return
        disconnected = {
            name
            for name in oauth_server_names
            if not statuses.get(name, {}).get("connected")
        }
        # A connected server may still be listing its tools, for example after an
        # earlier invocation timed out waiting for it; wait for it as well.
        discovering = set()
        if api.server_ready is not None:
            for name in oauth_server_names - disconnected:
                if cancelled():
                    return
                if not await asyncio.to_thread(api.server_ready, name):
                    discovering.add(name)
        if disconnected or discovering:

            def authenticate() -> None:
                if cancelled():
                    return
                lifecycle_stdin = sys.stdin
                try:
                    # Hermes forces interactive OAuth to enable the browser flow,
                    # which also starts an optional stdin paste reader. Fabric's
                    # stdin carries lifecycle messages, so give only that fallback
                    # an immediate EOF while the loopback callback remains active.
                    sys.stdin = StringIO()
                    with redirect_stdout(StringIO()), api.force_interactive_oauth():
                        if api.probe_server is None:
                            api.discover_mcp_tools()
                            return
                        assert api.login_connect_timeout is not None
                        assert api.reconnect_server is not None
                        # Same steps as Hermes's own ``hermes mcp login``: an
                        # interactive probe stores the tokens, then the parked
                        # server reconnects with them.
                        for name in sorted(disconnected):
                            if cancelled():
                                return
                            config = servers[name]
                            api.probe_server(
                                name,
                                config,
                                connect_timeout=api.login_connect_timeout(config),
                            )
                            if cancelled():
                                return
                            api.reconnect_server(name)
                        if cancelled():
                            return
                        api.discover_mcp_tools()
                finally:
                    sys.stdin = lifecycle_stdin

            if disconnected:
                try:
                    await asyncio.to_thread(authenticate)
                except Exception as error:
                    raise lifecycle.LifecycleError(
                        "hermes_mcp_authentication_failed",
                        "Hermes could not authenticate the configured MCP servers",
                        metadata={"servers": sorted(disconnected)},
                    ) from error

            if cancelled():
                return
            disconnected = await self._wait_for_mcp_servers(
                api, disconnected | discovering
            )
            if cancelled():
                return
            if disconnected:
                raise lifecycle.LifecycleError(
                    "hermes_mcp_authentication_failed",
                    "Hermes could not authenticate the configured MCP servers",
                    metadata={"servers": sorted(disconnected)},
                )

            await asyncio.to_thread(
                api.refresh_agent_mcp_tools,
                self._agent,
                quiet_mode=True,
            )

        if not cancelled():
            self._mcp_authentication_checked = True

    async def _wait_for_mcp_servers(
        self, api: _HermesMcpOAuthApi, names: set[str]
    ) -> set[str]:
        """Return the servers not ready after a bounded wait.

        A reconnect after sign-in runs on Hermes's MCP loop, and Hermes reports a
        server as connected before it finishes listing the server's tools. A
        server is ready once Hermes has finished tool discovery, which may find
        no tools. Hermes versions without that signal cannot tell a server with
        no tools from one still listing them, so a connected server is accepted
        once it reports a tool or the wait ends.
        """

        cancel_requested = self._preparation_cancellation
        cancel_wait = self._preparation_cancel_wait
        deadline = asyncio.get_running_loop().time() + MCP_RECONNECT_WAIT_SECONDS
        while True:
            if cancel_requested is not None and cancel_requested.is_set():
                return names
            statuses = {
                status["name"]: status
                for status in await asyncio.to_thread(api.get_mcp_status)
            }
            pending = set()
            without_tools = set()
            for name in names:
                if cancel_requested is not None and cancel_requested.is_set():
                    return names
                status = statuses.get(name, {})
                if not status.get("connected"):
                    pending.add(name)
                elif api.server_ready is not None:
                    if not await asyncio.to_thread(api.server_ready, name):
                        pending.add(name)
                elif not status.get("tools"):
                    without_tools.add(name)
            if not pending and not without_tools:
                return set()
            if asyncio.get_running_loop().time() >= deadline:
                return pending
            if cancel_wait is None:
                await asyncio.sleep(MCP_RECONNECT_POLL_SECONDS)
            else:
                try:
                    await asyncio.wait_for(
                        cancel_wait.wait(), MCP_RECONNECT_POLL_SECONDS
                    )
                except TimeoutError:
                    pass

    def _finalize_relay_session(self) -> None:
        if (
            self._relay_plugin_config is None
            or self._agent is None
            or self._invoke_hook is None
            or not self._relay_session_pending
        ):
            return
        if not self._relay_finalize_hook_invoked:
            self._invoke_hook(
                "on_session_finalize",
                session_id=getattr(self._agent, "session_id", ""),
                model=getattr(self._agent, "model", None) or self._relay_model_name,
                platform=getattr(self._agent, "platform", None) or "fabric",
            )
            self._relay_finalize_hook_invoked = True
        # Relay subscriber callbacks are queued. The long-lived plugin context
        # does not flush them until runtime shutdown, but invocation results
        # must include artifacts produced by this turn.
        from nemo_relay import subscribers

        subscribers.flush()
        self._relay_session_pending = False
        self._relay_finalize_hook_invoked = False

    async def steer(self, context: RuntimeContext, message: str) -> bool:
        """Signal Hermes while the lifecycle host holds the original invocation identity."""

        deadline = (
            time.monotonic() + max(0.0, context.deadline_millis / 1000 - time.time())
            if context.deadline_millis is not None
            else float("inf")
        )
        abandoned = threading.Event()

        loop = asyncio.get_running_loop()

        def dispatch() -> bool:
            with self._turn_control_lock:
                if (
                    abandoned.is_set()
                    or time.monotonic() >= deadline
                    or self._agent is None
                    or self._runtime_id != context.runtime_id
                    or self._control_invocation_id != context.invocation_id
                ):
                    return False
                cleaned = message.strip()
                observation = ContextObservation.capture(
                    getattr(self._agent, "_session_messages", None)
                )
                if abandoned.is_set() or time.monotonic() >= deadline:
                    return False
                if not self._agent.redirect(message):
                    return False
                # This dictionary observes submissions; Hermes still owns all
                # buffering and delivery order. Overlapping text is not proof
                # of which submission entered context.
                lines = set(cleaned.split("\n")) - {""}
                for text, previous in self._steer_observations.items():
                    overlaps = (
                        text in cleaned
                        or cleaned in text
                        or bool(lines.intersection(text.split("\n")))
                    )
                    if not previous.applied and overlaps:
                        previous.ambiguous = True
                        observation.ambiguous = True
                # Release context identities even when the lifecycle reply has no
                # time left to start an application observer.
                loop.call_soon_threadsafe(
                    loop.call_later,
                    max(0.0, deadline - time.monotonic()),
                    setattr,
                    observation,
                    "previous_uids",
                    None,
                )
                self._steer_observations[cleaned] = observation
                self._steer_observation_invocation_id = context.invocation_id
                return True

        try:
            return await asyncio.to_thread(dispatch)
        except asyncio.CancelledError:
            # A timed-out coroutine cannot remove a thread already waiting at the gate.
            abandoned.set()
            raise

    async def steer_applied(self, context: RuntimeContext, message: str) -> bool:
        """Confirm new native user context for the same invocation, within its budget."""
        deadline = (
            time.monotonic() + max(0.0, context.deadline_millis / 1000 - time.time())
            if context.deadline_millis is not None
            else time.monotonic() + 3.0
        )
        cleaned = message.strip()
        selected = None

        def observe() -> tuple[bool, bool]:
            nonlocal selected
            with self._turn_control_lock:
                if (
                    self._steer_observation_invocation_id != context.invocation_id
                    or self._runtime_id != context.runtime_id
                ):
                    return False, False
                if selected is None:
                    selected = self._steer_observations.get(cleaned)
                observation = selected
                if (
                    observation is None
                    or self._steer_observations.get(cleaned) is not observation
                    or self._agent is None
                    or self._steer_observation_invocation_id != context.invocation_id
                    or self._runtime_id != context.runtime_id
                    or self._control_invocation_id not in (None, context.invocation_id)
                ):
                    return False, False
                applied = observation.observe(
                    getattr(self._agent, "_session_messages", None), cleaned
                )
                active = (
                    self._control_invocation_id == context.invocation_id
                    and not observation.ambiguous
                )
                return applied, active

        try:
            while time.monotonic() < deadline:
                applied, active = await asyncio.to_thread(observe)
                if applied or not active:
                    return applied
                await asyncio.sleep(min(0.01, max(0.0, deadline - time.monotonic())))
            return False
        finally:
            if selected is not None:
                # Observers hold an immutable local copy while reading the snapshot.
                selected.previous_uids = None

    async def cancel_readiness(self) -> str:
        """Observe whether the interrupted native session can accept a follow-up."""
        if self._active_invoke_task is not None and not self._active_invoke_task.done():
            return "blocked"
        if self._native_session and self._native_session.recovery_required:
            return "blocked"
        observation = await self.check("ready")
        if (
            self._native_session and self._native_session.recovery_required
        ) or observation.get("activity") in {"busy", "stopping"}:
            return "blocked"
        return {"passed": "ready", "failed": "blocked"}.get(
            observation["outcome"], "unknown"
        )

    async def cancel(self, context: RuntimeContext) -> bool:
        """Signal Hermes while the lifecycle host holds the original invocation identity."""

        deadline = (
            time.monotonic() + max(0.0, context.deadline_millis / 1000 - time.time())
            if context.deadline_millis is not None
            else float("inf")
        )
        abandoned = threading.Event()

        def dispatch() -> bool:
            with self._turn_control_lock:
                if (
                    abandoned.is_set()
                    or time.monotonic() >= deadline
                    or self._agent is None
                    or self._runtime_id != context.runtime_id
                    or self._control_invocation_id != context.invocation_id
                ):
                    return False
                self._agent.hard_interrupt()
                self._cancelled_invocation_id = context.invocation_id
                if self._preparation_cancel_notify is not None:
                    self._preparation_cancel_notify()
                return True

        try:
            return await asyncio.to_thread(dispatch)
        except asyncio.CancelledError:
            # A timed-out coroutine cannot remove a thread already waiting at the gate.
            abandoned.set()
            raise

    async def check(self, level: str) -> dict[str, Any]:
        """Observe SDK health when enabled, otherwise the native backends."""
        if (
            self._sdk_enabled
            or not self._started
            or self._stopping
            or level not in {"live", "active", "ready"}
        ):
            return await self._check_sdk(level)
        reason = await self._interfaces.check(level)
        if self._stopping or not self._started:
            reason = "observation_changed"
        return {
            "outcome": "passed" if reason is None else "failed",
            "reason_code": reason,
            "activity": "unknown",
            "source": {
                "live": "fabric.adapter.liveness",
                "active": "fabric.adapter.interface",
                "ready": "fabric.adapter.readiness",
            }[level],
            "observed_at": datetime.now(timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
        }

    async def _check_sdk(self, level: str) -> dict[str, Any]:
        """Observe the owned Hermes session through its native diagnostic interface."""
        result: dict[str, Any] = {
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
        agent, config, model = self._agent, self._agent_config, self._model_config
        runtime_id, database = self._runtime_id, self._session_db
        if (
            not self._started
            or agent is None
            or config is None
            or model is None
            or database is None
            or not runtime_id
        ):
            return {**result, "reason_code": "runtime_unavailable"}
        if self._stopping:
            return {**result, "reason_code": "observation_changed"}

        def unchanged() -> bool:
            return (
                self._started
                and not self._stopping
                and self._agent is agent
                and self._agent_config is config
                and self._model_config is model
                and self._session_db is database
                and self._runtime_id == runtime_id
            )

        def observed(outcome: str, reason: str | None) -> dict[str, Any]:
            if not unchanged():
                return {**result, "reason_code": "observation_changed"}
            if getattr(agent, "_memory_provider_shutdown", False):
                outcome, reason = "failed", "session_closed"
            return {
                **result,
                "outcome": outcome,
                "reason_code": reason,
                "activity": "stopped"
                if reason == "session_closed"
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

        if not unchanged():
            return {**result, "reason_code": "observation_changed"}
        if getattr(agent, "_memory_provider_shutdown", False):
            return observed("failed", "session_closed")
        if level != "live" and not callable(agent.run_conversation):
            return observed("failed", "endpoint_unavailable")
        try:
            async with self._health_lock:
                pending = self._health_task
                if pending is not None and not pending.done():
                    await asyncio.wait({pending})
                if not unchanged():
                    return {**result, "reason_code": "observation_changed"}
                if getattr(agent, "_memory_provider_shutdown", False):
                    return observed("failed", "session_closed")
                # Retain one diagnostic worker when a caller's deadline expires.
                task = asyncio.create_task(
                    asyncio.to_thread(agent.get_activity_summary)
                )
                task.add_done_callback(
                    lambda done: None if done.cancelled() else done.exception()
                )
                self._health_task = task
                await asyncio.wait({task})
                summary = task.result()
                self._health_task = None
            if not isinstance(summary, dict) or any(
                type(summary.get(key)) is not int or summary[key] < 0
                for key in (
                    "api_call_count",
                    "budget_used",
                    "budget_max",
                    "max_iterations",
                )
            ):
                raise ValueError("invalid native diagnostic response")
        except Exception:
            if not unchanged():
                return {**result, "reason_code": "observation_changed"}
            if getattr(agent, "_memory_provider_shutdown", False):
                return observed("failed", "session_closed")
            return result
        if level == "ready":
            try:
                if any(
                    row["enabled"] and not row["loaded"]
                    for row in self._observed_plugins()
                ):
                    return observed("failed", "health_failed")
            except Exception:
                return result
        return observed("passed", None)

    async def stop(self) -> None:
        """Stop owned native processes and close resources created by the SDK.

        Cleanup attempts every resource even after a failure, then reports
        errors without closing parent MCP resources that this runtime never
        initialized.
        """
        self._stopping = True
        active_invoke_task = self._active_invoke_task
        errors: list[BaseException] = []
        try:
            await self._interfaces.stop()
        except BaseException as error:
            errors.append(error)
        if active_invoke_task is not None:
            try:
                await asyncio.shield(active_invoke_task)
            except BaseException as error:
                errors.append(error)
            finally:
                if self._active_invoke_task is active_invoke_task:
                    self._active_invoke_task = None

        agent = self._agent
        session_db = self._session_db
        had_mcp_servers = self._owns_mcp
        self._owns_mcp = False
        had_relay_plugin = self._relay_plugin_config_path is not None
        self._agent = None
        self._session_db = None
        self._agent_config = None
        self._runtime_id = None
        self._settings = {}
        self._model_config = None
        self._hermes_home = None
        self._hermes_config_path = None
        self._hermes_config = {}
        self._enabled_toolsets = None
        self._mcp_authentication_checked = False
        self._mcp_unavailable = []
        self._skills_report = None
        self._conversation_history = None
        self._native_session = None
        self._runtime_context = None
        self._plugin_monitor = None
        self._plugin_validation_error = None
        if self._restore_plugin_guard is not None:
            self._restore_plugin_guard()
            self._restore_plugin_guard = None
        if self._restore_plugin_diagnostics is not None:
            self._restore_plugin_diagnostics()
            self._restore_plugin_diagnostics = None
        self._relay_plugin_config = None
        self._relay_plugin_config_path = None
        self._started = False
        # The native interfaces have stopped, so nothing reads the folder.
        self._restore_bundled_skills()
        mounted_plugin_links, self._mounted_plugin_links = (
            self._mounted_plugin_links,
            [],
        )
        plugins.remove_mounted(mounted_plugin_links)

        if had_relay_plugin:
            for name in telemetry.HERMES_RELAY_ENV_NAMES:
                os.environ.pop(name, None)

        if had_mcp_servers:
            try:
                try:
                    from tools.mcp_tool_lifecycle import shutdown_mcp_servers
                except ModuleNotFoundError as error:
                    if error.name != "tools.mcp_tool_lifecycle":
                        raise
                    from tools.mcp_tool import shutdown_mcp_servers

                # wrapping this blocking call in asyncio.to_thread to avoid
                # blocking the loop.
                await asyncio.to_thread(shutdown_mcp_servers)
            except BaseException as error:
                errors.append(error)
        if agent is not None:
            try:
                agent.close()
            except BaseException as error:
                errors.append(error)
        if session_db is not None:
            try:
                session_db.close()
            except BaseException as error:
                errors.append(error)
        if self._previous_model_alias is not None:
            model_alias, previous_value = self._previous_model_alias
            self._previous_model_alias = None
            if previous_value is None:
                os.environ.pop(model_alias, None)
            else:
                os.environ[model_alias] = previous_value
        if self._previous_messaging_environment is not None:
            for name in tuple(os.environ):
                if name.startswith(configuration.MESSAGING_ENV_PREFIXES):
                    os.environ.pop(name, None)
            os.environ.update(self._previous_messaging_environment)
            self._previous_messaging_environment = None
        if errors:
            for error in errors:
                if isinstance(error, asyncio.CancelledError):
                    raise error
                LOGGER.error(
                    "Hermes runtime cleanup failed",
                    exc_info=(type(error), error, error.__traceback__),
                )
            raise lifecycle.LifecycleError(
                "hermes_runtime_stop_failed",
                "Hermes runtime failed to stop cleanly",
            ) from errors[0]


async def _run_to_completion(func: Callable[..., T], *args: Any) -> T:
    """Run ``func`` in a thread and, if cancelled, wait for it before raising.

    Cancelling the awaiting task doesn't stop the thread. Start's failure path
    calls stop, which restores the bundled-skill environment and removes the
    staged folder, and a later runtime can then reuse the home. So a thread
    that writes the home or the staged folder must finish first.

    The wait has no timeout of its own. Fabric bounds start from outside: at
    its start deadline it terminates the adapter host process, thread
    included. A bound here would let stop run while the thread still writes.
    """

    worker = asyncio.ensure_future(asyncio.to_thread(func, *args))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        while not worker.done():
            try:
                await asyncio.wait({worker})
            except asyncio.CancelledError:
                pass
        if not worker.cancelled():
            # The cancellation wins; a failure of the thread is only logged.
            error = worker.exception()
            if error is not None:
                LOGGER.warning(
                    "Hermes skill work failed after start was cancelled",
                    exc_info=(type(error), error, error.__traceback__),
                )
        raise


async def _prepare_skills(
    plan: skills.SkillPlan, hermes_home: Path
) -> dict[str, Any] | None:
    """Copy the selected bundled skills into the home and observe what loads.

    Hermes's own entry points copy its bundled skills into the home at start;
    the embedded agent does not, so the adapter does whenever
    ``skills.bundled`` is set or a native interface, which runs that copy
    itself, is enabled. It first removes Hermes's unchanged earlier
    copies of the left-out bundled skills. The copy seeds Hermes's essential
    skills even when no bundled skill is selected, and removes a stale copy
    that an external skill replaces. Returns the ``output.skills`` report and
    warns once.
    """

    if plan.stale_copies:
        try:
            await _run_to_completion(skills.remove_copies, plan, hermes_home)
        except (OSError, ValueError) as error:
            raise lifecycle.LifecycleError(
                "hermes_skill_invalid",
                "Hermes's copy of a left-out bundled skill could not be removed "
                "from its home",
                metadata={
                    "field": plan.selection_field,
                    "reason": "excluded_bundled_skill_not_removed",
                    "paths": [str(folder) for _name, folder in plan.stale_copies],
                },
            ) from error
    sync_result = None
    if plan.sync:
        try:
            sync_result = await _run_to_completion(skills.sync_bundled)
        except Exception as error:
            if plan.bundled is None:
                # Run only for the report, ahead of the interfaces' own copy,
                # which ignores a failure: keep starting, as they do.
                LOGGER.warning(
                    "Hermes bundled skills could not be copied", exc_info=True
                )
            else:
                raise lifecycle.LifecycleError(
                    "hermes_skill_invalid",
                    "Hermes could not copy its bundled skills into its home",
                    metadata={"field": "skills.bundled", "reason": "sync_failed"},
                ) from error
    try:
        # Tells Hermes's copies of bundled skills from the agent's own skills
        # when only skills.directories is set.
        await asyncio.to_thread(skills.load_inventory, plan)
    except Exception:
        LOGGER.warning("Hermes bundled skills could not be listed", exc_info=True)
    try:
        catalog = await asyncio.to_thread(skills.native_catalog)
    except Exception:
        # The report is diagnostic: keep the checked plan rather than fail start.
        LOGGER.warning("Hermes skill catalog could not be observed", exc_info=True)
        observation = skills.SkillObservation(plan.load or skills.DirectoryLoad())
    else:
        observation = skills.observe(plan, catalog, sync_result=sync_result)
    observation.warn()
    return observation.report()


def _hermes_home(runtime_context: RuntimeContext, base_dir: str) -> Path:
    """Return the agent's state folder when Fabric keeps state across runtimes,
    otherwise this runtime's own folder."""
    if runtime_context.state_dir:
        return Path(runtime_context.state_dir)
    return (
        _artifact_root(runtime_context, base_dir)
        / ".fabric"
        / "hermes"
        / "runtimes"
        / runtime_context.runtime_id
    )


def _artifact_root(runtime_context: RuntimeContext, base_dir: str) -> Path:
    root = runtime_context.artifacts.root
    if root:
        artifact_root = Path(str(root))
        if not artifact_root.is_absolute():
            artifact_root = Path(base_dir) / artifact_root
        return artifact_root.resolve()
    return Path(base_dir).resolve() / "artifacts"


def _invoke_hermes_turn(
    *,
    agent: Any,
    system_prompt: str | None,
    user_message: str,
    conversation_history: list[dict[str, Any]] | None,
    task_id: str | None,
) -> tuple[dict[str, Any], str]:
    hermes_stdout = StringIO()
    with redirect_stdout(hermes_stdout):
        conversation_kwargs = filter_supported_call_kwargs(
            agent.run_conversation,
            system_message=system_prompt,
            conversation_history=conversation_history,
            task_id=task_id,
            sync_honcho=False,
        )
        result = agent.run_conversation(
            user_message,
            **conversation_kwargs,
        )
    return result, hermes_stdout.getvalue()


def filter_supported_kwargs(callable_obj: Any, **kwargs: Any) -> dict[str, Any]:
    signature = inspect.signature(callable_obj.__init__)
    supported = set(signature.parameters)
    return {key: value for key, value in kwargs.items() if key in supported}


def filter_supported_call_kwargs(func: Any, **kwargs: Any) -> dict[str, Any]:
    signature = inspect.signature(func)
    supported = set(signature.parameters)
    return {key: value for key, value in kwargs.items() if key in supported}


# Selected software reported by the shared lifecycle host; no dependency scan.
PROVENANCE_PACKAGES = (
    ("adapter", "nemo-fabric-adapters-hermes", "nemo_fabric_adapters.hermes.adapter"),
)
PROVENANCE_HARNESS = "hermes"

if __name__ == "__main__":
    main()
