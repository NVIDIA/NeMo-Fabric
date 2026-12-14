# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch a native Hermes child with Fabric's agent-construction settings.

Hermes v0.22.5's API path does not read all behavioral config from config.yaml.
Install the mapping before loading the CLI; execution and transport stay native.
The replacement is local to this adapter-owned child process.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any
from functools import wraps

from nemo_fabric_adapter_contract.models import AgentConfig
from nemo_fabric_adapters.hermes import configuration
from nemo_fabric_adapters.hermes import telemetry, plugins, plugin_environment

LOGGER = logging.getLogger(__name__)


def finalize_native_turn(agent: Any) -> None:
    """Close the native turn's Relay segment without deleting native conversation state."""
    if not os.environ.get("HERMES_NEMO_RELAY_PLUGINS_TOML"):
        return
    try:
        telemetry.finalize_native_relay_segment(agent.session_id)
    except Exception:
        # A telemetry failure must not replace an execution result or its error.
        LOGGER.exception("Hermes native turn Relay finalization failed")


def configured_kwargs(
    config: AgentConfig, native_kwargs: dict[str, Any], native_config: dict[str, Any]
) -> dict[str, Any]:
    """Apply Fabric-owned behavior while retaining native routing and identity."""
    enabled = (
        configuration.resolve_hermes_toolsets(config, native_config)
        if config.tools is not None and config.tools.enabled is not None
        else None
    )
    behavior = configuration.agent_behavior_kwargs(config, enabled)
    if config.tools is None or config.tools.enabled is None:
        behavior.pop("enabled_toolsets")
    if config.tools is None or not config.tools.blocked:
        behavior.pop("disabled_toolsets")
    overrides = {
        **(native_kwargs.get("request_overrides") or {}),
        **(behavior["request_overrides"] or {}),
    }
    result = {**native_kwargs, **behavior, "request_overrides": overrides or None}
    if config.instructions and config.instructions.system:
        result["ephemeral_system_prompt"] = config.instructions.system.content
    return result


def configure_browser_attachment() -> None:
    """Keep browser PTYs on this runtime's backend, including its default profile."""
    from hermes_cli import web_server_chat
    from nemo_fabric_adapters.hermes.terminal import frontend_command

    original = web_server_chat._resolve_chat_argv
    signature = inspect.signature(original)

    @wraps(original)
    def managed_chat(*args: Any, **kwargs: Any) -> Any:
        """Attach the prebuilt renderer only to this runtime's default profile."""
        bound = signature.bind(*args, **kwargs)
        profile = bound.arguments.get("profile")
        if profile not in {None, "", "current", "default"}:
            raise ValueError(
                "Managed Hermes browser chat supports only the runtime's profile"
            )
        # The pinned resolver skips its in-process backend for explicit profile
        # names, even 'default'. Select this process's home instead.
        bound.arguments["profile"] = "current"
        command = frontend_command()
        # Force the prebuilt branch in the native resolver to avoid PM/build.
        os.environ["HERMES_NODE"] = command[0]
        entry = Path(command[-1])
        if entry.parent.name == "dist":
            os.environ["HERMES_TUI_DIR"] = str(entry.parent.parent)
        argv, cwd, environment = original(*bound.args, **bound.kwargs)
        if not environment.get("HERMES_TUI_GATEWAY_URL"):
            raise ValueError(
                "Managed Hermes browser backend has no attachment endpoint"
            )
        return command, cwd, environment

    web_server_chat._resolve_chat_argv = managed_chat


def configure_plugin_guard(config: AgentConfig, *, manager: Any = None) -> None:
    """Native interfaces do not participate in SDK session continuation."""
    if manager is None:
        from hermes_cli.plugins import get_plugin_manager

        manager = get_plugin_manager()
    plugins.install_tool_guard(
        manager,
        lambda name, args: plugins.validate_enabling_tool(config, None, name, args),
    )


def protect_messaging_model_key(home: Path) -> None:
    """Keep the runtime's model alias authoritative in the native TUI."""
    from agent import secret_scope
    from hermes_cli import env_loader

    name = configuration.MESSAGING_MODEL_KEY_ENV
    model_key = os.environ[name]
    owned_home = home.resolve()
    build_scope = secret_scope.build_profile_secret_scope

    @wraps(build_scope)
    def build_managed_scope(profile_home: Path) -> dict[str, str]:
        scope = build_scope(profile_home)
        if Path(profile_home).resolve() == owned_home:
            scope[name] = model_key
        return scope

    secret_scope.build_profile_secret_scope = build_managed_scope
    # Hermes exempts parent-issued credentials from dotenv overlay.
    env_loader._SPAWN_CREDENTIAL_KEYS = env_loader._SPAWN_CREDENTIAL_KEYS | {name}

    from hermes_cli import config

    load_env = config.load_env

    @wraps(load_env)
    def load_env_without_model_alias(*args: Any, **kwargs: Any) -> dict[str, str]:
        return {
            key: value
            for key, value in load_env(*args, **kwargs).items()
            if key != name
        }

    config.load_env = load_env_without_model_alias


def configure_messaging_gateway() -> None:
    """Use Fabric's startup environment and config instead of retained gateway settings."""
    from agent import secret_scope
    from hermes_cli import env_loader

    env_loader.load_hermes_dotenv = lambda **_options: []
    if hasattr(env_loader, "apply_config_bootstrap_env"):
        # Newer Hermes can select its config backend before the first dotenv load.
        env_loader.apply_config_bootstrap_env = lambda *_args, **_options: None
    secret_scope.load_env_file = lambda _path: {}

    build_scope = secret_scope.build_profile_secret_scope

    @wraps(build_scope)
    def managed_scope(*args: Any, **kwargs: Any) -> dict[str, str]:
        # Scoped loads can also consult administrator-managed secret sources.
        # Channel policy and credentials must resolve from this gateway's env.
        return {
            name: value
            for name, value in build_scope(*args, **kwargs).items()
            if not name.startswith(configuration.MESSAGING_ENV_PREFIXES)
            and name != configuration.MESSAGING_MODEL_KEY_ENV
        }

    secret_scope.build_profile_secret_scope = managed_scope

    from gateway import config_loader
    from hermes_cli import config

    # The control channel can reload the profile directly.
    config.reload_env = lambda: 0
    # The native loader deep-merges retained gateway.json data into selected channels.
    config_loader.load_legacy_gateway_json = lambda _home: {}


def main() -> None:
    """Apply runtime-owned agent settings before entering the native CLI."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--fabric-config", type=Path, required=True)
    options, arguments = parser.parse_known_args()
    config = AgentConfig.from_mapping(json.loads(options.fabric_config.read_text()))
    home = options.fabric_config.parent.parent

    if configuration.messaging_platforms(configuration._settings(config)):
        if arguments[:2] == ["gateway", "run"]:
            configure_messaging_gateway()
        else:
            protect_messaging_model_key(home)

    plugins.sanitize_native_diagnostics()
    plugin_environment.bootstrap()
    configure_plugin_guard(config)

    from hermes_cli.config import load_config

    with plugin_environment.guard_support_discovery(home):
        import run_agent

    native_agent = run_agent.AIAgent
    signature = inspect.signature(native_agent)

    class ConfiguredAIAgent(native_agent):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            """Apply normalized behavior while retaining native agent identity."""
            bound = signature.bind(*args, **kwargs)
            super().__init__(
                **configured_kwargs(config, bound.arguments, load_config())
            )

        @wraps(native_agent.run_conversation)
        def run_conversation(self, *args: Any, **kwargs: Any) -> Any:
            """Run a native turn and finalize its Relay segment on every exit."""
            try:
                return super().run_conversation(*args, **kwargs)
            finally:
                finalize_native_turn(self)

    run_agent.AIAgent = ConfiguredAIAgent
    if arguments and arguments[0] in {"dashboard", "serve"}:
        configure_browser_attachment()
    with plugin_environment.guard_support_discovery(home):
        from hermes_cli.main import main as hermes_main

    plugin_environment.verify_enabled_support(home)
    sys.argv = ["hermes", *arguments]
    hermes_main()


if __name__ == "__main__":
    main()
