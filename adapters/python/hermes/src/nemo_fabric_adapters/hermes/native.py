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
from dataclasses import replace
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


def configure_messaging_authorization(
    settings: dict[str, Any], platforms: tuple[str, ...]
) -> None:
    """Use explicit sender allowlists in place of retained pairing grants."""
    from gateway.authz_mixin import GatewayAuthorizationMixin
    from gateway.pairing import PairingStore

    restricted = set()
    group_restricted = set()
    for platform in platforms:
        extra = settings["platforms"][platform].get("extra", {})
        channel = settings.get(platform, {})
        if any(field in extra or field in channel for field in ("allow_from", "allowed_roles")):
            restricted.add(platform)
        if "group_allow_from" in extra or "group_allow_from" in channel:
            group_restricted.add(platform)
    if restricted:
        is_approved = PairingStore.is_approved

        @wraps(is_approved)
        def managed_approval(store: Any, platform: str, user_id: str) -> bool:
            return platform not in restricted and is_approved(store, platform, user_id)

        PairingStore.is_approved = managed_approval

    if group_restricted:
        pairing_store_for = GatewayAuthorizationMixin._pairing_store_for

        @wraps(pairing_store_for)
        def managed_pairing_store(runner: Any, source: Any) -> Any:
            platform = source.platform.value if source.platform is not None else None
            if platform in group_restricted and source.chat_type in {"group", "forum", "channel"}:
                return None
            return pairing_store_for(runner, source)

        GatewayAuthorizationMixin._pairing_store_for = managed_pairing_store

    if "slack" in group_restricted:
        principal_authorized = GatewayAuthorizationMixin._principal_authorized

        @wraps(principal_authorized)
        def managed_principal(runner: Any, source: Any, **kwargs: Any) -> bool:
            # Slack submits history checks as "thread" for both channels and DMs.
            if (
                getattr(source.platform, "value", None) == "slack"
                and source.chat_type == "thread"
                and source.chat_id
                and not source.chat_id.startswith("D")
            ):
                source = replace(source, chat_type="channel")
            return principal_authorized(runner, source, **kwargs)

        GatewayAuthorizationMixin._principal_authorized = managed_principal


def configure_managed_slack_tokens() -> None:
    """Keep the bundled Slack adapter on the runtime's supplied tokens."""
    from hermes_cli.plugins import PluginContext

    register_platform = PluginContext.register_platform

    @wraps(register_platform)
    def managed_register(
        context: Any, name: str, label: str, adapter_factory: Any, *args: Any, **kwargs: Any
    ) -> Any:
        if name == "slack" and context.manifest.source == "bundled":
            module = inspect.getmodule(adapter_factory)
            if module is None or not hasattr(module, "_load_slack_bot_tokens"):
                raise RuntimeError("Hermes Slack token loader is unavailable")

            def runtime_tokens(raw_token: str, *, quiet: bool) -> list[str]:
                return [token.strip() for token in raw_token.split(",") if token.strip()]

            module._load_slack_bot_tokens = runtime_tokens
        return register_platform(context, name, label, adapter_factory, *args, **kwargs)

    PluginContext.register_platform = managed_register


def protect_messaging_endpoints(
    settings: dict[str, Any], platforms: tuple[str, ...]
) -> None:
    """Keep native gateway endpoint selection on the URLs Fabric validated."""
    from gateway import config as gateway_config

    authored = {
        platform: {
            key: value
            for key, value in settings["platforms"][platform].get("extra", {}).items()
            if key in configuration.MESSAGING_ENDPOINT_FIELDS
        }
        for platform in platforms
    }
    load_gateway_config = gateway_config.load_gateway_config

    @wraps(load_gateway_config)
    def managed_load() -> Any:
        config = load_gateway_config()
        for platform, gateway_settings in config.platforms.items():
            if platform.value not in authored or not gateway_settings.enabled:
                continue
            for key in sorted(configuration.MESSAGING_ENDPOINT_FIELDS):
                if gateway_settings.extra.get(key) != authored[platform.value].get(key):
                    raise RuntimeError(
                        f"Hermes managed configuration changed the {platform.value} {key} endpoint"
                    )
        return config

    gateway_config.load_gateway_config = managed_load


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

    settings = configuration._settings(config)
    messaging_platforms = configuration.messaging_platforms(settings)
    if messaging_platforms:
        if arguments[:2] == ["gateway", "run"]:
            configure_messaging_gateway()
            protect_messaging_endpoints(settings, messaging_platforms)
            configure_messaging_authorization(settings, messaging_platforms)
            if "slack" in messaging_platforms:
                configure_managed_slack_tokens()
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
