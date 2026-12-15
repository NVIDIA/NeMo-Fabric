# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Translate Fabric's typed configuration into Hermes-native settings."""

from __future__ import annotations

import os
import re
from urllib.parse import urlsplit
from collections.abc import Collection
from pathlib import Path
from typing import Any

from nemo_fabric_adapter_contract.models import AgentConfig
from nemo_fabric_adapter_contract.models import AgentMcpServerConfig
from nemo_fabric_adapter_contract.models import AgentModelConfig
from nemo_fabric_adapter_contract.models import McpOAuth2Config
from nemo_fabric_adapter_contract.models import McpServiceAccountConfig
import nemo_fabric_adapters.common.utils as common_utils
from nemo_fabric_adapters.common import lifecycle
from nemo_fabric_adapters.hermes import plugins as hermes_plugins
from nemo_fabric_adapters.hermes.interfaces import GATEWAY_DRAIN_TIMEOUT_SECONDS
from nemo_fabric_adapters.hermes.skills import SkillPlan


PROVIDER_DEFAULT_API_KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "nvidia": "NVIDIA_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}
DEFAULT_MAX_ITERATIONS = 90

MESSAGING_CREDENTIALS = {
    "telegram": ("TELEGRAM_BOT_TOKEN",),
    "slack": ("SLACK_BOT_TOKEN", "SLACK_APP_TOKEN"),
    "discord": ("DISCORD_BOT_TOKEN",),
    "teams": ("TEAMS_CLIENT_SECRET",),
    "weixin": ("WEIXIN_TOKEN",),
}
MESSAGING_IDENTIFIERS = {
    "teams": {"client_id": "TEAMS_CLIENT_ID", "tenant_id": "TEAMS_TENANT_ID"},
    "weixin": {"account_id": "WEIXIN_ACCOUNT_ID"},
}


MESSAGING_IDENTIFIER_REF = re.compile(r"\${\s*(?:env:\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*}")

MESSAGING_ENDPOINT_FIELDS = frozenset(
    {"base_url", "base_file_url", "cdn_base_url", "service_url"}
)
MCP_CONTEXT_VARIABLES = frozenset(
    {"userHome", "workspaceFolder", "workspaceFolderBasename", "pathSeparator"}
)

MESSAGING_ENV_PREFIXES = (
    "API_SERVER_",
    "GATEWAY_",
    *(f"{name.upper()}_" for name in MESSAGING_CREDENTIALS),
)


def messaging_child_environment(
    environment: dict[str, str],
    platforms: tuple[str, ...],
    hermes_home: Path,
    settings: dict[str, Any],
    agent_config: AgentConfig | None = None,
) -> dict[str, str]:
    """Give the gateway selected credentials and let native config supply channel policy."""
    bindings = set()
    configured_identifiers: list[tuple[str, str, str, str]] = []
    for platform in platforms:
        bindings.update(MESSAGING_CREDENTIALS[platform])
        extra = settings["platforms"][platform].get("extra", {})
        for key, name in MESSAGING_IDENTIFIERS.get(platform, {}).items():
            bindings.add(name)
            if value := extra.get(key, "").strip():
                configured_identifiers.append((platform, key, name, value))
    child_environment = {
        **{
            key: value
            for key, value in environment.items()
            if not key.startswith(MESSAGING_ENV_PREFIXES) or key in bindings
        },
        "HOME": str(hermes_home),
        "HERMES_HOME": str(hermes_home),
        "HERMES_CONFIG_BACKEND": "file",
    }
    resolved_identifiers = {}
    for platform, key, name, value in configured_identifiers:
        # Hermes can require the identifier and token together in the
        # launch environment before it loads either credential.
        resolved = MESSAGING_IDENTIFIER_REF.sub(
            lambda reference: child_environment.get(reference[1], reference[0]),
            value,
        )
        if "${" in resolved or not resolved.strip():
            raise lifecycle.LifecycleError(
                "hermes_missing_messaging_credentials",
                "A Hermes channel identifier references an unavailable environment value",
                metadata={"platform": platform, "identifier": key},
            )
        resolved_identifiers[name] = resolved
    if agent_config is not None and agent_config.mcp is not None:
        rewritten = {
            name
            for name, value in resolved_identifiers.items()
            if child_environment.get(name) != value
        }
        validate_messaging_mcp_environment(agent_config, child_environment, rewritten)
    child_environment.update(resolved_identifiers)
    if "weixin" in platforms:
        account_id = child_environment.get("WEIXIN_ACCOUNT_ID", "").strip()
        if account_id in {".", ".."} or any(
            character in account_id for character in ("/", "\\", "\x00")
        ):
            raise lifecycle.LifecycleError(
                "hermes_invalid_messaging_identifier",
                "A Weixin account ID must be a single path component",
                metadata={"platform": "weixin", "identifier": "account_id"},
            )
    return child_environment


def validate_messaging_mcp_environment(
    agent_config: AgentConfig,
    child_environment: dict[str, str],
    rewritten_identifiers: set[str],
) -> None:
    """Reject MCP references that gateway startup would remove or overwrite."""
    assert agent_config.mcp is not None
    reserved = {MESSAGING_MODEL_KEY_ENV, *rewritten_identifiers}
    if agent_config.models:
        model = _selected_model(agent_config)
        provider_key = PROVIDER_DEFAULT_API_KEY_ENV.get(str(model.provider or "").lower())
        if provider_key and provider_key != _api_key_env(model):
            reserved.add(provider_key)
    reference = re.compile(
        r"\$\{\s*(env:\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*\}|\$([A-Za-z_][A-Za-z0-9_]*)"
    )
    for server_name, server in agent_config.mcp.servers.items():
        values = (
            os.path.expandvars(server.url),
            *server.args,
            *server.env.values(),
            *server.custom_headers.values(),
        )
        authentication = server.authentication
        # The builder expands the target in the host. Still reject reserved
        # names there because startup can bind them after this check.
        names = {
            braced or bare
            for _, braced, bare in reference.findall(server.url)
            if (braced or bare) in reserved
        }
        if isinstance(authentication, McpOAuth2Config):
            values += (
                authentication.client_id or "",
                authentication.scope or "",
                authentication.redirect_uri or "",
            )
            if secret_env := authentication.client_secret_env:
                names.add(secret_env)
        for value in values:
            for env_prefix, braced, bare in reference.findall(value):
                if not env_prefix and braced in MCP_CONTEXT_VARIABLES:
                    continue
                names.add(braced or bare)
                if braced and not child_environment.get(braced) and braced not in reserved:
                    raise lifecycle.LifecycleError(
                        "hermes_messaging_mcp_credential_conflict",
                        "Supply the MCP environment value to the Hermes messaging runtime",
                        metadata={"server": server_name, "env": braced},
                    )
        for name in sorted(names):
            if name in reserved or (
                name.startswith(MESSAGING_ENV_PREFIXES) and name not in child_environment
            ):
                raise lifecycle.LifecycleError(
                    "hermes_messaging_mcp_credential_conflict",
                    "Use an MCP environment variable that Hermes messaging does not reserve",
                    metadata={"server": server_name, "env": name},
                )


def messaging_platforms(settings: dict[str, Any]) -> tuple[str, ...]:
    return tuple(
        platform
        for platform, config in settings.get("platforms", {}).items()
        if platform in MESSAGING_CREDENTIALS and config.get("enabled") is True
    )


def validate_messaging(
    settings: dict[str, Any], platforms: tuple[str, ...], environment: dict[str, str]
) -> None:
    for platform in platforms:
        extra = settings["platforms"][platform].get("extra", {})
        missing = [
            name
            for name in MESSAGING_CREDENTIALS[platform]
            if not environment.get(name, "").strip()
        ]
        missing.extend(
            name
            for key, name in MESSAGING_IDENTIFIERS.get(platform, {}).items()
            if not extra.get(key, "").strip() and not environment.get(name, "").strip()
        )
        if missing:
            raise lifecycle.LifecycleError(
                "hermes_missing_messaging_credentials",
                "A configured Hermes channel is missing native environment variables",
                metadata={"platform": platform, "missing_env": missing},
            )
        for key in sorted(MESSAGING_ENDPOINT_FIELDS):
            if key not in extra:
                continue
            try:
                endpoint = urlsplit(extra[key])
                valid = (
                    "$" not in extra[key]
                    and bool(endpoint.hostname)
                    and endpoint.port != 0
                    and endpoint.username is None
                    and endpoint.password is None
                    and not endpoint.query
                    and not endpoint.fragment
                    and (
                        endpoint.scheme == "https"
                        or (
                            endpoint.scheme == "http"
                            and endpoint.hostname in {"127.0.0.1", "::1"}
                        )
                    )
                )
            except ValueError:
                valid = False
            if not valid:
                raise lifecycle.LifecycleError(
                    "hermes_invalid_messaging_endpoint",
                    "A Hermes channel endpoint must use HTTPS or loopback HTTP without credentials",
                    metadata={
                        "field": f"harness.settings.platforms.{platform}.extra.{key}"
                    },
                )


def gateway_configuration(
    settings: dict[str, Any], hermes_home: Path, *, api_enabled: bool
) -> dict[str, Any]:
    from hermes_cli.profile_channels import platform_ids

    # Hermes may auto-enable a platform based on inherited or retained credentials.
    # Limit managed gateways to this runtime's explicit selections.
    platforms = {
        name: {"enabled": False}
        for name in platform_ids(hermes_home)
        if name != "api_server" or not api_enabled
    }
    for name in MESSAGING_CREDENTIALS:
        if name not in settings.get("platforms", {}):
            continue
        platform_config = settings["platforms"][name]
        identifier_fields = MESSAGING_IDENTIFIERS.get(name, {})
        if identifier_fields and platform_config.get("enabled") is True:
            # The child resolves these once from the launch environment.
            platform_config = {
                **platform_config,
                "extra": {
                    key: value
                    for key, value in platform_config.get("extra", {}).items()
                    if key not in identifier_fields
                },
            }
        if name == "slack" and platform_config.get("enabled") is True:
            slack = settings.get("slack", {})
            extra = platform_config.get("extra", {})
            # Hermes reads sender lists from the adapter's extra configuration.
            platform_config = {
                **platform_config,
                "extra": {
                    **{key: slack[key] for key in ("allow_from", "group_allow_from") if key in slack},
                    **extra,
                },
            }
        platforms[name] = platform_config
    return {
        "platforms": platforms,
        "gateway": {"multiplex_profiles": False},
        **{
            name: settings[name]
            for name in ("telegram", "slack", "discord")
            if name in settings
        },
    }


def agent_behavior_kwargs(
    config: AgentConfig, enabled_toolsets: list[str] | None
) -> dict[str, Any]:
    """Map behavioral settings for embedded and native Hermes agent instances."""
    model = _selected_model(config)
    settings = _settings(config)
    max_tokens = model.max_tokens
    if max_tokens is None:
        max_tokens = settings.get("max_tokens")
    overrides = common_utils.without_none(
        {"temperature": model.temperature, "top_p": model.top_p}
    )
    return {
        "max_iterations": _max_turns(config) or DEFAULT_MAX_ITERATIONS,
        "enabled_toolsets": enabled_toolsets,
        "disabled_toolsets": disabled_toolsets(config) or None,
        "save_trajectories": bool(settings.get("save_trajectories", False)),
        "max_tokens": max_tokens,
        "request_overrides": overrides or None,
        "reasoning_config": settings.get("reasoning_config", {"effort": "none"}),
    }


def _validate_client_secret(
    server_name: str,
    config: McpOAuth2Config,
):
    """Resolve a Hermes OAuth client secret without retaining or logging it."""

    if config.client_secret_env is not None:
        secret = os.environ.get(config.client_secret_env)
        if not secret:
            raise ValueError(
                f"MCP server {server_name!r} authentication.client_secret_env "
                "references an unset environment variable"
            )


def _settings(config: AgentConfig) -> dict[str, Any]:
    return config.harness.settings if config.harness is not None else {}


def _selected_model(config: AgentConfig) -> AgentModelConfig:
    model = config.models.get("default")
    if model is None and len(config.models) == 1:
        model = next(iter(config.models.values()))
    if model is None:
        raise ValueError("Hermes requires a default model or exactly one model")
    return model


def _max_turns(config: AgentConfig) -> int | None:
    return config.runtime.max_turns if config.runtime is not None else None


def _api_key_env(model_config: AgentModelConfig) -> str:
    explicit = model_config.api_key_env
    if isinstance(explicit, str) and explicit:
        return explicit
    provider = str(model_config.provider or "").lower()
    default = PROVIDER_DEFAULT_API_KEY_ENV.get(provider)
    if default is None:
        raise ValueError(
            f"selected model api_key_env is required for provider {provider!r}"
        )
    return default


MESSAGING_MODEL_KEY_ENV = "FABRIC_HERMES_MESSAGING_MODEL_KEY"
MESSAGING_PROVIDER_DEFAULT_URLS = {
    "anthropic": "https://api.anthropic.com",
    "nvidia": "https://integrate.api.nvidia.com/v1",
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}


def native_model_key_env(model: AgentModelConfig, *, messaging_enabled: bool) -> str:
    """Keep an explicit model credential name separate from gateway settings."""
    if messaging_enabled:
        return MESSAGING_MODEL_KEY_ENV
    return _api_key_env(model)


def disabled_toolsets(config: AgentConfig) -> list[str]:
    return config.tools.blocked if config.tools is not None else []


def _interface_model(
    model_config: AgentModelConfig, *, messaging_enabled: bool
) -> dict[str, Any]:
    """Return the model section Hermes's own processes read from config.yaml.

    Fabric's embedded agent receives the endpoint and key as arguments; the
    gateway and dashboard read them from config.yaml. There Hermes's ``openai``
    provider ignores ``base_url``, and its ``anthropic`` provider uses it only
    for endpoints Hermes recognizes as Anthropic's (paths ending in
    ``/anthropic`` or ``/anthropic/v1``, and some hosts), sending requests to
    ``https://api.anthropic.com`` otherwise. Hermes's ``custom`` provider uses
    ``base_url`` as declared, and ``api_mode`` keeps an ``anthropic`` route on
    the Messages API. The key stays in the environment.
    """

    provider = str(model_config.provider or "").lower()
    messaging_default_url = (
        MESSAGING_PROVIDER_DEFAULT_URLS.get(provider)
        if messaging_enabled
        else None
    )
    base_url = model_config.base_url or messaging_default_url
    if base_url and (messaging_default_url or provider in {"openai", "custom", "anthropic"}):
        key_env = native_model_key_env(model_config, messaging_enabled=messaging_enabled)
        model = {
            "provider": "custom",
            "default": model_config.model,
            "base_url": base_url,
            "api_key": f"${{{key_env}}}",
        }
        if provider == "anthropic":
            model["api_mode"] = "anthropic_messages"
        return model
    return common_utils.without_none(
        {
            "provider": model_config.provider,
            "default": model_config.model,
            "base_url": model_config.base_url,
            "key_env": MESSAGING_MODEL_KEY_ENV if messaging_enabled else None,
        }
    )


def _native_auxiliary(
    settings: dict[str, Any], *, relay_enabled: bool
) -> dict[str, Any]:
    """Return the authored auxiliary-task switches for native config.yaml.

    An explicit title-generation value wins. When it is omitted, Relay-enabled
    runtimes keep title generation off because Hermes makes an extra model call
    for titles, which skews Relay telemetry.
    """
    authored = settings.get("auxiliary", {})
    auxiliary: dict[str, Any] = {}
    for task in ("title_generation", "background_review"):
        if "enabled" in authored.get(task, {}):
            auxiliary[task] = {"enabled": authored[task]["enabled"]}
    if relay_enabled and "title_generation" not in auxiliary:
        auxiliary["title_generation"] = {"enabled": False}
    return auxiliary


def build_hermes_config(
    agent_config: AgentConfig,
    *,
    workspace: str,
    relay_enabled: bool = False,
    interfaces: Collection[str] = (),
    skill_plan: SkillPlan | None = None,
) -> dict[str, Any]:
    """Return Hermes's native ``config.yaml`` settings.

    ``skills.paths`` passes through to ``skills.external_dirs`` unchecked.
    ``skills.directories`` and ``skills.bundled`` need ``skill_plan``, which
    :func:`nemo_fabric_adapters.hermes.skills.plan_skills` builds at start.
    """
    settings = _settings(agent_config)
    model_config = _selected_model(agent_config)
    blocked_toolsets = disabled_toolsets(agent_config)
    enabled_toolsets = (
        agent_config.tools.enabled if agent_config.tools is not None else None
    )

    config: dict[str, Any] = {
        "model": common_utils.without_none(
            {
                "provider": model_config.provider,
                "default": model_config.model,
                "base_url": model_config.base_url,
            }
        ),
        "agent": common_utils.without_none(
            {
                "max_turns": _max_turns(agent_config),
                "disabled_toolsets": blocked_toolsets or None,
            }
        ),
        "terminal": common_utils.without_none(
            {
                "backend": "local",
                "cwd": workspace,
                "timeout": settings.get("terminal_timeout", 60),
            }
        ),
    }

    if interfaces:
        messaging_enabled = bool(messaging_platforms(settings))
        config["model"] = _interface_model(
            model_config, messaging_enabled=messaging_enabled
        )
        if config["model"].get("provider") == "custom" and (
            base_url := config["model"].get("base_url")
        ):
            # Hermes ignores model.api_key for openrouter.ai and reads
            # OPENROUTER_API_KEY instead. Bind this route's declared key first.
            config["providers"] = {
                "custom": {
                    "base_url": base_url,
                    "key_env": native_model_key_env(
                        model_config, messaging_enabled=messaging_enabled
                    ),
                }
            }
            if api_mode := config["model"].get("api_mode"):
                # Hermes resolves the route from this entry, which sets its
                # own wire protocol; its migrations name the field transport.
                config["providers"]["custom"]["transport"] = api_mode
    if "api" in interfaces or "gateway" in interfaces:
        config["agent"]["cron_drain_timeout"] = GATEWAY_DRAIN_TIMEOUT_SECONDS
        config["agent"]["restart_drain_timeout"] = 0

    auxiliary = _native_auxiliary(settings, relay_enabled=relay_enabled)
    if auxiliary:
        config["auxiliary"] = auxiliary
    tool_search = settings.get("tools", {}).get("tool_search", {})
    if "enabled" in tool_search:
        # Hermes reads booleans as aliases for on/off, so pass values through.
        config["tools"] = {"tool_search": {"enabled": tool_search["enabled"]}}

    fake_ip_ranges = settings.get("security", {}).get("fake_ip_ranges")
    if fake_ip_ranges is not None:
        config["security"] = {"fake_ip_ranges": fake_ip_ranges}

    skills = _native_skills(agent_config, skill_plan)
    if skills:
        config["skills"] = skills

    mcp_servers = agent_config.mcp.servers if agent_config.mcp is not None else {}
    if mcp_servers:
        config["mcp_servers"] = {
            name: hermes_mcp_server_config(server, name=name)
            for name, server in sorted(mcp_servers.items())
        }

    if enabled_toolsets is not None:
        config["platform_toolsets"] = {"cli": enabled_toolsets}

    plugins = hermes_plugins.native_section(settings)
    if plugins:
        config["plugins"] = plugins

    return config


def _native_skills(
    agent_config: AgentConfig, skill_plan: SkillPlan | None
) -> dict[str, Any]:
    """Return the ``skills`` section of ``config.yaml``."""

    skills = agent_config.skills
    if skills is None:
        return {}
    if skills.directories is None and skills.bundled is None:
        # Legacy paths: passed through as configured, without checks.
        skill_dirs = [str(path) for path in skills.paths]
        return {"external_dirs": skill_dirs} if skill_dirs else {}
    if skill_plan is None or not skill_plan.structured:
        raise ValueError(
            "skills.directories and skills.bundled need a skill plan from "
            "nemo_fabric_adapters.hermes.skills.plan_skills"
        )
    section: dict[str, Any] = {}
    if skill_plan.external_dirs is not None:
        external = skill_plan.external_dirs
    else:
        external = [str(path) for path in skills.paths]
    if external:
        section["external_dirs"] = list(external)
    # skills.bundled needs no setting here: left-out bundled skills never reach
    # the home (see skills.stage_bundled), and skills.disabled would also hide
    # an external or local skill of the same name.
    return section


def write_hermes_config(
    agent_config: AgentConfig,
    hermes_home: Path,
    *,
    workspace: str,
    relay_enabled: bool = False,
    interfaces: Collection[str] = (),
    skill_plan: SkillPlan | None = None,
) -> tuple[Path, dict[str, Any]]:
    hermes_home.mkdir(parents=True, exist_ok=True)
    config = build_hermes_config(
        agent_config,
        workspace=workspace,
        relay_enabled=relay_enabled,
        interfaces=interfaces,
        skill_plan=skill_plan,
    )
    config_path = hermes_home / "config.yaml"
    settings = _settings(agent_config)
    shadowed: dict[str, list[str]] = {}
    plugins = hermes_plugins.merge_native_section(
        hermes_home, settings, shadowed=shadowed
    )
    if plugins:
        config["plugins"] = plugins
    else:
        config.pop("plugins", None)
    hermes_plugins.publish_configuration(
        hermes_home, common_utils.dump_yaml(config), settings, shadowed=shadowed
    )
    return config_path, config


def hermes_mcp_server_config(
    server: AgentMcpServerConfig, *, name: str = "configured"
) -> dict[str, Any]:
    transport = server.transport.strip().lower()
    target = os.path.expandvars(server.url).strip()

    if transport == "stdio":
        if server.authentication:
            raise ValueError(
                f"MCP server {name!r} authentication is not supported for stdio transport"
            )
        if server.custom_headers:
            raise ValueError(
                f"MCP server {name!r} custom_headers are not supported for stdio transport"
            )
        return common_utils.without_none(
            {
                "enabled": True,
                "command": target,
                "args": server.args or None,
                "env": server.env or None,
            }
        )

    result: dict[str, Any] = {
        "enabled": True,
        "url": target,
        "transport": transport,
    }
    if headers := server.custom_headers:
        common_utils.validate_http_headers(name, headers)
        result["headers"] = headers
    if authentication := server.authentication:
        if isinstance(authentication, McpServiceAccountConfig):
            raise ValueError(
                f"MCP server {name!r} service_account authentication is not supported by Hermes"
            )
        if authentication.client_name:
            raise ValueError(
                f"MCP server {name!r} authentication.client_name is not supported by Hermes"
            )
        if authentication.token_endpoint_auth_method:
            raise ValueError(
                f"MCP server {name!r} authentication.token_endpoint_auth_method is not supported by Hermes"
            )
        if "authorization_timeout_seconds" in authentication.to_mapping():
            raise ValueError(
                f"MCP server {name!r} authentication.authorization_timeout_seconds "
                "is not supported by Hermes Agent"
            )

        oauth = common_utils.without_none(
            {
                "client_id": authentication.client_id,
                "scope": authentication.scope,
                "redirect_uri": authentication.redirect_uri,
            }
        )
        if secret_env := authentication.client_secret_env:
            _validate_client_secret(name, authentication)
            oauth["client_secret"] = f"${{{secret_env}}}"
        result["auth"] = "oauth"
        result["oauth"] = oauth
    return result


def summarize_hermes_config(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": config.get("model", {}),
        "terminal": config.get("terminal", {}),
        "skill_dirs": (config.get("skills") or {}).get("external_dirs", []),
        **(
            {"skills_disabled": disabled}
            if (disabled := (config.get("skills") or {}).get("disabled"))
            else {}
        ),
        "mcp_servers": sorted((config.get("mcp_servers") or {}).keys()),
        "plugins": (config.get("plugins") or {}).get("enabled", []),
        **(
            {"plugins_disabled": disabled}
            if (disabled := (config.get("plugins") or {}).get("disabled"))
            else {}
        ),
        "platform_toolsets": config.get("platform_toolsets", {}),
        "disabled_toolsets": (config.get("agent") or {}).get("disabled_toolsets", []),
    }


def resolve_hermes_toolsets(
    agent_config: AgentConfig, config: dict[str, Any]
) -> list[str] | None:
    enabled = agent_config.tools.enabled if agent_config.tools is not None else None
    if enabled is not None:
        return enabled

    from hermes_cli.tools_config import _get_platform_tools

    return sorted(_get_platform_tools(config, "cli"))
