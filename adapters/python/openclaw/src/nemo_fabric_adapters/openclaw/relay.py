# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load NeMo Relay's OpenClaw plugin into a NeMo Fabric-owned Gateway.

The plugin (npm package ``nemo-relay-openclaw``, plugin id ``nemo-relay``) runs
inside the Gateway and rebuilds Relay telemetry from OpenClaw's hooks. It closes
a Relay session, and writes its ATIF trajectory, only when OpenClaw ends the
session or the Gateway shuts down. So ATIF is written when the runtime stops and
is not part of an invocation's ``relay_artifacts``.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
from dataclasses import dataclass
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nemo_fabric_adapter_contract import models as contract
from nemo_fabric_adapters.common import lifecycle
from nemo_fabric_adapters.common import plugins as common_plugins
from nemo_fabric_adapters.common import relay_artifacts
from nemo_fabric_adapters.common import utils as common_utils


PLUGIN_ID = "nemo-relay"
PACKAGE_NAME = "nemo-relay-openclaw"
SETTING = "relay_plugin_path"
FIELD = f"harness.settings.{SETTING}"
EMITTER = "openclaw/nemo-relay"
STATUS_METHOD = "nemoRelay.status"
MANIFEST = "openclaw.plugin.json"
# Stable plugin releases on the Relay line NeMo Fabric supports (nemo-relay <0.12).
SUPPORTED_VERSION = re.compile(r"0\.11\.(0|[1-9]\d*)")
SUPPORTED_VERSIONS = "0.11.x"
# The plugin starts its Relay host as a Gateway service; wait briefly for it.
STATUS_POLL_SECONDS = 0.25
# Child folder names OpenClaw skips when it scans a load path for plugins.
SKIPPED_CHILD_FOLDERS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".turbo",
        ".yarn",
        ".yarn-cache",
        "build",
        "coverage",
        "dist",
        "node_modules",
    }
)


logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RelayPlugin:
    """The plugin and Relay configuration loaded into one managed Gateway."""

    path: Path
    version: str
    plugin_config: dict[str, Any]
    # A TOML copy of plugin_config. The plugin reads its config from
    # openclaw.json; Harbor reads this file to find ATIF written at stop.
    config_path: Path
    atif_before: relay_artifacts.AtifSnapshot
    # The plugin's Relay status at start, reported in each invocation's output.
    status: dict[str, str] | None = None
    # Set once a turn reaches the Gateway; the plugin has no session before.
    invoked: bool = False


def enabled(context: contract.RuntimeContext) -> bool:
    return bool(context.telemetry and context.telemetry.relay_enabled)


def validate_provider(context: contract.RuntimeContext) -> None:
    telemetry = context.telemetry
    providers = telemetry.metadata.get("telemetry_providers", []) if telemetry else []
    if not isinstance(providers, list) or any(
        provider != "relay" for provider in providers
    ):
        raise lifecycle.LifecycleError(
            "openclaw_telemetry_unsupported",
            "OpenClaw supports only the relay telemetry provider",
            metadata={"field": "telemetry.providers"},
        )


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _plugin_package(settings: dict[str, Any], base_dir: Path) -> tuple[Path, str]:
    """Resolve the configured plugin folder and check its package identity."""
    configured = settings.get(SETTING)
    if not isinstance(configured, str) or not configured:
        raise lifecycle.LifecycleError(
            "openclaw_relay_plugin_required",
            f"OpenClaw Relay telemetry requires {FIELD}, the folder of an installed "
            f"{PACKAGE_NAME} {SUPPORTED_VERSIONS} package",
            metadata={"field": FIELD},
        )
    path = common_plugins.resolve_plugin_path(
        configured, base_dir, harness="openclaw", label="OpenClaw", field=FIELD
    )
    package = _read_json(path / "package.json")
    manifest = _read_json(path / "openclaw.plugin.json")
    version = package.get("version")
    if package.get("name") != PACKAGE_NAME or manifest.get("id") != PLUGIN_ID:
        raise lifecycle.LifecycleError(
            "openclaw_relay_plugin_invalid",
            f"{FIELD} must name the folder of the {PACKAGE_NAME} package",
            metadata={"field": FIELD, "path": str(path)},
        )
    if not isinstance(version, str) or not SUPPORTED_VERSION.fullmatch(version):
        raise lifecycle.LifecycleError(
            "openclaw_relay_plugin_unsupported",
            f"{PACKAGE_NAME} {version} is not supported; install {PACKAGE_NAME} "
            f"{SUPPORTED_VERSIONS}",
            metadata={
                "field": FIELD,
                "detected_version": version,
                "supported_versions": SUPPORTED_VERSIONS,
            },
        )
    return path, version


def prepare(
    payload: dict[str, Any],
    config: contract.AgentConfig,
    context: contract.RuntimeContext,
    *,
    base_dir: Path,
    env: Mapping[str, str],
) -> RelayPlugin:
    """Check the plugin and resolve NeMo Fabric's Relay configuration for it.

    ``env`` is the Gateway's environment, where the plugin's Relay host looks
    for user plugin configuration.
    """
    validate_provider(context)
    settings = config.harness.settings if config.harness else {}
    path, version = _plugin_package(settings, base_dir)
    try:
        # The plugin's Relay host merges user and project plugins.toml files
        # into the configuration, as Relay's Python API does.
        common_utils.reject_ambient_relay_plugin_config(env)
    except RuntimeError as error:
        raise lifecycle.LifecycleError(
            "openclaw_relay_ambient_config", str(error)
        ) from None
    try:
        plugin_config = common_utils.load_relay_plugin_config(
            {**payload, "config": config.to_mapping()}
        )
        # TOML has no null, which JSON metadata such as atif.extra can hold.
        # The plugin reads the JSON configuration; this copy is for discovery.
        _, config_path = common_utils.write_relay_configs(
            plugin_config=_without_nulls(plugin_config)
        )
        if config_path is None:
            raise RuntimeError("the Relay plugin configuration was not written")
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise lifecycle.LifecycleError(
            "openclaw_relay_invalid_configuration",
            f"NeMo Relay configuration is invalid: {error}",
            metadata={"field": "telemetry"},
        ) from None
    return RelayPlugin(
        path=path,
        version=version,
        plugin_config=plugin_config,
        config_path=config_path,
        atif_before=relay_artifacts.snapshot_atif_files(plugin_config),
    )


def _without_nulls(value: Any) -> Any:
    """Return a copy of a JSON value with null entries removed, for TOML."""
    if isinstance(value, dict):
        return {
            key: _without_nulls(item) for key, item in value.items() if item is not None
        }
    if isinstance(value, list):
        return [_without_nulls(item) for item in value if item is not None]
    return value


def add_to_config(result: dict[str, Any], plugin: RelayPlugin) -> None:
    """Load the plugin into a generated ``openclaw.json``.

    ``plugins.allow`` is left alone: OpenClaw loads plugins from
    ``plugins.load.paths`` without it, and an allowlist would block every other
    plugin it doesn't name.
    """
    section = result.setdefault("plugins", {})
    entries = section.setdefault("entries", {})
    if PLUGIN_ID in entries:
        raise lifecycle.LifecycleError(
            "openclaw_invalid_configuration",
            f"OpenClaw plugin id {PLUGIN_ID} is reserved for NeMo Relay telemetry "
            "while Relay is enabled",
            metadata={"field": "harness.settings.plugins"},
        )
    entries[PLUGIN_ID] = {
        "enabled": True,
        # Without conversation access the plugin receives no LLM or tool payloads.
        "hooks": {"allowConversationAccess": True},
        "config": {
            "enabled": True,
            "backend": "hooks",
            "plugins": copy.deepcopy(plugin.plugin_config),
        },
    }
    load = section.setdefault("load", {})
    load["paths"] = list(dict.fromkeys([*load.get("paths", []), str(plugin.path)]))


def check_effective_plugins(
    section: Mapping[str, Any],
    plugin: RelayPlugin,
    record: Mapping[str, Any] | None = None,
) -> None:
    """Fail unless the Gateway's plugin settings load only NeMo Fabric's Relay entry.

    ``section`` is the ``plugins`` section OpenClaw will read. With retained
    state it is merged with the agent's own ``plugins.json``, which keeps
    native fields NeMo Fabric doesn't own, so a native ``nemo-relay`` entry or
    another copy of the plugin could change what OpenClaw loads. ``record`` is
    that merge's ownership record: a retained ``nemo-relay`` value the
    generated entry would replace, such as a refusal of conversation access,
    is kept, and start fails instead of overriding it.
    """
    for leaf in (record or {}).get("leaves", []):
        path = leaf.get("path") if isinstance(leaf, dict) else None
        overrides = "shadowed" in leaf or "displaced" in leaf if path else False
        if overrides and path[:2] == ["entries", PLUGIN_ID]:
            raise lifecycle.LifecycleError(
                "openclaw_relay_plugin_conflict",
                f"Retained OpenClaw plugin settings set {'.'.join(path)}, which "
                f"NeMo Fabric's {PLUGIN_ID} entry for Relay telemetry would "
                "replace; remove that setting from the retained plugins.json "
                "to enable Relay",
                metadata={"field": FIELD, "setting": ".".join(path)},
            )
    expected: dict[str, Any] = {}
    add_to_config(expected, plugin)
    entries = section.get("entries")
    entry = entries.get(PLUGIN_ID) if isinstance(entries, dict) else None
    if entry != expected["plugins"]["entries"][PLUGIN_ID]:
        raise lifecycle.LifecycleError(
            "openclaw_relay_plugin_conflict",
            f"OpenClaw's plugin settings change the {PLUGIN_ID} entry NeMo Fabric "
            "generates for Relay telemetry; remove the other "
            f"{PLUGIN_ID} settings, which retained runtime state can hold",
            metadata={"field": FIELD},
        )
    load = section.get("load")
    paths = load.get("paths") if isinstance(load, dict) else None
    for path in paths if isinstance(paths, list) else []:
        if not isinstance(path, str):
            continue
        for root in _plugin_roots(Path(path)):
            if root == plugin.path.resolve():
                continue
            if _read_json(root / MANIFEST).get("id") == PLUGIN_ID:
                raise lifecycle.LifecycleError(
                    "openclaw_relay_plugin_conflict",
                    f"OpenClaw plugin path {path} holds another copy of the "
                    f"{PLUGIN_ID} plugin at {root}; with Relay on, NeMo Fabric "
                    f"loads only {FIELD}",
                    metadata={"field": FIELD, "path": str(root)},
                )


def _plugin_roots(path: Path) -> list[Path]:
    """Return the plugin folders OpenClaw discovers from one load path.

    A folder with a plugin manifest is a plugin; otherwise OpenClaw scans its
    child folders, one level deep, skipping the ones it treats as backups,
    disabled copies or build and tool folders.
    """
    try:
        resolved = path.resolve()
        if (resolved / MANIFEST).is_file():
            return [resolved]
        if not resolved.is_dir():
            return []
        return [
            child.resolve()
            for child in resolved.iterdir()
            if child.is_dir() and not _skipped_child_folder(child.name)
        ]
    except OSError:
        return []


def _skipped_child_folder(name: str) -> bool:
    normalized = name.strip().lower()
    return (
        not normalized
        or normalized in SKIPPED_CHILD_FOLDERS
        or normalized.endswith(".bak")
        or ".backup-" in normalized
        or ".disabled" in normalized
    )


async def verify(call: Any, *, timeout: float) -> dict[str, str]:
    """Fail start unless the plugin loaded and its Relay outputs are running.

    Returns the plugin's Relay state, with the reason when it is degraded.

    ``call`` is a Gateway method caller such as ``SessionClient.call``. The
    plugin keeps the Gateway running when its Relay host fails, so without this
    check telemetry would be lost without an error.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    listing = await _call(call, "plugins.list", timeout=timeout)
    plugin = next(
        (
            item
            for item in listing.get("plugins", [])
            if isinstance(item, dict) and item.get("id") == PLUGIN_ID
        ),
        {},
    )
    runtime = plugin.get("runtime") if isinstance(plugin.get("runtime"), dict) else {}
    if plugin.get("origin") != "config" or runtime.get("state") != "active":
        raise lifecycle.LifecycleError(
            "openclaw_relay_unavailable",
            "OpenClaw did not load the NeMo Relay plugin from "
            f"{FIELD}: {runtime.get('error') or runtime.get('state') or 'not loaded'}",
            metadata={"field": FIELD, "origin": plugin.get("origin")},
        )
    while True:
        health = await _call(
            call, STATUS_METHOD, timeout=max(deadline - loop.time(), 0.001)
        )
        state = health.get("state")
        if state != "not_initialized" or loop.time() >= deadline:
            break
        await asyncio.sleep(min(STATUS_POLL_SECONDS, deadline - loop.time()))
    outputs = health.get("outputs") if isinstance(health.get("outputs"), dict) else {}
    reason = str(health.get("lastError") or state or "unknown")[-2000:]
    if (
        state not in {"ready", "degraded"}
        or health.get("initializedPluginHost") is not True
        or any(value == "degraded" for value in outputs.values())
    ):
        raise lifecycle.LifecycleError(
            "openclaw_relay_unavailable",
            f"NeMo Relay telemetry is not running in OpenClaw: {reason}",
            metadata={"state": state, "outputs": outputs},
        )
    if state == "degraded":
        # For example, a warning about system policy merged into the config.
        logger.warning("NeMo Relay in OpenClaw reported a warning: %s", reason)
        return {"state": state, "reason": reason}
    return {"state": str(state)}


async def _call(call: Any, method: str, *, timeout: float) -> dict[str, Any]:
    try:
        return await call(method, {}, timeout=timeout)
    except lifecycle.LifecycleError as error:
        if error.code != "session_incompatible":
            raise
    # The plugin registers its status method only after it reads its
    # configuration, so a missing method usually means rejected configuration.
    detail = (
        "; the plugin may have rejected its configuration, so check the Gateway log"
        if method == STATUS_METHOD
        else ""
    )
    raise lifecycle.LifecycleError(
        "openclaw_relay_unavailable",
        f"OpenClaw Gateway did not answer {method}{detail}",
        metadata={"method": method},
    ) from None


def output(plugin: RelayPlugin) -> dict[str, Any]:
    """Return the invocation output blocks for Relay.

    ATIF is left out: it is finalized only when the Gateway stops.
    """
    return {
        "relay_runtime": {
            "enabled": True,
            "emitter": EMITTER,
            "plugin_path": str(plugin.path),
            "plugin_version": plugin.version,
            "plugin_config_path": str(plugin.config_path),
            **({"status": dict(plugin.status)} if plugin.status else {}),
        },
        "relay_artifacts": [
            artifact
            for artifact in common_utils.collect_relay_artifacts(plugin.plugin_config)
            if artifact.get("kind") != "atif"
        ],
    }


async def check_atif_after_stop(plugin: RelayPlugin) -> None:
    """Warn when a Gateway that served turns left no new ATIF trajectory."""
    if not plugin.invoked or not relay_artifacts.expects_local_atif(
        plugin.plugin_config
    ):
        return
    if await relay_artifacts.wait_for_finalized_atif(
        plugin.plugin_config, plugin.atif_before, timeout_seconds=0
    ):
        return
    directories = sorted(
        {
            str(component["config"]["atif"].get("output_directory"))
            for component in plugin.plugin_config.get("components", [])
            if isinstance(component, dict)
            and component.get("kind") == "observability"
            and isinstance(component.get("config"), dict)
            and isinstance(component["config"].get("atif"), dict)
            and component.get("enabled", True) is not False
            and component["config"]["atif"].get("enabled")
        }
    )
    logger.warning(
        "OpenClaw stopped without writing a NeMo Relay ATIF trajectory to %s; the "
        "Gateway may have been stopped before the plugin finished",
        ", ".join(directories),
    )
