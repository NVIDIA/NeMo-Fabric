# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare Hermes' optional NeMo Relay integration."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version
from pathlib import Path
import re
from typing import Any

from nemo_fabric_adapter_contract.models import RuntimeContext
from nemo_fabric_adapters.common.relay_version import validate_atif_options
import nemo_fabric_adapters.common.utils as common_utils


# Hermes selects the generated Relay TOML through this path. Clear stale
# exporter flags from earlier Hermes versions before starting a new runtime.
HERMES_RELAY_ENV_NAMES = (
    "HERMES_NEMO_RELAY_PLUGINS_TOML",
    "HERMES_NEMO_RELAY_ATIF_ENABLED",
    "HERMES_NEMO_RELAY_ATOF_ENABLED",
)


def finalize_hermes_relay_session(session_id: str) -> None:
    """Finalize one Relay session through the installed Hermes lifecycle API."""
    try:
        from hermes_cli.lifecycle import finalize_session
    except ModuleNotFoundError as error:
        if error.name != "hermes_cli.lifecycle":
            raise
        # Hermes 0.19 exposes the same finalization boundary as a plugin hook.
        from hermes_cli.plugins import invoke_hook

        invoke_hook("on_session_finalize", session_id=session_id, platform="fabric")
    else:
        finalize_session(session_id=session_id, platform="fabric")
    from nemo_relay import subscribers

    # Relay enqueues subscriber work; the ATIF file is written by one, so wait for it.
    subscribers.flush()


def finalize_native_relay_segment(session_id: str) -> None:
    """Export a native API turn without firing conversation-end plugin hooks."""
    from agent import relay_runtime
    from nemo_relay import subscribers

    relay_runtime.SESSION_COORDINATOR.finalize_conversation(
        profile_key=relay_runtime.current_profile_key(), session_id=session_id
    )
    subscribers.flush()


def validate_hermes_telemetry_provider(runtime_context: RuntimeContext) -> None:
    telemetry = runtime_context.telemetry
    providers = telemetry.metadata.get("telemetry_providers", []) if telemetry else []
    if any(provider != "relay" for provider in providers):
        raise ValueError("only relay telemetry is supported for Hermes")


# Hermes v0.22.5 uses Relay 0.10; v0.22.7 uses Relay 0.11. Keep both
# supported release lines available to existing Hermes environments.
_STABLE_RELAY_VERSION = re.compile(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(\d+)(?:\+\S+)?")


def validate_hermes_relay_compatibility() -> tuple[int, int, int]:
    """Reject Hermes/Relay combinations that cannot activate Fabric telemetry."""
    try:
        relay_version = version("nemo-relay")
    except PackageNotFoundError as error:
        raise RuntimeError(
            "Hermes Relay telemetry requires nemo-relay 0.10 or 0.11; install the Hermes "
            "adapter's relay extra in the Hermes environment"
        ) from error
    match = _STABLE_RELAY_VERSION.fullmatch(relay_version)
    installed = (int(match[1]), int(match[2]), int(match[3])) if match else None
    if installed is None or not (0, 10, 0) <= installed < (0, 12, 0):
        raise RuntimeError(
            f"Hermes Relay telemetry requires nemo-relay 0.10 or 0.11; found {relay_version}"
        )

    try:
        from agent import relay_runtime
    except ImportError as error:
        raise RuntimeError(
            "Hermes Relay telemetry requires a Hermes Agent checkout with "
            "Relay 0.10 or 0.11 support; see the NeMo Fabric Hermes installation guide"
        ) from error
    if not callable(getattr(relay_runtime, "resolve_plugin_sources", None)):
        raise RuntimeError(
            "Installed Hermes Agent does not support Relay telemetry; "
            "use the Hermes checkout in `just install-hermes-agent` or a "
            "compatible upstream release"
        )

    return installed


def load_hermes_relay_plugin_config(
    relay_version: tuple[int, int, int],
) -> dict[str, Any]:
    """Read and validate Relay config before changing the Hermes home."""

    hermes_plugin_config = common_utils.read_relay_plugin_config()
    validate_atif_options(relay_version, hermes_plugin_config)
    return hermes_plugin_config


def write_hermes_relay_plugin_config(
    hermes_plugin_config: dict[str, Any], payload: dict[str, Any]
) -> Path:
    """Stage the prepared config using the selected Hermes home."""

    common_utils.reject_ambient_relay_plugin_config()
    common_utils.normalize_relay_output_dirs(hermes_plugin_config, payload)
    for component in hermes_plugin_config.get("components", []):
        if component.get("kind") != "observability":
            continue
        observability = component.get("config")
        if not isinstance(observability, dict):
            continue

        # Fabric finalizes Hermes' Relay session after every invocation. Each
        # finalization reinitializes Relay for the next turn, so a file sink
        # cannot overwrite the runtime-scoped artifact it created previously.
        for sink in (observability.get("atof") or {}).get("sinks") or []:
            if isinstance(sink, dict) and sink.get("type") == "file":
                if sink.get("mode") == "overwrite":
                    sink["mode"] = "append"
    _, plugin_config_path = common_utils.write_relay_configs(
        plugin_config=hermes_plugin_config
    )
    if plugin_config_path is None:
        raise RuntimeError("Hermes Relay plugin configuration was not generated")
    return plugin_config_path
