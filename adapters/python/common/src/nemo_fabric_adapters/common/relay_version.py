# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Supported NeMo Relay versions for Python adapters."""

from __future__ import annotations

from typing import Any

RELAY_MINIMUM_VERSION = (0, 11, 0)
RELAY_MAXIMUM_VERSION = (0, 12, 0)
RELAY_CLI_MINIMUM_VERSION = (1, 0, 0)
RELAY_CLI_MAXIMUM_VERSION = (1, 1, 0)
RELAY_CLI_SUPPORTED_RANGE = ">=1.0.0,<1.1.0"


def is_supported_relay_version(version: tuple[int, int, int]) -> bool:
    """Check the range of an already parsed stable Relay release."""
    return RELAY_MINIMUM_VERSION <= version < RELAY_MAXIMUM_VERSION


def is_supported_relay_cli_version(version: tuple[int, int, int]) -> bool:
    """Check the range of an already parsed stable Relay CLI release."""
    return RELAY_CLI_MINIMUM_VERSION <= version < RELAY_CLI_MAXIMUM_VERSION


class RelayAtifOptionsUnsupported(ValueError):
    """The selected Relay release cannot apply ATIF field overrides."""


def validate_atif_options(
    version: tuple[int, int, int], plugin_config: dict[str, Any]
) -> None:
    """Prevent older exporters from ignoring explicit ATIF field choices."""
    if version >= RELAY_MINIMUM_VERSION:
        return
    for component in plugin_config.get("components") or []:
        if (
            not isinstance(component, dict)
            or component.get("kind") != "observability"
            or component.get("enabled") is False
        ):
            continue
        config = component.get("config")
        if not isinstance(config, dict):
            continue
        atif = config.get("atif")
        if (
            isinstance(atif, dict)
            and atif.get("enabled")
            and any(
                atif.get(field) is not None
                for field in ("include_observed_events", "include_llm_requests")
            )
        ):
            installed = ".".join(map(str, version))
            raise RelayAtifOptionsUnsupported(
                "ATIF include_observed_events and include_llm_requests require "
                f"NeMo Relay >=0.11.0; the selected release is {installed}"
            )
