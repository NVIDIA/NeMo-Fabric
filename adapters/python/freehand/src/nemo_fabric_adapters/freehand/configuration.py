# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the small, supported subset of Freehand's native settings."""

from __future__ import annotations

import math

from nemo_fabric_adapters.common.lifecycle import LifecycleError


SETTING_BOUNDS = {
    "bash_timeout_s": (1, 86400, "integer"),
    "tool_output_max_chars": (1, 1000000, "integer"),
    "request_max_retries": (0, 100, "integer"),
    "retry_budget_s": (0, 86400, "number"),
}


def harness_settings(config):
    settings = config.harness.settings if config.harness else {}
    for key, value in settings.items():
        bounds = SETTING_BOUNDS.get(key)
        if bounds is None:
            raise LifecycleError(
                "freehand_unsupported_harness_setting",
                "Unsupported Freehand harness setting",
            )
        low, high, kind = bounds
        valid_type = (
            type(value) is int if kind == "integer" else type(value) in (int, float)
        )
        if not valid_type or not math.isfinite(value) or not low <= value <= high:
            raise LifecycleError(
                "freehand_invalid_harness_setting",
                f"{key} must be a finite {kind} between {low} and {high}",
                metadata={"field": f"harness.settings.{key}"},
            )
    return dict(settings)


def bash_enabled(config):
    tools = config.tools
    if tools is None:
        return True
    if tools.definitions or tools.extensions:
        raise LifecycleError(
            "freehand_unsupported_tools",
            "Custom tool definitions and tool extensions are unsupported",
        )
    if set((tools.enabled or []) + tools.blocked) - {"bash"}:
        raise LifecycleError(
            "freehand_unknown_tool", "Freehand exposes only the bash tool"
        )
    return (
        tools.enabled is None or "bash" in tools.enabled
    ) and "bash" not in tools.blocked
