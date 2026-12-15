# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the small, supported subset of Freehand's native settings."""

from __future__ import annotations

import json
import math

from nemo_fabric_adapters.common.lifecycle import LifecycleError


SETTING_BOUNDS = {
    "capture_native_artifacts": (None, None, "boolean"),
    "native_artifact_max_bytes": (0, None, "integer"),
    "native_artifact_timeout_s": (0, None, "number"),
    "bash_timeout_s": (1, 86400, "integer"),
    "tool_output_max_chars": (1, None, "integer"),
    "request_max_retries": (0, 100, "integer"),
    "stream_max_retries": (0, 100, "integer"),
    "stream_idle_timeout_ms": (1, None, "integer"),
    "retry_budget_s": (0, None, "number"),
    "unbounded_connection_retries": (None, None, "boolean"),
}


def model_settings(model):
    settings = dict(model.settings or {})
    if model.extensions or set(settings) - {
        "auth",
        "reasoning_effort",
        "service_tier",
        "context_window",
        "request_extra",
        "stream",
    }:
        raise LifecycleError(
            "freehand_unsupported_model_config", "Unsupported Freehand model setting"
        )
    auth = settings.get(
        "auth",
        "none"
        if model.provider in ("openai-chat", "openai-responses")
        and model.base_url
        and not model.api_key_env
        else "api_key",
    )
    if auth not in ("api_key", "none") or (
        auth == "none" and model.provider == "anthropic"
    ):
        raise LifecycleError(
            "freehand_invalid_auth",
            "Use API-key authentication or an unauthenticated OpenAI-compatible endpoint",
        )
    if "reasoning_effort" in settings and (
        not isinstance(settings["reasoning_effort"], str)
        or not settings["reasoning_effort"]
    ):
        raise LifecycleError(
            "freehand_invalid_model_setting",
            "reasoning_effort must be a nonempty string",
        )
    if "service_tier" in settings and (
        model.provider != "openai-responses"
        or (
            settings["service_tier"] is not None
            and (
                not isinstance(settings["service_tier"], str)
                or not settings["service_tier"]
            )
        )
    ):
        raise LifecycleError(
            "freehand_invalid_model_setting",
            "service_tier requires Responses and a nonempty string or null",
        )
    window = settings.get("context_window")
    if window is not None and (
        type(window) not in (int, float)
        or not math.isfinite(window)
        or window != int(window)
        or window < 1
    ):
        raise LifecycleError(
            "freehand_invalid_model_setting",
            "context_window must be a positive integer or null",
        )
    if window is not None:
        settings["context_window"] = int(window)
    if "stream" in settings and type(settings["stream"]) is not bool:
        raise LifecycleError(
            "freehand_invalid_model_setting", "stream must be a boolean"
        )
    extra = settings.get("request_extra")
    if "request_extra" in settings:
        if model.provider != "openai-chat" or (
            extra is not None and not isinstance(extra, dict)
        ):
            raise LifecycleError(
                "freehand_invalid_model_setting",
                "request_extra requires Chat Completions and an object or null",
            )
        reserved = {"model", "messages", "tools", "stream"}
        if model.max_tokens is not None:
            reserved.update(("max_tokens", "max_completion_tokens"))
        if settings.get("reasoning_effort") is not None:
            reserved.update(("reasoning", "thinking", "enable_thinking"))
        reserved.update(
            key
            for key, value in {
                "temperature": model.temperature,
                "top_p": model.top_p,
                "reasoning_effort": settings.get("reasoning_effort"),
            }.items()
            if value is not None
        )
        if extra and reserved.intersection(extra):
            raise LifecycleError(
                "freehand_conflicting_model_setting",
                "request_extra conflicts with configured model fields or native conversation/tool ownership",
            )
        try:
            json.dumps(extra, allow_nan=False)
        except (TypeError, ValueError):
            raise LifecycleError(
                "freehand_invalid_model_setting",
                "request_extra must contain finite JSON values",
            ) from None
    return {**settings, "auth": auth}


def harness_settings(config):
    settings = dict(config.harness.settings) if config.harness else {}
    for key, value in settings.items():
        if key == "compaction":
            try:
                from freehand.runtime.compaction import validate

                validate(value)
            except ImportError:
                raise LifecycleError(
                    "freehand_not_installed",
                    "Install the Freehand harness to use native compaction",
                ) from None
            except ValueError:
                raise LifecycleError(
                    "freehand_invalid_harness_setting",
                    "Invalid native compaction configuration",
                ) from None
            continue
        if key == "shell_environment_policy":
            shell_policy(value)
            continue
        bounds = SETTING_BOUNDS.get(key)
        if bounds is None:
            raise LifecycleError(
                "freehand_unsupported_harness_setting",
                "Unsupported Freehand harness setting",
            )
        low, high, kind = bounds
        if value is None and key == "retry_budget_s":
            continue
        valid_type = (
            type(value) is bool
            if kind == "boolean"
            else (
                type(value) in (int, float)
                and math.isfinite(value)
                and value == int(value)
            )
            if kind == "integer"
            else type(value) in (int, float)
        )
        if not valid_type or (
            kind != "boolean"
            and (
                not math.isfinite(value)
                or value < low
                or (high is not None and value > high)
            )
        ):
            raise LifecycleError(
                "freehand_invalid_harness_setting",
                f"Invalid native setting: {key}",
                metadata={"field": f"harness.settings.{key}"},
            )
        if kind == "integer":
            settings[key] = int(value)
    return settings


def shell_policy(value):
    if value is None:
        return
    valid = isinstance(value, dict) and not set(value) - {
        "inherit",
        "ignore_default_excludes",
        "exclude",
        "include_only",
        "set",
    }
    if valid:
        valid = value.get("inherit", "all") in ("all", "core", "none")
        valid = valid and type(value.get("ignore_default_excludes", True)) is bool
        for key in ("exclude", "include_only"):
            patterns = value.get(key, [])
            valid = (
                valid
                and isinstance(patterns, list)
                and all(isinstance(p, str) for p in patterns)
            )
        assignments = value.get("set", {})
        valid = valid and isinstance(assignments, dict)
        if isinstance(assignments, dict):
            valid = (
                valid
                and all(
                    isinstance(k, str)
                    and k
                    and "=" not in k
                    and "\0" not in k
                    and isinstance(v, str)
                    and "\0" not in v
                    for k, v in assignments.items()
                )
                and not {"FREEHAND_HOME", "FREEHAND_SESSION"}.intersection(assignments)
            )
    if not valid:
        raise LifecycleError(
            "freehand_invalid_harness_setting",
            "Invalid shell_environment_policy; native session paths are adapter-owned",
        )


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
