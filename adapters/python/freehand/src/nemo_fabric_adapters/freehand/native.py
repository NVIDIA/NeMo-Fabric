# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility boundary for the pinned Freehand 0.1.2 runtime."""

from __future__ import annotations

import math
import os

from freehand.runtime.agent import Agent
from freehand.runtime.providers import Anthropic, Chat, Responses
from freehand.runtime import providers

from nemo_fabric_adapters.freehand.transport import (
    protect_anthropic_client,
    protect_opener,
)


def _finite(value):
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


# These transport hooks are internal to the pinned FreeHand release. Protect
# model credentials while retaining the native providers and request handling.
_native_opener = getattr(
    providers, "_fabric_native_opener", providers._abortable_opener
)
providers._fabric_native_opener = _native_opener


def _credential_safe_opener(tracker):
    # Preserve FreeHand's socket tracking/cancellation. The pinned release has
    # no opener option, so attach the policies at its existing transport hook.
    return protect_opener(_native_opener(tracker))


providers._abortable_opener = _credential_safe_opener

_native_anthropic_client = getattr(
    providers, "_fabric_anthropic_client", providers.anthropic_client
)
providers._fabric_anthropic_client = _native_anthropic_client


def _credential_safe_anthropic_client(api_key, base_url, *args, **kwargs):
    return protect_anthropic_client(
        _native_anthropic_client(api_key, base_url, *args, **kwargs), base_url
    )


providers.anthropic_client = _credential_safe_anthropic_client


class ObservedChat(Chat):
    def body(self, agent):
        body = super().body(agent)
        # When bash is disabled, omit the empty tool list for providers that
        # reject tools=[]; keep FreeHand's request construction otherwise.
        if not body["tools"]:
            body.pop("tools")
        return body

    @staticmethod
    def usage(value):
        # Native Chat parsing casts counters and cost before account() runs.
        # Sanitize only optional usage, preserving the reply and valid values.
        value = dict(value) if isinstance(value, dict) else {}
        for name in ("prompt_tokens_details", "completion_tokens_details"):
            details = value.get(name)
            value[name] = dict(details) if isinstance(details, dict) else {}
        groups = (
            (value, ("prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens")),
            (value["prompt_tokens_details"], ("cached_tokens", "cache_write_tokens")),
            (value["completion_tokens_details"], ("reasoning_tokens",)),
        )
        for counters, names in groups:
            for name in names:
                if type(counters.get(name)) is not int or counters[name] < 0:
                    counters[name] = None
        cost = value.get("cost")
        if type(cost) not in (int, float) or cost < 0 or not _finite(cost):
            value.pop("cost", None)
        # Native missing counters become zero; keep public unknowns distinct.
        result = Chat.usage(value)
        if type(value.get("prompt_tokens")) is not int:
            result["input_tokens"] = None
        if type(value.get("completion_tokens")) is not int:
            result["output_tokens"] = None
        details = value.get("prompt_tokens_details") or {}
        if (
            type(details.get("cached_tokens")) is not int
            and type(value.get("prompt_cache_hit_tokens")) is not int
        ):
            result["input_tokens_details"]["cached_tokens"] = None
        return result


class FabricResponses(Responses):
    def body(self, agent, plan):
        body = super().body(agent, plan)
        # Apply the same empty-tool compatibility rule to the Responses API.
        if not body["tools"]:
            body.pop("tools")
        return body


class FabricAnthropic(Anthropic):
    def params(self, agent):
        params = super().params(agent)
        # Apply the same empty-tool compatibility rule to the Anthropic API.
        if not params["tools"]:
            params.pop("tools")
        return params


class FabricAgent(Agent):
    """Retain native context while observing only invocation-local usage."""

    # Enforce Fabric's global bash policy both when advertising tools and when
    # executing a call. Enabled bash retains FreeHand's native behavior.
    @property
    def tools(self):
        return super().tools if getattr(self, "bash_enabled", True) else []

    def tool_bash(self, args, k):
        if not getattr(self, "bash_enabled", True):
            return "bash: blocked by Fabric tool policy"
        return super().tool_bash(args, k)

    def reset_usage(self):
        # Each Fabric invocation gets separate totals without resetting the
        # native conversation. Missing or invalid usage is reported as unknown.
        self.usage_totals = {
            "input_tokens": 0,
            "cached_input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
        }
        self.usage_known = dict.fromkeys(self.usage_totals, True)
        self.observed_calls = 0

    def start(self):
        # FreeHand owns startup and the agent loop; substitute only the provider
        # subclasses needed for request compatibility and usage observation.
        resumed = super().start()
        if self.provider.name == "openai-chat":
            self.provider = ObservedChat()
        elif self.provider.name == "openai-responses":
            self.provider = FabricResponses()
        elif self.provider.name == "anthropic":
            self.provider = FabricAnthropic()
        self.reset_usage()
        return resumed

    def credentials(self, force_refresh=False):
        # Honor Fabric's explicit auth mode rather than falling back to the
        # user's saved FreeHand credentials or interactive sign-in.
        if self.cfg["auth"] == "none":
            return None, "none"
        # API-key mode must never fall back to the user's saved sign-in/keys.
        key = os.environ.get(self.cfg["api_key_env"])
        if not key:
            raise RuntimeError("The configured model credential is unavailable")
        return key, "api_key"

    def account(self, response):
        # Observe usage across model calls in this invocation, then let FreeHand
        # update its own meter. Optional usage must not discard a valid answer.
        usage = response.get("usage") or {}
        values = {
            "input_tokens": usage.get("input_tokens"),
            "cached_input_tokens": (usage.get("input_tokens_details") or {}).get(
                "cached_tokens"
            ),
            "output_tokens": usage.get("output_tokens"),
            # Only provider-reported cost is normalized. Native price-table
            # calculations remain available to Freehand's own status meter.
            "cost_usd": usage.get("cost_usd"),
        }
        for name, value in values.items():
            valid = (
                type(value) in (int, float)
                if name == "cost_usd"
                else type(value) is int
            )
            if not valid or value < 0 or not _finite(value):
                self.usage_known[name] = False
            else:
                self.usage_totals[name] += value
        self.observed_calls += 1
        # Keep unrepresentable provider counters out of the native meter too.
        # The response and its answer/history remain unchanged.
        meter_usage = dict(usage)
        for name in ("input_tokens_details", "output_tokens_details"):
            meter_usage[name] = dict(usage.get(name) or {})
        for counters in (
            meter_usage,
            meter_usage["input_tokens_details"],
            meter_usage["output_tokens_details"],
        ):
            for name, value in counters.items():
                if type(value) in (int, float) and not _finite(value):
                    counters[name] = None
        super().account({**response, "usage": meter_usage})
