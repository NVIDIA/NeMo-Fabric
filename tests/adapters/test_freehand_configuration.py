# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from nemo_fabric_adapter_contract import models as contract
from nemo_fabric_adapters.common.lifecycle import LifecycleError
from nemo_fabric_adapters.freehand.configuration import harness_settings


@pytest.mark.parametrize(
    "provider,settings",
    [
        ("anthropic", {"auth": "none"}),
        ("openai-chat", {"service_tier": "priority"}),
        ("openai-responses", {"request_extra": {}}),
        ("openai-chat", {"request_extra": {"tools": []}}),
        ("openai-chat", {"request_extra": {"model": "other"}}),
        ("openai-chat", {"request_extra": {"temperature": 1}}),
        ("openai-chat", {"request_extra": {"max_tokens": 1}}),
        ("openai-chat", {"reasoning_effort": ""}),
        ("openai-chat", {"context_window": True}),
    ],
)
def test_model_setting_rejections_match_descriptor(provider, settings):
    import json
    from pathlib import Path
    from jsonschema import Draft202012Validator
    from nemo_fabric_adapters.freehand.configuration import model_settings

    value = {
        "provider": provider,
        "model": "fixture-model",
        "base_url": "https://example.test/v1",
        "api_key_env": "KEY",
        "temperature": 0.5,
        "max_tokens": 10,
        "settings": settings,
    }
    # Sampling is Chat-only, so omit it when testing other protocols.
    if provider != "openai-chat":
        value.pop("temperature")
    config = contract.AgentConfig.from_mapping({"models": {"default": value}})
    with pytest.raises(LifecycleError):
        model_settings(config.models["default"])
    root = Path(__file__).resolve().parents[2]
    descriptor = json.loads(
        (root / "adapters/python/freehand/freehand.fabric-adapter.json").read_text()
    )
    assert not Draft202012Validator(descriptor["model_schema"]).is_valid(value)


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"capture_native_artifacts": True},
        {"capture_native_artifacts": False},
        {"bash_timeout_s": 1},
        {"tool_output_max_chars": 100},
        {"tool_output_max_chars": 1000001},
        {"request_max_retries": 0},
        {"retry_budget_s": 0.5},
        {"retry_budget_s": None},
        {"retry_budget_s": 100000},
        {"stream_max_retries": 0},
        {"stream_idle_timeout_ms": 900000},
        {"unbounded_connection_retries": True},
        {"unbounded_connection_retries": False},
    ],
)
def test_supported_settings(settings):
    config = contract.AgentConfig(
        harness=contract.AgentHarnessConfig(settings=settings)
    )
    assert harness_settings(config) == settings


@pytest.mark.parametrize(
    "settings",
    [
        {"bash_timeout_s": 0},
        {"bash_timeout_s": True},
        {"tool_output_max_chars": 0},
        {"request_max_retries": 101},
        {"request_max_retries": 1.5},
        {"retry_budget_s": -1},
        {"unknown": True},
        {"unbounded_connection_retries": 1},
        {"stream_idle_timeout_ms": 0},
        {"stream_max_retries": 101},
    ],
)
def test_unsupported_settings(settings):
    config = contract.AgentConfig(
        harness=contract.AgentHarnessConfig(settings=settings)
    )
    with pytest.raises(LifecycleError):
        harness_settings(config)


@pytest.mark.parametrize(
    "options,allowed",
    [
        ({}, True),
        ({"enabled": ["bash"]}, True),
        ({"enabled": []}, False),
        ({"blocked": ["bash"]}, False),
    ],
)
def test_native_tool_policy(options, allowed):
    from nemo_fabric_adapters.freehand.configuration import bash_enabled

    config = contract.AgentConfig(tools=contract.AgentToolsConfig(**options))
    assert bash_enabled(config) is allowed


def test_unknown_tool_is_rejected():
    from nemo_fabric_adapters.freehand.configuration import bash_enabled

    config = contract.AgentConfig(tools=contract.AgentToolsConfig(enabled=["read"]))
    with pytest.raises(LifecycleError, match="only the bash"):
        bash_enabled(config)


@pytest.mark.parametrize(
    "key",
    [
        "bash_timeout_s",
        "tool_output_max_chars",
        "request_max_retries",
        "stream_max_retries",
        "stream_idle_timeout_ms",
    ],
)
def test_integral_json_numbers_are_normalized(key):
    config = contract.AgentConfig(
        harness=contract.AgentHarnessConfig(settings={key: 1.0})
    )
    result = harness_settings(config)
    assert type(result[key]) is int
    assert config.harness.settings[key] == 1.0


@pytest.mark.parametrize(
    "key", ["reasoning", "thinking", "enable_thinking", "reasoning_effort"]
)
def test_native_reasoning_aliases_cannot_override_explicit_effort(key):
    from nemo_fabric_adapters.freehand.configuration import model_settings

    model = contract.AgentModelConfig(
        provider="openai-chat",
        model="fixture",
        settings={
            "reasoning_effort": "high",
            "request_extra": {key: {"effort": "none"}},
        },
    )
    with pytest.raises(LifecycleError) as error:
        model_settings(model)
    assert error.value.code == "freehand_conflicting_model_setting"


def test_integral_context_window_is_normalized():
    from nemo_fabric_adapters.freehand.configuration import model_settings

    model = contract.AgentModelConfig(
        provider="openai-chat", model="fixture", settings={"context_window": 4096.0}
    )
    assert type(model_settings(model)["context_window"]) is int


@pytest.mark.parametrize("provider", ["openai-chat", "openai-responses", "anthropic"])
@pytest.mark.parametrize("auth", [None, "none", "api_key"])
@pytest.mark.parametrize("key", [None, "MODEL_API_KEY"])
def test_auth_inference_matches_metadata_admission(provider, auth, key):
    import json
    from pathlib import Path
    from jsonschema import Draft202012Validator
    from nemo_fabric_adapters.freehand.configuration import model_settings

    value = {
        "provider": provider,
        "model": "fixture",
        "base_url": "http://model.example/v1",
    }
    if key is not None:
        value["api_key_env"] = key
        value["base_url"] = "https://model.example/v1"
    if auth is not None:
        value["settings"] = {"auth": auth}
    expected = auth or (
        "none" if provider != "anthropic" and key is None else "api_key"
    )
    valid = not (expected == "none" and provider == "anthropic") and not (
        expected == "api_key" and key is None
    )
    root = Path(__file__).resolve().parents[2]
    descriptor = json.loads(
        (root / "adapters/python/freehand/freehand.fabric-adapter.json").read_text()
    )
    assert Draft202012Validator(descriptor["model_schema"]).is_valid(value) is valid
    model = contract.AgentModelConfig.from_mapping(value)
    if provider == "anthropic" and auth == "none":
        with pytest.raises(LifecycleError):
            model_settings(model)
    else:
        assert model_settings(model)["auth"] == expected
