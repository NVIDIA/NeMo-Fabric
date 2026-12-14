# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete public Fabric model configuration at the Harbor boundary."""

import importlib
import json

import pytest


pytestmark = pytest.mark.usefixtures("requires_harbor")


@pytest.fixture(params=["nemo_fabric.integrations.harbor.fabric_agent"])
def implementation(request):
    return importlib.import_module(request.param)


@pytest.fixture
def pi_model():
    return {
        "provider": "openai",
        "model": "example/custom-model",
        "api_key_env": "MODEL_API_KEY",
        "base_url": "https://model.example.test/v1",
        "api": "openai-completions",
        "context_window": 32768,
        "max_tokens": 2048,
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "reasoning": False,
        "input": ["text"],
    }


@pytest.mark.parametrize("typed_model", [False, True])
def test_complete_pi_model_round_trip(implementation, pi_model, tmp_path, typed_model):
    from nemo_fabric import ModelConfig
    from nemo_fabric.integrations.harbor.models import FabricRunPayload

    agent = implementation.FabricAgent(
        logs_dir=tmp_path,
        fabric_adapter_id="nvidia.fabric.pi",
        fabric_model_config=ModelConfig.from_mapping(pi_model)
        if typed_model
        else pi_model,
        extra_env={"MODEL_API_KEY": "sentinel-secret"},
    )
    payload = FabricRunPayload.model_validate_json(
        agent._build_spec("test").model_dump_json()
    )
    assert payload.config.models["default"].to_mapping() == pi_model
    assert agent.options.fabric_model_config == pi_model
    assert agent.to_agent_info().model_info.model_dump() == {
        "name": pi_model["model"],
        "provider": pi_model["provider"],
    }
    assert "sentinel-secret" not in payload.model_dump_json()
    assert "sentinel-secret" not in repr(agent._host_execution)
    assert pi_model["api"] == "openai-completions"


def test_normalized_sampling_round_trip(implementation, tmp_path):
    model = {
        "provider": "openai",
        "model": "gpt-4.1",
        "temperature": 0.25,
        "top_p": 0.8,
        "max_tokens": 1024,
    }
    agent = implementation.FabricAgent(
        logs_dir=tmp_path,
        fabric_adapter_id="nvidia.fabric.hermes",
        fabric_model_config=model,
    )
    assert agent._build_spec("test").config.models["default"].to_mapping() == model


@pytest.mark.parametrize(
    "field,value",
    [
        ("api", "unknown-protocol"),
        ("context_window", 0),
        ("unknown_extension", True),
        ("max_tokens", -1),
        ("top_p", 1.1),
        ("settings", {"api": "openai-completions"}),
        ("api_key", "sentinel-secret"),
        ("api_key_env", "MODEL_DSN"),
    ],
)
def test_invalid_model_fails_preflight(implementation, pi_model, field, value):
    pi_model[field] = value
    with pytest.raises(ValueError) as exc:
        implementation.FabricAgent.preflight(
            kwargs={
                "fabric_adapter_id": "nvidia.fabric.pi",
                "fabric_model_config": pi_model,
            }
        )
    assert "sentinel-secret" not in str(exc.value)


@pytest.mark.parametrize(
    "option,value",
    [
        ("fabric_model_provider", "anthropic"),
        ("fabric_model_settings", {"unsupported": True}),
        ("fabric_model_base_url", "https://other.example.test/v1"),
        ("fabric_model_api_key_env", "OTHER_API_KEY"),
    ],
)
def test_conflicting_alias_fails_preflight(implementation, pi_model, option, value):
    with pytest.raises(ValueError, match="conflict"):
        implementation.FabricAgent.preflight(
            kwargs={
                "fabric_adapter_id": "nvidia.fabric.pi",
                "fabric_model_config": pi_model,
                option: value,
            }
        )


def test_matching_model_and_aliases_are_accepted(implementation, pi_model, tmp_path):
    agent = implementation.FabricAgent(
        logs_dir=tmp_path,
        fabric_adapter_id="nvidia.fabric.pi",
        fabric_model_config=pi_model,
        model_name=pi_model["model"],
        fabric_model_provider=pi_model["provider"],
        fabric_model_base_url=pi_model["base_url"],
        fabric_model_api_key_env=pi_model["api_key_env"],
    )
    assert agent._build_spec("test").config.models["default"].to_mapping() == pi_model


def test_conflicting_model_fails_before_execution(implementation, pi_model, tmp_path):
    with pytest.raises(ValueError, match="conflict"):
        implementation.FabricAgent(
            logs_dir=tmp_path,
            model_name="other-model",
            fabric_adapter_id="nvidia.fabric.pi",
            fabric_model_config=pi_model,
        )


def test_external_model_requires_metadata(implementation, pi_model):
    with pytest.raises(ValueError, match="descriptor"):
        implementation.FabricAgent.preflight(
            kwargs={
                "fabric_adapter_id": "example.fabric.custom",
                "fabric_model_config": pi_model,
            }
        )


def test_cli_json_option_reaches_preflight(implementation, pi_model):
    from harbor.agents.factory import AgentFactory
    from harbor.models.trial.config import AgentConfig
    from harbor.cli.utils import parse_kwargs

    kwargs = parse_kwargs(
        [
            "fabric_adapter_id=nvidia.fabric.pi",
            "fabric_model_config=" + json.dumps(pi_model),
        ]
    )
    AgentFactory.run_preflight(
        AgentConfig(import_path=implementation.__name__ + ":FabricAgent", kwargs=kwargs)
    )


def test_external_descriptor_declares_model_extensions(
    implementation, pi_model, tmp_path
):
    from nemo_fabric_adapter_catalog import get_adapter_descriptor

    descriptor = get_adapter_descriptor("nvidia.fabric.pi")
    descriptor["adapter_id"] = "example.fabric.custom"
    descriptor["extension_schemas"]["model"]["properties"]["custom_hint"] = {
        "type": "integer",
        "minimum": 1,
    }
    descriptor_path = tmp_path / "custom.fabric-adapter.json"
    descriptor_path.write_text(json.dumps(descriptor))
    pi_model["custom_hint"] = 42
    options = {
        "fabric_adapter_id": descriptor["adapter_id"],
        "fabric_adapter_descriptor": descriptor_path,
        "fabric_model_config": pi_model,
    }
    agent = implementation.FabricAgent(logs_dir=tmp_path / "logs", **options)
    assert (
        agent._build_spec("test").config.models["default"].to_mapping()["custom_hint"]
        == 42
    )
    pi_model["custom_hint"] = 0
    with pytest.raises(ValueError, match="descriptor"):
        implementation.FabricAgent.preflight(kwargs=options)


@pytest.mark.parametrize(
    "base_url",
    [
        "https://user:sentinel-secret@model.example.test/v1",
        "https://model.example.test/v1?api_key=sentinel-secret",
    ],
)
def test_model_endpoint_cannot_retain_inline_credentials(
    implementation, pi_model, base_url
):
    pi_model["base_url"] = base_url
    with pytest.raises(ValueError) as exc:
        implementation.FabricAgent.preflight(
            kwargs={
                "fabric_adapter_id": "nvidia.fabric.pi",
                "fabric_model_config": pi_model,
            }
        )
    assert "sentinel-secret" not in str(exc.value)


def test_existing_model_flags_remain_compatible(implementation, tmp_path):
    agent = implementation.FabricAgent(
        logs_dir=tmp_path,
        fabric_adapter_id="nvidia.fabric.codex",
        model_name="openai/gpt-5",
        fabric_model_base_url="https://model.example.test/v1",
        fabric_model_api_key_env="MODEL_API_KEY",
    )
    assert agent._build_spec("test").config.models["default"].to_mapping() == {
        "provider": "openai",
        "model": "openai/gpt-5",
        "base_url": "https://model.example.test/v1",
        "api_key_env": "MODEL_API_KEY",
    }


@pytest.mark.parametrize("typed_model", [False, True])
@pytest.mark.parametrize("extension", [[], {}])
def test_empty_extension_survives_guest_payload(
    implementation, pi_model, tmp_path, typed_model, extension
):
    from nemo_fabric import ModelConfig
    from nemo_fabric.integrations.harbor.models import FabricRunPayload
    from nemo_fabric_adapter_catalog import get_adapter_descriptor

    descriptor = get_adapter_descriptor("nvidia.fabric.pi")
    descriptor["adapter_id"] = "example.fabric.custom"
    descriptor["extension_schemas"]["model"]["properties"]["custom_empty"] = {
        "type": "array" if isinstance(extension, list) else "object",
    }
    descriptor_path = tmp_path / "custom.fabric-adapter.json"
    descriptor_path.write_text(json.dumps(descriptor))
    pi_model["custom_empty"] = extension
    model = ModelConfig.from_mapping(pi_model) if typed_model else pi_model
    agent = implementation.FabricAgent(
        logs_dir=tmp_path / "logs",
        fabric_adapter_id=descriptor["adapter_id"],
        fabric_adapter_descriptor=descriptor_path,
        fabric_model_config=model,
    )
    payload = FabricRunPayload.model_validate_json(
        agent._build_spec("test").model_dump_json()
    )
    assert agent.options.fabric_model_config["custom_empty"] == extension
    assert payload.config.to_mapping()["models"]["default"]["custom_empty"] == extension
    config = implementation.build_harbor_config(
        adapter_id=descriptor["adapter_id"], workspace="/app", model_config=model
    )
    assert config.to_mapping()["models"]["default"]["custom_empty"] == extension


@pytest.mark.parametrize("typed_model", [False, True])
@pytest.mark.parametrize("extension", [[], {}])
def test_unknown_empty_extension_fails_preflight(
    implementation, pi_model, typed_model, extension
):
    from nemo_fabric import ModelConfig

    pi_model["unknown_empty"] = extension
    model = ModelConfig.from_mapping(pi_model) if typed_model else pi_model
    with pytest.raises(ValueError, match="descriptor"):
        implementation.FabricAgent.preflight(
            kwargs={
                "fabric_adapter_id": "nvidia.fabric.pi",
                "fabric_model_config": model,
            }
        )


@pytest.mark.parametrize("typed_model", [False, True])
@pytest.mark.parametrize("container", [list, tuple])
def test_nested_sequence_credentials_fail_preflight(
    implementation, pi_model, tmp_path, typed_model, container
):
    from nemo_fabric import ModelConfig
    from nemo_fabric_adapter_catalog import get_adapter_descriptor

    descriptor = get_adapter_descriptor("nvidia.fabric.pi")
    descriptor["adapter_id"] = "example.fabric.custom"
    descriptor["extension_schemas"]["model"]["properties"]["custom_nested"] = {
        "type": "object",
    }
    descriptor_path = tmp_path / "custom.fabric-adapter.json"
    descriptor_path.write_text(json.dumps(descriptor))
    pi_model["custom_nested"] = {
        "nested": container([{"MODEL_API_KEY": "sentinel-secret"}])
    }
    model = ModelConfig.from_mapping(pi_model) if typed_model else pi_model
    with pytest.raises(ValueError) as exc:
        implementation.FabricAgent.preflight(
            kwargs={
                "fabric_adapter_id": descriptor["adapter_id"],
                "fabric_adapter_descriptor": descriptor_path,
                "fabric_model_config": model,
            }
        )
    assert "sentinel-secret" not in str(exc.value)


@pytest.mark.parametrize("workflow", [False, True])
@pytest.mark.parametrize("metadata_source", ["catalog", "files"])
def test_nooa_model_preflight_keeps_selected_workflow_context(
    implementation, tmp_path, workflow, metadata_source
):
    from nemo_fabric_adapter_catalog import (
        get_adapter_descriptor,
        get_target_descriptor,
    )

    options = {
        "fabric_adapter_id": "nvidia.fabric.nooa",
        "fabric_model_config": {"provider": "openai", "model": "test-model"},
    }
    if workflow:
        options["fabric_workflow_target_id"] = "nvidia.nooa.coding-agent"
    if metadata_source == "files":
        adapter = tmp_path / "adapter.json"
        adapter.write_text(json.dumps(get_adapter_descriptor("nvidia.fabric.nooa")))
        options["fabric_adapter_descriptor"] = adapter
        if workflow:
            target = tmp_path / "target.json"
            target.write_text(
                json.dumps(get_target_descriptor("nvidia.nooa.coding-agent"))
            )
            options["fabric_target_descriptor"] = target
    if not workflow:
        with pytest.raises(ValueError, match="fabric_model_config is invalid"):
            implementation.FabricAgent.preflight(kwargs=options)
    else:
        implementation.FabricAgent.preflight(kwargs=options)
        agent = implementation.FabricAgent(logs_dir=tmp_path, **options)
        assert (
            agent._build_spec("test").config.workflow.target_id
            == "nvidia.nooa.coding-agent"
        )


def test_nooa_model_preflight_rejects_invalid_workflow_settings(implementation):
    with pytest.raises(ValueError, match="fabric_model_config is invalid"):
        implementation.FabricAgent.preflight(
            kwargs={
                "fabric_adapter_id": "nvidia.fabric.nooa",
                "fabric_model_config": {"provider": "openai", "model": "test-model"},
                "fabric_workflow_target_id": "nvidia.nooa.arc-solver",
                "fabric_workflow_settings": {"reflect_every": 0},
            }
        )


def test_model_preflight_reports_issue_fields(implementation):
    with pytest.raises(ValueError, match="models.default.max_tokens") as error:
        implementation.FabricAgent.preflight(
            kwargs={
                "fabric_adapter_id": "nvidia.fabric.claude",
                "fabric_model_config": {
                    "provider": "openai",
                    "model": "private-model",
                    "max_tokens": 100,
                },
            }
        )
    assert "private-model" not in str(error.value)


@pytest.mark.parametrize("target_path", [None, "missing.json"])
def test_model_preflight_identifies_target_lookup_failures(
    implementation, tmp_path, target_path
):
    options = {
        "fabric_adapter_id": "nvidia.fabric.nooa",
        "fabric_model_config": {"provider": "openai", "model": "test-model"},
        "fabric_workflow_target_id": "example.unknown.workflow",
    }
    if target_path is not None:
        options["fabric_target_descriptor"] = tmp_path / target_path
    with pytest.raises(
        ValueError, match="fabric_workflow_target_id.*host target descriptor"
    ):
        implementation.FabricAgent.preflight(kwargs=options)


def test_freehand_no_auth_uses_endpoint_without_credential_reference(
    implementation, tmp_path
):
    model = {
        "provider": "openai-chat",
        "model": "fixture-model",
        "base_url": "https://model.example.test/v1",
    }
    agent = implementation.FabricAgent(
        logs_dir=tmp_path,
        fabric_adapter_id="nvidia.fabric.freehand",
        fabric_model_config=model,
    )
    configured = agent._build_spec("Review the task.").config.models["default"]
    assert configured.settings == {}
    assert configured.api_key_env is None


@pytest.mark.parametrize(
    "settings",
    [
        {"auth": "none"},
        {"auth": "api_key"},
        {"auth": "Bearer sentinel-secret"},
        {"auth": {"api_key": "sentinel-secret"}},
        {"headers": {"auth": "none"}},
    ],
)
def test_auth_settings_are_rejected_as_sensitive(implementation, settings):
    with pytest.raises(ValueError):
        implementation._configured_model(
            {"provider": "openai-chat", "model": "fixture-model", "settings": settings}
        )
