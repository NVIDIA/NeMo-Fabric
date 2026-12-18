# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Guard requests survive public authoring, native planning and SB decoding."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
from nemo_fabric import DiscoveryConfig, Fabric, FabricConfig, FabricConfigError
from nemo_fabric import (
    HarnessConfig,
    MetadataConfig,
    ModelConfig,
    ToolGuardConfig,
    ToolsConfig,
)
from nemo_fabric import inspect_adapter
from nemo_fabric_adapter_catalog import get_adapter_descriptor
from nemo_fabric_adapter_contract.models import AgentConfig
from pydantic import ValidationError


@pytest.fixture
def guarded(tmp_path):
    policy = {
        "schema_version": "fabric.tool_guard_policy/v1alpha1",
        "questions": {
            "allowed": {"type": "bool", "instructions": "Only read public files."}
        },
        "rules": [{"question": "allowed", "min_probability": 0.9, "verdict": "allow"}],
        "default": "block",
    }
    (tmp_path / "policy.json").write_text(json.dumps(policy))
    return FabricConfig(
        metadata=MetadataConfig(name="guard-test"),
        discovery=DiscoveryConfig(
            local_paths=[Path(__file__).resolve().parents[2] / "adapters"]
        ),
        harness=HarnessConfig(adapter_id="nvidia.fabric.pi"),
        models={
            "default": ModelConfig(
                provider="openai", model="gpt-4.1-mini", api_key_env="NVIDIA_API_KEY"
            ),
            "decision": ModelConfig(
                provider="nvidia",
                model="decision",
                base_url="https://decision.example/v1",
                api_key_env="NVIDIA_API_KEY",
            ),
        },
        tools=ToolsConfig(
            enabled=["read", "write"],
            guard=ToolGuardConfig(
                model="decision",
                policy_file="policy.json",
                verdicts=["allow", "block"],
            ),
        ),
    )


def test_policy_compiles_into_portable_adapter_contract(guarded, tmp_path):
    plan = Fabric().plan(guarded, base_dir=tmp_path)
    sb = plan.to_mapping()["agent_config"]
    guard = AgentConfig.from_mapping(sb).tools.guard
    assert guard.model == "decision"
    assert guard.policy.questions["allowed"].type == "bool"
    assert len(guard.policy_digest) == 64
    assert "policy_file" not in sb["tools"]["guard"]
    assert sb["models"]["decision"]["api_key_env"] == "NVIDIA_API_KEY"


def test_inspection_never_opens_policy_but_planning_does(guarded, tmp_path):
    (tmp_path / "policy.json").unlink()
    assert not inspect_adapter(
        guarded, get_adapter_descriptor("nvidia.fabric.pi")
    ).issues
    with pytest.raises(FabricConfigError):
        Fabric().plan(guarded, base_dir=tmp_path)


@pytest.mark.parametrize("change", ["trip", "bash", "extensions", "descriptor"])
def test_unsupported_enforcement_is_rejected_before_policy_io(
    guarded, tmp_path, change
):
    descriptor = deepcopy(get_adapter_descriptor("nvidia.fabric.pi"))
    if change == "trip":
        guarded.tools.guard.verdicts.append("trip")
        descriptor["tool_guard"]["verdicts"].remove("trip")
        descriptor["tool_guard"]["trip_signaling"] = False
    elif change == "bash":
        guarded.tools.enabled = ["bash"]
    elif change == "extensions":
        guarded.harness.settings["extensions"] = ["rewrite.ts"]
    else:
        descriptor.pop("tool_guard")
    report = inspect_adapter(guarded, descriptor)
    assert report.issues and report.capability_profile is None
    if change not in {"descriptor", "trip"}:
        with pytest.raises(FabricConfigError):
            Fabric().plan(guarded, base_dir=tmp_path)


@pytest.mark.parametrize(
    "extra",
    [
        {"on_error": "allow"},
        {"timeout_seconds": float("nan")},
        {"timeout_seconds": 0},
        {"verdicts": ["allow", "allow"]},
        {"typo": True},
    ],
)
def test_invalid_guard_authoring(extra):
    with pytest.raises(ValidationError):
        ToolGuardConfig(
            **{
                "model": "decision",
                "policy_file": "policy.yaml",
                "verdicts": ["allow", "block"],
                **extra,
            }
        )


async def test_guard_rejects_unqualified_streaming_before_start(guarded, tmp_path):
    with pytest.raises(FabricConfigError, match="buffered"):
        await Fabric().start_runtime(guarded, base_dir=tmp_path, streaming=True)
