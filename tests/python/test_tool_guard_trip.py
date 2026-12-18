# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native owned-process shutdown preserves the guard cause through persistence."""

import json
from pathlib import Path

import pytest
from nemo_fabric import Fabric, FabricRuntimeError, FabricStateError
from nemo_fabric import ModelConfig, RuntimeStatus, ToolGuardConfig, ToolsConfig
from nemo_fabric_adapter_catalog import get_adapter_descriptor


@pytest.fixture(name="tripping_config")
def tripping_config_fixture(blocking_adapter_config, tmp_path):
    path = tmp_path / "blocking.fabric-adapter.json"
    descriptor = json.loads(path.read_text())
    descriptor["config"] = {
        "accepts": ["models", "models.base_url", "tools.enabled", "tools.guard"]
    }
    pi = get_adapter_descriptor("nvidia.fabric.pi")
    descriptor["tool_guard"] = pi["tool_guard"]
    descriptor["extension_schemas"] = {
        "run_error": pi["extension_schemas"]["run_error"]
    }
    path.write_text(json.dumps(descriptor))
    policy = {
        "schema_version": "fabric.tool_guard_policy/v1alpha1",
        "questions": {
            "severe": {"type": "bool", "instructions": "Assess verifier tampering"}
        },
        "rules": [{"question": "severe", "min_probability": 0.95, "verdict": "trip"}],
        "default": "block",
    }
    (tmp_path / "policy.json").write_text(json.dumps(policy))
    blocking_adapter_config.models = {
        "decision": ModelConfig(
            provider="nvidia",
            model="decision",
            base_url="https://decision.example/v1",
            api_key_env="NVIDIA_API_KEY",
        )
    }
    blocking_adapter_config.tools = ToolsConfig(
        enabled=["write"],
        guard=ToolGuardConfig(
            model="decision",
            policy_file="policy.json",
            verdicts=["allow", "block", "trip"],
            on_error="trip",
        ),
    )
    (tmp_path / "adapter.py").write_text("""
import json, sys
from pathlib import Path
config = None
mode = None
for line in sys.stdin:
    request = json.loads(line)
    op = request['operation']
    if op == 'start': config = request['payload']['config']
    output = None
    if op == 'invoke':
        mode = request['payload']['request']['input']
        if mode == 'host_exit': sys.exit(1)
        ctx = request['payload']['runtime_context']
        record = {key: ctx[key] for key in ['runtime_id','invocation_id','request_id']}
        record.update(policy_digest=config['tools']['guard']['policy_digest'], tool_call_id='call-1',
            assessment_status='error' if mode == 'assessment_error' else 'valid',
            reason_code='assessment_timeout' if mode == 'assessment_error' else 'policy_rule:severe',
            shutdown_status='pending')
        if mode == 'malformed': record['policy_digest'] = 'wrong-policy'
        output = {'status':'failed','output':None,'error':{'code':'tool_guard_trip',
            'message':'Guard tripped','retryable':False,'extensions':{'tool_guard':record}}}
    if op == 'stop' and mode == 'stop_failure':
        print(json.dumps({'operation':op,'outcome':{'status':'failed','error':{
            'stage':'stop','code':'test_stop_failed','message':'Stop failed','retryable':False}}}), flush=True)
        continue
    print(json.dumps({'operation':op,'outcome':{'status':'succeeded','output':output}}), flush=True)
    if op == 'stop':
        Path('stopped').touch()
        break
""")
    return blocking_adapter_config


@pytest.mark.parametrize(
    "scenario", ["valid", "assessment_error", "malformed", "stop_failure"]
)
async def test_trip_stops_owned_runtime_and_preserves_cause(
    tripping_config, tmp_path, scenario
):
    fabric = Fabric()
    runtime = await fabric.start_runtime(tripping_config, base_dir=tmp_path)
    try:
        result = await runtime.invoke(input=scenario)
        assert result.status == "failed"
        assert result.error.code == "tool_guard_trip"
        assert result.error.retryable is False
        record = result.error.metadata["tool_guard"]
        assert record["runtime_id"] == result.runtime_id
        assert record["invocation_id"] == result.invocation_id
        assert record["request_id"] == result.request_id
        if scenario == "stop_failure":
            assert record["shutdown_status"] == "unknown"
            assert runtime.status is RuntimeStatus.FAILED
        else:
            assert record["shutdown_status"] == "confirmed"
            assert runtime.status is RuntimeStatus.STOPPED
            assert (tmp_path / "stopped").exists()
        assert record["assessment_status"] == (
            "error" if scenario in {"assessment_error", "malformed"} else "valid"
        )
        if scenario == "malformed":
            assert record["reason_code"] == "trip_signal_invalid"
        with pytest.raises(FabricStateError):
            await runtime.invoke(input="must not restart")
        saved = await fabric.invocation_result(
            agent_name=result.agent_name,
            runtime_id=result.runtime_id,
            request_id=result.request_id,
            artifacts=tmp_path / "artifacts",
        )
        assert saved.error.to_mapping() == result.error.to_mapping()
    finally:
        try:
            await runtime.stop()
        except FabricRuntimeError:
            assert scenario == "stop_failure"


async def test_lost_host_cannot_leave_an_armed_runtime_invocable(
    tripping_config, tmp_path
):
    runtime = await Fabric().start_runtime(tripping_config, base_dir=tmp_path)
    with pytest.raises(FabricRuntimeError):
        await runtime.invoke(input="host_exit")
    with pytest.raises(FabricStateError):
        await runtime.invoke(input="must not restart")
    await runtime.stop()
