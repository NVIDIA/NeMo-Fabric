# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the code-review consumer's SDK and OpenShell wiring.

The tests cover both sandbox ownership modes, request context, and artifact
handling without starting a gateway or model endpoint.
"""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import get_type_hints

import pytest

from nemo_fabric import FabricRuntimeError

from examples.code_review_agent import openshell_sdk_consumer as consumer


@pytest.mark.parametrize("ownership", ["caller_owned", "fabric_owned"])
@pytest.mark.parametrize(
    "harness,relay", [("hermes", False), ("hermes", True), ("freehand", False)]
)
def test_code_review_consumer_uses_sdk_lifecycle_and_preserves_two_turn_context(
    ownership, harness, relay, tmp_path, monkeypatch
):
    policy = tmp_path / "policy.yaml"
    policy.write_text("version: 1\n", encoding="utf-8")
    results = tmp_path / ownership / "report.json"
    args = SimpleNamespace(
        harness=harness,
        auth="none" if harness == "freehand" else "api_key",
        ownership=ownership,
        gateway="http://127.0.0.1:18080",
        workspace="default",
        image="sha256:" + "a" * 64,
        policy_file=str(policy),
        results_file=str(results),
        sandbox_name=f"review-{ownership}",
        sandbox_id="caller-sandbox-id" if ownership == "caller_owned" else None,
        relay=relay,
        model="nvidia/test-model",
        base_url="https://integrate.api.nvidia.com/v1",
        inputs=["Review calculator.py", "Summarize and remember cedar-4827"],
    )
    events = []
    requests = []
    state_file = tmp_path / "fabric-owned-sandbox.json"
    monkeypatch.setenv("OPENSHELL_FABRIC_SANDBOX_STATE_FILE", str(state_file))
    environment = SimpleNamespace(connection={"sandbox_id": "fabric-sandbox-id"})

    class FakeRuntime:
        runtime_id = "runtime-review"

        async def invoke(self, *, request):
            requests.append(request)
            events.append("invoke")
            value = {
                "request_id": request.request_id,
                "input": request.input,
                "context": request.context,
            }
            return SimpleNamespace(
                status="succeeded",
                request_id=request.request_id,
                to_mapping=lambda: value,
            )

        async def stop(self):
            events.append("stop")

    class FakeFabric:
        async def attach_environment(self, config, reference):
            events.append("attach")
            assert reference.provider == "openshell"
            assert reference.resource["sandbox_id"] == "caller-sandbox-id"
            return environment

        async def prepare_environment(self, config):
            events.append("prepare")
            return environment

        async def start_runtime_in(self, config, environment):
            events.append("start")
            assert environment.connection["sandbox_id"] == "fabric-sandbox-id"
            assert config.harness.adapter_id == f"nvidia.fabric.{harness}"
            assert config.environment.provider == "openshell"
            assert config.environment.settings["providers"] == (
                ["hosted"] if harness == "hermes" else []
            )
            assert config.environment.settings["task_discovery_paths"] == [
                f"/opt/fabric/adapters/python/{harness}"
            ]
            assert config.models["default"].api_key_env == (
                "OPENAI_API_KEY" if harness == "hermes" else None
            )
            assert config.skills.paths == ["/sandbox/code-review/skills/code-review"]
            if harness == "freehand":
                capture_budget = config.harness.settings["native_artifact_max_bytes"]
                limits = config.runtime.response_limits
                assert 0 < capture_budget <= limits.max_artifact_file_bytes
                assert capture_budget <= limits.max_artifact_bytes
            return FakeRuntime()

        async def release_environment(self, environment):
            events.append("release")

    monkeypatch.setattr(consumer, "Fabric", FakeFabric)
    report = asyncio.run(consumer.run_demo(args))

    assert report["status"] == "succeeded"
    assert report["runtime_id"] == "runtime-review"
    assert events == [
        "attach" if ownership == "caller_owned" else "prepare",
        "start",
        "invoke",
        "invoke",
        "stop",
        "release",
    ]
    assert [(request.request_id, request.context) for request in requests] == [
        ("code-review-turn-1", {"turn": 1}),
        ("code-review-turn-2", {"turn": 2}),
    ]
    assert json.loads(results.read_text(encoding="utf-8")) == report
    if ownership == "fabric_owned":
        assert json.loads(state_file.read_text(encoding="utf-8")) == {
            "name": args.sandbox_name,
            "id": "fabric-sandbox-id",
        }
    else:
        assert not state_file.exists()


@pytest.mark.parametrize("relay", [False, True])
def test_hermes_config_enables_code_review_tools_and_optional_relay(relay, tmp_path):
    policy = tmp_path / "policy.yaml"
    policy.write_text("version: 1\n", encoding="utf-8")
    args = SimpleNamespace(
        ownership="fabric_owned",
        gateway="http://127.0.0.1:18080",
        workspace="default",
        image="sha256:" + "a" * 64,
        policy_file=str(policy),
        results_file=str(tmp_path / "report.json"),
        sandbox_name="review-hermes",
        sandbox_id=None,
        relay=relay,
        model="nvidia/test-model",
        base_url="https://integrate.api.nvidia.com/v1",
    )

    config = consumer.build_config(args)

    assert config.harness.adapter_id == "nvidia.fabric.hermes"
    assert config.discovery.local_paths == [
        Path(consumer.__file__).resolve().parents[2]
        / "adapters/python/hermes/hermes.fabric-adapter.json"
    ]
    assert config.environment.settings["task_discovery_paths"] == [
        consumer.HERMES_TASK_DISCOVERY_PATH
    ]
    assert config.tools.enabled == ["terminal"]
    assert config.runtime.max_turns == 6
    assert (
        "Use the terminal tool to read workspace files"
        in config.instructions.system.content
    )
    assert config.models["default"].api_key_env == "OPENAI_API_KEY"
    assert config.runtime.artifacts == tmp_path / "artifacts"
    assert config.environment.artifacts == "/sandbox/artifacts"
    assert (config.relay is not None) is relay
    if relay:
        assert config.relay.output_dir == "./artifacts/relay"
        assert config.relay.observability.atif.output_directory == ("./artifacts/relay")


@pytest.mark.parametrize(
    ("invoke_status", "output", "expected_error"),
    [
        ("failed", None, "invoke_failed"),
        ("succeeded", {"completed": False}, "hermes_incomplete"),
    ],
)
def test_failed_or_incomplete_invocation_still_cleans_up(
    tmp_path, monkeypatch, invoke_status, output, expected_error
):
    policy = tmp_path / "policy.yaml"
    policy.write_text("version: 1\n", encoding="utf-8")
    args = SimpleNamespace(
        ownership="fabric_owned",
        gateway="http://127.0.0.1:18080",
        workspace="default",
        image="sha256:" + "a" * 64,
        policy_file=str(policy),
        results_file=str(tmp_path / "report.json"),
        sandbox_name="review-failure",
        sandbox_id=None,
        relay=False,
        model="nvidia/test-model",
        base_url="https://integrate.api.nvidia.com/v1",
        inputs=["Review", "Follow up"],
    )
    events = []
    state_file = tmp_path / "fabric-owned-sandbox.json"
    monkeypatch.setenv("OPENSHELL_FABRIC_SANDBOX_STATE_FILE", str(state_file))
    environment = SimpleNamespace(connection={"sandbox_id": "fabric-sandbox-id"})

    class FakeRuntime:
        runtime_id = "runtime-review"

        async def invoke(self, *, request):
            return SimpleNamespace(
                status=invoke_status,
                request_id=request.request_id,
                to_mapping=lambda: {"status": invoke_status, "output": output},
            )

        async def stop(self):
            events.append("stop")

    class FakeFabric:
        async def prepare_environment(self, config):
            return environment

        async def start_runtime_in(self, config, environment):
            return FakeRuntime()

        async def release_environment(self, environment):
            events.append("release")

    monkeypatch.setattr(consumer, "Fabric", FakeFabric)
    report = asyncio.run(consumer.run_demo(args))

    assert report["status"] == "failed"
    assert report["error"]["code"] == expected_error
    assert events == ["stop", "release"]
    assert (
        json.loads(Path(args.results_file).read_text(encoding="utf-8"))["status"]
        == "failed"
    )
    assert json.loads(state_file.read_text(encoding="utf-8")) == {
        "name": args.sandbox_name,
        "id": "fabric-sandbox-id",
    }


def test_code_review_type_annotations_resolve():
    get_type_hints(consumer.run_demo)


def test_sdk_error_report_keeps_structured_stage_without_diagnostic_text(
    tmp_path, monkeypatch
):
    policy = tmp_path / "policy.yaml"
    policy.write_text("version: 1\n", encoding="utf-8")
    args = SimpleNamespace(
        ownership="fabric_owned",
        gateway="http://127.0.0.1:18080",
        workspace="default",
        image="sha256:" + "a" * 64,
        policy_file=str(policy),
        results_file=str(tmp_path / "report.json"),
        sandbox_name="review-error",
        sandbox_id=None,
        relay=False,
        model="nvidia/test-model",
        base_url="https://integrate.api.nvidia.com/v1",
        inputs=["Review", "Follow up"],
    )

    class FakeFabric:
        async def prepare_environment(self, config):
            raise FabricRuntimeError(
                "private provider diagnostic",
                stage="environment_prepare",
                code="provider_error",
            )

    monkeypatch.setattr(consumer, "Fabric", FakeFabric)
    report = asyncio.run(consumer.run_demo(args))

    assert report["error"] == {"code": "provider_error", "stage": "environment_prepare"}
    assert "private provider diagnostic" not in json.dumps(report)


@pytest.mark.parametrize(
    "base_url,host,port",
    [
        ("http://10.86.19.10:8000/v1", "10.86.19.10", 8000),
        ("https://model.example/v1", "model.example", 443),
    ],
)
def test_freehand_model_policy_limits_destination_and_allowed_interpreters(
    base_url, host, port
):
    from examples.code_review_agent.openshell_freehand_policy import model_policy

    policy = model_policy(base_url)
    network = policy["network_policies"]["model"]
    assert network["endpoints"][0]["host"] == host
    assert network["endpoints"][0]["port"] == port
    assert len(network["endpoints"]) == 1
    assert network["binaries"] == [
        {"path": "/usr/local/bin/python3.13"},
        {"path": "/usr/local/bin/python3.14"},
        {"path": "/opt/fabric/bin/python"},
    ]
    assert policy["filesystem_policy"]["include_workdir"] is False
    assert "/home/sandbox" in policy["filesystem_policy"]["read_write"]


@pytest.mark.parametrize(
    "url", ["file:///tmp/model", "https://key:secret@model.example/v1", "not-a-url"]
)
def test_freehand_model_policy_rejects_non_http_and_embedded_credentials(url):
    from examples.code_review_agent.openshell_freehand_policy import model_policy

    with pytest.raises(ValueError, match="HTTP"):
        model_policy(url)
