# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Credential-free public SDK coverage against Freehand and a local model fixture."""

import asyncio
import json
import os
import shlex
import sys
from pathlib import Path

import pytest
import requests
from nemo_fabric import (
    EnvironmentConfig,
    Fabric,
    FabricConfig,
    FabricConfigError,
    HarnessConfig,
    InstructionConfig,
    InstructionsConfig,
    McpConfig,
    McpServerConfig,
    MetadataConfig,
    ModelConfig,
    RuntimeConfig,
    SkillConfig,
    ToolsConfig,
    inspect_adapter,
)


pytestmark = [
    pytest.mark.skipif(os.name != "posix", reason="Freehand requires POSIX bash"),
    pytest.mark.usefixtures("requires_freehand"),
]


@pytest.mark.parametrize("capture", [False, True])
async def test_long_native_context_keeps_artifact_capture_explicit(
    freehand_config,
    capture,
):
    from nemo_fabric import ResponseLimits

    freehand_config.runtime.response_limits = ResponseLimits()
    freehand_config.harness.settings["capture_native_artifacts"] = capture
    async with await Fabric().start_runtime(freehand_config) as runtime:
        for _ in range(6):
            result = await runtime.invoke(input="Evidence " + "x" * (200 * 1024))
            if capture and result.status == "failed":
                break
            assert result.status == "succeeded", result.to_mapping()
        if capture:
            assert result.status == "failed"
            assert result.error.code == "response_limit_exceeded", result.to_mapping()
        else:
            assert not any(
                artifact.kind.startswith("native_")
                for artifact in result.artifacts.artifacts
            )


@pytest.fixture(name="freehand_config")
def freehand_config_fixture(api_server, tmp_path):
    os.environ["ADAPTER_PYTHON"] = sys.executable
    return FabricConfig(
        metadata=MetadataConfig(name="freehand-fixture"),
        harness=HarnessConfig(
            adapter_id="nvidia.fabric.freehand", resolution="preinstalled"
        ),
        models={
            "default": ModelConfig(
                provider="openai-chat",
                model="fixture-model",
                api_key_env="FREEHAND_TEST_API_KEY",
                base_url=f"{api_server}/v1",
            )
        },
        runtime=RuntimeConfig(
            max_turns=3, timeout_seconds=15, artifacts=tmp_path / "artifacts"
        ),
        environment=EnvironmentConfig(
            provider="local",
            workspace=tmp_path,
            env={"FREEHAND_TEST_API_KEY": "fixture-key"},
        ),
    )


@pytest.mark.parametrize("provider", ["openai-responses", "openai-chat", "anthropic"])
async def test_plan_doctor_and_run_real_freehand(freehand_config, api_server, provider):
    freehand_config.models["default"].provider = provider
    client = Fabric()
    plan = client.plan(freehand_config)
    assert (
        plan["adapter_descriptor"]["descriptor"]["adapter_id"]
        == "nvidia.fabric.freehand"
    )
    report = await client.doctor(freehand_config)
    assert report.status == "pass", report
    result = await client.run(freehand_config, input="Say hello.")
    assert result.status == "succeeded", result.to_mapping()
    assert result.output["response"]


@pytest.mark.parametrize("provider", ["openai-responses", "openai-chat"])
async def test_explicit_endpoint_without_key_infers_no_auth(freehand_config, provider):
    model = freehand_config.models["default"]
    model.provider = provider
    model.api_key_env = None
    client = Fabric()
    assert "api_key_env" not in client.plan(freehand_config).config.models["default"]
    result = await client.run(freehand_config, input="Say hello without credentials.")
    assert result.status == "succeeded", result.to_mapping()


@pytest.mark.parametrize("provider", ["openai-responses", "openai-chat", "anthropic"])
@pytest.mark.parametrize("mode", ["replace", "append"])
async def test_system_instructions_reach_each_provider_once_per_warm_invocation(
    freehand_config, api_server, provider, mode
):
    marker = "Use this literal policy: {transcript_path} / {image_part} / {{review}}."
    freehand_config.models["default"].provider = provider
    freehand_config.instructions = InstructionsConfig(
        system=InstructionConfig(content=marker, mode=mode)
    )
    plan = Fabric().plan(freehand_config)
    assert plan.config.instructions.system.content == marker
    assert plan.config.instructions.system.mode == mode
    async with await Fabric().start_runtime(freehand_config) as runtime:
        for text in ("First review.", "Follow-up review."):
            result = await runtime.invoke(input=text)
            assert result.status == "succeeded", result.to_mapping()
    captured = requests.get(f"{api_server}/_requests", timeout=5).json()
    assert len(captured) == 2
    for request in captured:
        if provider == "openai-responses":
            prompt = request["instructions"]
        elif provider == "openai-chat":
            prompt = request["messages"][0]["content"]
        else:
            prompt = request["system"]
        assert prompt.count(marker) == 1
        assert ("You are a coding agent." in prompt) is (mode == "append")
        if mode == "replace":
            assert prompt == marker


@pytest.mark.parametrize(
    "provider,model,field",
    [
        ("openai-responses", "fixture-model", "max_output_tokens"),
        ("openai-chat", "fixture-model", "max_tokens"),
        ("openai-chat", "gpt-5", "max_completion_tokens"),
        ("anthropic", "fixture-model", "max_tokens"),
    ],
)
@pytest.mark.parametrize("limit", [None, 1, 4096])
async def test_output_token_limit_reaches_each_request(
    freehand_config, api_server, provider, model, field, limit
):
    selected = freehand_config.models["default"]
    selected.provider, selected.model, selected.max_tokens = provider, model, limit
    response = requests.post(
        f"{api_server}/_scenario",
        json={
            "tool_call": {"name": "bash", "arguments": {"command": "printf reviewed"}}
        },
        timeout=5,
    )
    response.raise_for_status()
    plan = Fabric().plan(freehand_config)
    assert plan.config.models["default"].get("max_tokens") == limit
    async with await Fabric().start_runtime(freehand_config) as runtime:
        for text in ("Read the requested file.", "Summarize the review."):
            result = await runtime.invoke(input=text)
            assert result.status == "succeeded", result.to_mapping()
    captured = requests.get(f"{api_server}/_requests", timeout=5).json()
    assert len(captured) == 3
    for request in captured:
        if limit is not None:
            assert request[field] == limit
        elif provider == "anthropic":
            assert request[field] == 128000
        else:
            assert field not in request


def test_output_token_admission_without_harness(freehand_config, monkeypatch):
    from nemo_fabric_adapter_catalog import get_adapter_descriptor

    monkeypatch.setitem(sys.modules, "freehand", None)
    freehand_config.models["default"].max_tokens = 4096
    descriptor = get_adapter_descriptor("nvidia.fabric.freehand")
    assert inspect_adapter(freehand_config, descriptor).issues == []
    assert Fabric().plan(freehand_config).config.models["default"]["max_tokens"] == 4096


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_invalid_output_token_limit_is_rejected(freehand_config, limit):
    from pydantic import ValidationError

    payload = freehand_config.to_mapping()
    payload["models"]["default"]["max_tokens"] = limit
    with pytest.raises(ValidationError):
        FabricConfig.from_mapping(payload)


async def test_real_shell_tool_and_two_sdk_invocations(freehand_config, api_server):
    response = await asyncio.to_thread(
        requests.post,
        f"{api_server}/_scenario",
        json={
            "tool_call": {
                "name": "bash",
                "arguments": {"command": "printf 'bluebird' > answer.txt"},
            }
        },
        timeout=5,
    )
    response.raise_for_status()
    async with await Fabric().start_runtime(freehand_config) as runtime:
        first = await runtime.invoke(input="Write the requested answer file.")
        assert first.status == "succeeded", first.to_mapping()
        second = await runtime.invoke(input="What did you just do?")
        assert second.status == "succeeded", second.to_mapping()
    workspace = freehand_config.environment.workspace
    assert (workspace / "answer.txt").read_text() == "bluebird"
    captured = requests.get(f"{api_server}/_requests", timeout=5).json()
    assert "Write the requested answer file." in json.dumps(captured[-1])
    assert "What did you just do?" in json.dumps(captured[-1])


@pytest.mark.parametrize("temperature", [0.0, 0.7, 2.0])
async def test_temperature_reaches_chat_provider(
    freehand_config, api_server, temperature
):
    freehand_config.models["default"].temperature = temperature
    result = await Fabric().run(freehand_config, input="Review the file.")
    assert result.status == "succeeded", result.to_mapping()
    captured = requests.get(f"{api_server}/_requests", timeout=5).json()
    assert captured[0]["temperature"] == temperature


@pytest.mark.parametrize("provider", ["openai-responses", "anthropic"])
def test_temperature_without_native_mapping_is_rejected(freehand_config, provider):
    freehand_config.models["default"].provider = provider
    freehand_config.models["default"].temperature = 0.2
    with pytest.raises(FabricConfigError):
        Fabric().plan(freehand_config)


def test_metadata_only_rejects_unsupported_fields(freehand_config, monkeypatch):
    from nemo_fabric_adapter_catalog import get_adapter_descriptor

    monkeypatch.setitem(sys.modules, "freehand", None)
    descriptor = get_adapter_descriptor("nvidia.fabric.freehand")
    profile = inspect_adapter(freehand_config, descriptor).capability_profile
    assert profile.skills and profile.mcp and not profile.atif
    freehand_config.models["default"].provider = "anthropic"
    freehand_config.models["default"].temperature = 0.5
    inspection = inspect_adapter(freehand_config, descriptor)
    assert inspection.capability_profile is None
    assert any(issue.field.startswith("models.default") for issue in inspection.issues)
    with pytest.raises(FabricConfigError):
        Fabric().plan(freehand_config)


@pytest.mark.parametrize("mode", ["replace", "append"])
def test_system_instruction_admission_does_not_import_freehand(
    freehand_config, monkeypatch, mode
):
    from nemo_fabric_adapter_catalog import get_adapter_descriptor

    monkeypatch.setitem(sys.modules, "freehand", None)
    freehand_config.instructions = InstructionsConfig(
        system=InstructionConfig(content="Review correctness.", mode=mode)
    )
    descriptor = get_adapter_descriptor("nvidia.fabric.freehand")
    assert inspect_adapter(freehand_config, descriptor).issues == []
    plan = Fabric().plan(freehand_config)
    assert plan.config.instructions.system.mode == mode


async def test_module_protocol_cleans_up_on_eof(freehand_config, tmp_path):
    from nemo_fabric_adapter_contract import models as contract

    directory = tmp_path / "sessions"
    directory.mkdir()
    environment = {
        **os.environ,
        "TMPDIR": str(directory),
        "FREEHAND_TEST_API_KEY": "fixture-key",
    }
    context = {
        "runtime_id": "fixture-runtime",
        "invocation_id": "fixture-invocation",
        "request_id": "fixture-request",
        "environment": {
            "environment_id": "fixture-environment",
            "provider": "local",
            "control_location": "in_env_control",
            "workspace": str(tmp_path),
            "ownership": "caller_owned",
        },
        "artifacts": {},
    }
    config = contract.AgentConfig.from_mapping(
        {
            "models": {"default": freehand_config.models["default"].to_mapping()},
            "runtime": {"max_turns": 2},
        }
    )
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "nemo_fabric_adapters.freehand.adapter",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=environment,
    )
    try:
        message = {
            "operation": "start",
            "payload": {"config": config.to_mapping(), "runtime_context": context},
        }
        process.stdin.write((json.dumps(message) + "\n").encode())
        await process.stdin.drain()
        response = json.loads(await asyncio.wait_for(process.stdout.readline(), 10))
        assert response["outcome"]["status"] == "succeeded", response
        assert list(directory.glob("fabric-freehand-*"))
        process.stdin.close()
        await asyncio.wait_for(process.wait(), 10)
        assert process.returncode == 0
        assert not list(directory.glob("fabric-freehand-*"))
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


@pytest.mark.parametrize("top_p", [0.0, 0.8, 1.0])
async def test_top_p_reaches_chat_provider(freehand_config, api_server, top_p):
    freehand_config.models["default"].top_p = top_p
    freehand_config.models["default"].temperature = 0.2
    result = await Fabric().run(freehand_config, input="Review the file.")
    assert result.status == "succeeded", result.to_mapping()
    captured = requests.get(f"{api_server}/_requests", timeout=5).json()
    assert captured[0]["top_p"] == top_p
    assert captured[0]["temperature"] == 0.2


@pytest.mark.parametrize("provider", ["openai-responses", "anthropic"])
def test_top_p_without_native_mapping_is_rejected(freehand_config, provider):
    freehand_config.models["default"].provider = provider
    freehand_config.models["default"].top_p = 0.8
    with pytest.raises(FabricConfigError):
        Fabric().plan(freehand_config)


async def test_zero_request_retries_is_enforced(freehand_config, api_server):
    freehand_config.harness.settings = {"request_max_retries": 0, "retry_budget_s": 0}
    requests.post(
        f"{api_server}/_scenario", json={"status_code": 503}, timeout=5
    ).raise_for_status()
    result = await Fabric().run(freehand_config, input="Review the file.")
    assert result.status == "failed"
    assert len(requests.get(f"{api_server}/_requests", timeout=5).json()) == 1


async def test_invocation_deadline_survives_public_sdk(freehand_config, api_server):
    requests.post(
        f"{api_server}/_scenario", json={"delay_seconds": 2}, timeout=5
    ).raise_for_status()
    freehand_config.runtime.timeout_seconds = 0.2
    result = await Fabric().run(freehand_config, input="Review the file.")
    assert result.status == "failed"
    assert result.error.code == "timeout"
    assert result.error.metadata["owner"] == "fabric_runtime"


async def test_explicit_skill_is_read_and_listed_once(
    freehand_config, api_server, tmp_path
):
    skill = tmp_path / "review" / "SKILL.md"
    skill.parent.mkdir()
    skill.write_text(
        "---\nname: review\ndescription: Read this review policy.\n---\nPOLICY_BODY_MARKER"
    )
    freehand_config.skills = SkillConfig(paths=[skill.parent])
    requests.post(
        f"{api_server}/_scenario",
        json={"tool_call": {"name": "bash", "arguments": {"command": f"cat {skill}"}}},
        timeout=5,
    ).raise_for_status()
    async with await Fabric().start_runtime(freehand_config) as runtime:
        for text in ("Review the file.", "Summarize the review."):
            result = await runtime.invoke(input=text)
            assert result.status == "succeeded", result.to_mapping()
    captured = requests.get(f"{api_server}/_requests", timeout=5).json()
    last = json.dumps(captured[-1])
    assert last.count("<skills>") == 1
    assert "POLICY_BODY_MARKER" in last


@pytest.mark.parametrize("transport", ["stdio", "streamable-http"])
async def test_native_mcp_command_round_trip(
    freehand_config, api_server, tmp_path, transport
):
    if transport == "stdio":
        marker = tmp_path / "mcp-called.txt"
        script = Path(__file__).resolve().parents[1] / "_utils" / "probe_mcp_server.py"
        server = McpServerConfig(
            transport="stdio",
            url=sys.executable,
            args=[str(script), "--marker", str(marker), "--token", "MCP_RESULT_MARKER"],
        )
        tool = "probe"
    else:
        server = McpServerConfig(
            transport="streamable-http",
            url=f"{api_server}/mcp",
            custom_headers={"Authorization": "Bearer ${FREEHAND_MCP_TOKEN}"},
        )
        freehand_config.environment.env["FREEHAND_MCP_TOKEN"] = "MCP_RESULT_MARKER"
        tool = "get_authorization_header"
    freehand_config.mcp = McpConfig(servers={"probe": server})
    command = shlex.join(
        [
            sys.executable,
            "-m",
            "nemo_fabric_adapters.freehand.mcp_cli",
            "call",
            "probe",
            tool,
            "{}",
        ]
    )
    requests.post(
        f"{api_server}/_scenario",
        json={"tool_call": {"name": "bash", "arguments": {"command": command}}},
        timeout=5,
    ).raise_for_status()
    async with await Fabric().start_runtime(freehand_config) as runtime:
        assert requests.get(f"{api_server}/_requests", timeout=5).json() == []
        result = await runtime.invoke(input="Use the configured MCP server.")
        assert result.status == "succeeded", result.to_mapping()
    captured = requests.get(f"{api_server}/_requests", timeout=5).json()
    assert "<mcp_servers>" in json.dumps(captured[0])
    assert "MCP_RESULT_MARKER" in json.dumps(captured[-1])
    if transport == "stdio":
        assert marker.read_text() == "MCP_RESULT_MARKER"
    else:
        headers = requests.get(
            f"{api_server}/_mcp_authorization_headers", timeout=5
        ).json()
        assert headers and all(value == "Bearer MCP_RESULT_MARKER" for value in headers)


@pytest.mark.parametrize("provider", ["openai-chat", "openai-responses", "anthropic"])
@pytest.mark.parametrize("policy", [{"enabled": []}, {"blocked": ["bash"]}])
async def test_disabled_bash_cannot_be_forced(
    freehand_config, api_server, tmp_path, policy, provider
):
    marker = tmp_path / "must-not-exist"
    freehand_config.models["default"].provider = provider
    freehand_config.tools = ToolsConfig(**policy)
    requests.post(
        f"{api_server}/_scenario",
        json={
            "tool_call": {
                "name": "bash",
                "arguments": {"command": f"touch {marker}"},
                "force": True,
            }
        },
        timeout=5,
    ).raise_for_status()
    result = await Fabric().run(freehand_config, input="Review the file without tools.")
    assert result.status == "succeeded", result.to_mapping()
    assert not marker.exists()
    captured = requests.get(f"{api_server}/_requests", timeout=5).json()
    assert all("tools" not in request for request in captured)
    assert "blocked by Fabric tool policy" in json.dumps(captured[-1])


@pytest.mark.parametrize(
    "filters",
    [{"allowed_tools": []}, {"allowed_tools": ["read"]}, {"blocked_tools": ["delete"]}],
)
def test_mcp_tool_filters_fail_metadata_admission(
    freehand_config, monkeypatch, filters
):
    from nemo_fabric_adapter_catalog import get_adapter_descriptor

    monkeypatch.setitem(sys.modules, "freehand", None)
    freehand_config.mcp = McpConfig(
        servers={
            "docs": McpServerConfig(
                transport="streamable-http",
                url="https://example.invalid/mcp",
                **filters,
            )
        }
    )
    descriptor = get_adapter_descriptor("nvidia.fabric.freehand")
    assert "mcp" in descriptor["config"]["accepts"]
    assert "mcp.tool_filters" not in descriptor["config"]["accepts"]
    assert inspect_adapter(freehand_config, descriptor).issues
    with pytest.raises(FabricConfigError):
        Fabric().plan(freehand_config)
