# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Phase-1 behavior with the pinned native Freehand runtime and no model credentials."""

from __future__ import annotations

import asyncio
import copy
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from nemo_fabric_adapter_contract import models as contract
from nemo_fabric_adapters.common import lifecycle
from nemo_fabric_adapters.freehand import adapter


ROOT = Path(__file__).resolve().parents[2]
pytestmark = [
    pytest.mark.skipif(os.name != "posix", reason="Freehand requires POSIX bash"),
]


@pytest.fixture(autouse=True)
def native_harness_when_needed(request):
    if request.node.originalname not in {
        "test_missing_harness_is_actionable",
        "test_unsupported_harness_fails_before_native_import",
        "test_entrypoint_exits_on_eof",
        "test_descriptor_claims_lifecycle_and_system_instructions",
    }:
        request.getfixturevalue("requires_freehand")


@pytest.fixture(name="payload")
def payload_fixture(tmp_path):
    os.environ["FREEHAND_TEST_API_KEY"] = "fixture-key"
    return {
        "config": contract.AgentConfig.from_mapping(
            {
                "models": {
                    "default": {
                        "provider": "openai-responses",
                        "model": "fixture-model",
                        "api_key_env": "FREEHAND_TEST_API_KEY",
                        "base_url": "https://example.test/v1",
                    }
                },
                "runtime": {"max_turns": 3},
            }
        ),
        "runtime_context": {
            "runtime_id": "freehand-runtime",
            "invocation_id": "freehand-invocation",
            "request_id": "freehand-request",
            "environment": {
                "environment_id": "freehand-environment",
                "provider": "local",
                "control_location": "in_env_control",
                "workspace": str(tmp_path),
                "ownership": "caller_owned",
            },
            "artifacts": {},
        },
    }


@pytest.fixture(name="context")
def context_fixture(payload):
    return contract.RuntimeContext.from_mapping(payload["runtime_context"])


@pytest.fixture(name="model_reply")
def model_reply_fixture():
    return {
        "status": "completed",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "done"}],
            }
        ],
        "usage": {
            "input_tokens": 8,
            "input_tokens_details": {"cached_tokens": 2},
            "output_tokens": 4,
        },
    }


@pytest.fixture(name="mock_send")
def mock_send_fixture(monkeypatch, model_reply):
    mock = MagicMock(side_effect=lambda *_: copy.deepcopy(model_reply))
    monkeypatch.setattr("freehand.runtime.providers.Responses.send", mock)
    return mock


@pytest.fixture(name="runtime")
async def runtime_fixture(payload):
    value = adapter.FreehandRuntime()
    try:
        await value.start(payload)
        yield value
    finally:
        await value.stop()


def test_descriptor_claims_lifecycle_and_system_instructions():
    from jsonschema import Draft202012Validator

    descriptor = json.loads(
        (ROOT / "adapters/python/freehand/freehand.fabric-adapter.json").read_text()
    )
    schema = json.loads(
        (ROOT / "schemas/adapter-contract/adapter-descriptor.schema.json").read_text()
    )
    Draft202012Validator(schema).validate(descriptor)
    assert descriptor["config"]["accepts"] == [
        "models",
        "models.base_url",
        "models.temperature",
        "models.top_p",
        "models.max_tokens",
        "instructions.system",
        "runtime.max_turns",
        "skills",
        "mcp",
        "tools.enabled",
        "tools.blocked",
    ]
    assert descriptor["config"]["system_instruction_modes"] == ["replace", "append"]
    assert descriptor["capabilities"] == dict.fromkeys(
        ["service", "streaming", "updates", "cancellation", "session_resume"], False
    )
    assert descriptor["telemetry"] == {"providers": {}}
    config = Draft202012Validator(descriptor["config_schema"])
    assert not config.is_valid({})
    assert not config.is_valid({"models": {}})
    assert not config.is_valid({"models": {"a": {}, "b": {}}})
    model = Draft202012Validator(descriptor["model_schema"])
    assert not model.is_valid(
        {"provider": "openai-chat", "model": "test", "api_key_env": "KEY"}
    )


@pytest.mark.parametrize("limit", [None, 1, 4096])
async def test_output_token_limit_maps_to_native_config(payload, mock_send, limit):
    payload["config"].models["default"].max_tokens = limit
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        assert runtime._agent.cfg["max_output_tokens"] == limit
        saved = json.loads((runtime._agent.h / "config.json").read_text())
        if limit is None:
            assert "max_output_tokens" not in saved
        else:
            assert saved["max_output_tokens"] == limit
        mock_send.assert_not_called()
    finally:
        await runtime.stop()


async def test_start_maps_config_without_inference(runtime, payload, mock_send):
    agent = runtime._agent
    assert agent.cfg["provider"] == "openai-responses"
    assert agent.cfg["model"] == "fixture-model"
    assert agent.cfg["api_base"] == "https://example.test/v1"
    assert agent.cfg["max_turns"] == 3
    assert (
        agent.cfg["workdir"] == payload["runtime_context"]["environment"]["workspace"]
    )
    assert agent.cfg["auth"] == "api_key"
    assert "fixture-key" not in (agent.h / "config.json").read_text()
    assert not agent.items
    mock_send.assert_not_called()


@pytest.mark.parametrize("auth", [None, "none"])
async def test_no_auth_does_not_use_ambient_key(payload, mock_send, auth):
    from jsonschema import Draft202012Validator

    model = payload["config"].models["default"]
    model.api_key_env = None
    model.settings = {} if auth is None else {"auth": auth}
    descriptor = json.loads(
        (ROOT / "adapters/python/freehand/freehand.fabric-adapter.json").read_text()
    )
    Draft202012Validator(descriptor["model_schema"]).validate(
        {
            "provider": model.provider,
            "model": model.model,
            "settings": model.settings,
            "base_url": model.base_url,
        }
    )
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        assert runtime._agent.credentials() == (None, "none")
        result = await runtime.invoke(
            contract.AgentRunRequest(input="Finish."),
            contract.RuntimeContext.from_mapping(payload["runtime_context"]),
        )
        assert result.status == "succeeded"
        assert mock_send.call_args.args[-2:] == (None, "none")
    finally:
        await runtime.stop()


async def test_harness_settings_control_native_output(payload):
    settings = {
        "bash_timeout_s": 5,
        "tool_output_max_chars": 80,
        "request_max_retries": 0,
        "retry_budget_s": 0.5,
    }
    payload["config"].harness = contract.AgentHarnessConfig(settings=settings)
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        for key, value in settings.items():
            assert runtime._agent.cfg[key] == value
        shown = runtime._agent.tool_bash({"command": "printf '%0300d' 0"}, 1)
        saved = runtime._agent.out_path(1).read_text()
        assert "0" * 300 in saved
        assert "0" * 300 not in shown
        assert runtime._agent.cfg["unbounded_connection_retries"] is True
    finally:
        await runtime.stop()


@pytest.mark.parametrize(
    "policy",
    [
        None,
        {"inherit": "all", "ignore_default_excludes": True},
        {
            "exclude": ["HIDDEN"],
            "set": {"FREEHAND_TEST_API_KEY": "reintroduced", "VISIBLE": "kept"},
        },
    ],
)
async def test_model_credential_is_not_available_to_bash(payload, policy):
    os.environ["VISIBLE"] = "kept"
    os.environ["HIDDEN"] = "hidden-value"
    if policy is not None:
        payload["config"].harness = contract.AgentHarnessConfig(
            settings={"shell_environment_policy": copy.deepcopy(policy)}
        )
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        shown = runtime._agent.tool_bash(
            {
                "command": 'printf "key=%s visible=%s hidden=%s" "$FREEHAND_TEST_API_KEY" "$VISIBLE" "$HIDDEN"'
            },
            1,
        )
        assert "key= visible=kept" in shown
        assert "fixture-key" not in shown
        assert "reintroduced" not in shown
        assert runtime._agent.credentials() == ("fixture-key", "api_key")
        if policy is not None:
            assert (
                payload["config"].harness.settings["shell_environment_policy"] == policy
            )
            if "exclude" in policy:
                assert "hidden-value" not in shown
    finally:
        await runtime.stop()


async def test_native_shell_filter_preserves_runtime_home(payload):
    os.environ["FREEHAND_FILTER_TEST_SECRET"] = "should-not-reach-bash"
    payload["config"].harness = contract.AgentHarnessConfig(
        settings={
            "shell_environment_policy": {
                "inherit": "none",
                "set": {"VISIBLE": "selected"},
            }
        }
    )
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        shown = runtime._agent.tool_bash(
            {
                "command": 'printf "visible=%s home=%s secret=%s" "$VISIBLE" "$FREEHAND_HOME" "$FREEHAND_FILTER_TEST_SECRET"'
            },
            1,
        )
        assert "visible=selected" in shown
        assert f"home={runtime._agent.h.parent / 'home'}" in shown
        assert "should-not-reach-bash" not in shown
        assert payload["config"].harness.settings["shell_environment_policy"][
            "set"
        ] == {"VISIBLE": "selected"}
    finally:
        await runtime.stop()


@pytest.mark.parametrize("provider", ["openai-responses", "openai-chat", "anthropic"])
async def test_reasoning_effort_uses_native_protocol_mapping(payload, provider):
    model = payload["config"].models["default"]
    model.provider = provider
    model.model = "claude-opus-5-5" if provider == "anthropic" else "gpt-6-astra"
    model.settings = {"reasoning_effort": "max"}
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        agent = runtime._agent
        if provider == "openai-responses":
            assert agent.provider.body(agent, False)["reasoning"]["effort"] == "max"
        elif provider == "openai-chat":
            assert agent.provider.body(agent)["reasoning_effort"] == "max"
        else:
            assert agent.provider.params(agent)["output_config"]["effort"] == "max"
    finally:
        await runtime.stop()


@pytest.mark.parametrize("tier", [None, "priority", "custom-provider-tier"])
async def test_processing_tier_preserves_native_request_value(payload, tier):
    payload["config"].models["default"].settings = {"service_tier": tier}
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        body = runtime._agent.provider.body(runtime._agent, False)
        if tier is None:
            assert "service_tier" not in body
        else:
            assert body["service_tier"] == tier
    finally:
        await runtime.stop()


async def test_context_window_is_native_metadata_without_enabling_compaction(payload):
    from freehand.runtime import compaction

    payload["config"].models["default"].settings = {"context_window": 131072}
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        cfg = runtime._agent.cfg
        assert cfg["context_window"] == 131072
        assert compaction.settings(cfg)["enabled"] is False
        assert compaction.threshold(cfg, compaction.settings(cfg)) == 131072 - 16384
        assert "context_window" not in runtime._agent.provider.body(
            runtime._agent, False
        )
    finally:
        await runtime.stop()


async def test_opt_in_native_compaction_preserves_invocation_accounting(
    payload, mock_send
):
    payload["config"].harness = contract.AgentHarnessConfig(
        settings={
            "compaction": {
                "enabled": True,
                "threshold_tokens": 1,
                "keep_recent_tokens": 0,
            }
        }
    )
    runtime = adapter.FreehandRuntime()
    context = contract.RuntimeContext.from_mapping(payload["runtime_context"])
    try:
        await runtime.start(payload)
        await runtime.invoke(
            contract.AgentRunRequest(input="First task evidence."), context
        )
        result = await runtime.invoke(
            contract.AgentRunRequest(input="Continue from evidence."), context
        )
        assert result.status == "succeeded"
        assert mock_send.call_count == 3  # First reply, summary, second reply.
        assert result.usage.input_tokens == 16
        assert result.usage.output_tokens == 8
        assert result.usage.cost_usd is None
        assert "compacted into" in json.dumps(runtime._agent.items)
    finally:
        await runtime.stop()


@pytest.mark.parametrize("stream", [None, True, False])
async def test_native_provider_streaming_is_separate_from_fabric_streaming(
    payload, stream
):
    if stream is not None:
        payload["config"].models["default"].settings = {"stream": stream}
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        assert runtime._agent.provider.body(runtime._agent, False)["stream"] is (
            True if stream is None else stream
        )
    finally:
        await runtime.stop()


@pytest.mark.parametrize(
    "extra", [None, {"chat_template_kwargs": {"enable_thinking": False}}]
)
async def test_native_request_extras_combine_with_normalized_sampling(payload, extra):
    from jsonschema import Draft202012Validator

    model = payload["config"].models["default"]
    model.provider = "openai-chat"
    model.temperature = 0.25
    model.settings = {"request_extra": extra}
    descriptor = json.loads(
        (ROOT / "adapters/python/freehand/freehand.fabric-adapter.json").read_text()
    )
    Draft202012Validator(descriptor["model_schema"]).validate(
        {
            "provider": model.provider,
            "model": model.model,
            "base_url": model.base_url,
            "api_key_env": model.api_key_env,
            "temperature": model.temperature,
            "settings": model.settings,
        }
    )
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        body = runtime._agent.provider.body(runtime._agent)
        assert body["temperature"] == 0.25
        if extra:
            assert body["chat_template_kwargs"] == extra["chat_template_kwargs"]
        assert body["model"] == model.model
    finally:
        await runtime.stop()


async def test_mcp_configuration_is_private_and_removed_at_stop(payload, tmp_path):
    ambient = tmp_path / "ambient-home"
    ambient.mkdir()
    (ambient / "config.json").write_text(
        '{"mcp_servers": {"ambient": {"command": "false"}}}'
    )
    os.environ["FREEHAND_HOME"] = str(ambient)
    payload["config"].mcp = contract.AgentMcpConfig(
        servers={
            "selected": contract.AgentMcpServerConfig(
                transport="stdio", url=sys.executable
            )
        }
    )
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        home = Path(
            runtime._agent.cfg["shell_environment_policy"]["set"]["FREEHAND_HOME"]
        )
        assert home != ambient
        assert set(json.loads((home / "config.json").read_text())["mcp_servers"]) == {
            "selected"
        }
        assert os.environ["FREEHAND_HOME"] == str(ambient)
        assert "ambient" not in runtime._agent.prompt
    finally:
        await runtime.stop()
    assert not home.exists()
    assert (ambient / "config.json").exists()


@pytest.mark.parametrize("mode", [None, "replace", "append"])
async def test_system_instructions_are_literal_and_stable_across_warm_turns(
    payload, context, mock_send, model_reply, mode
):
    content = "Review exactly once: {transcript_path}, {image_part}, and {{literal}}."
    value = {"content": content}
    if mode is not None:
        value["mode"] = mode
    payload["config"].instructions = contract.AgentInstructionsConfig.from_mapping(
        {"system": value}
    )
    runtime = adapter.FreehandRuntime()
    seen = []

    def send(*_):
        seen.append(runtime._agent.prompt)
        return copy.deepcopy(model_reply)

    mock_send.side_effect = send
    try:
        await runtime.start(payload)
        prompt = runtime._agent.prompt
        assert prompt.count(content) == 1
        if mode == "append":
            assert prompt.startswith("You are a coding agent.")
            assert str(runtime._agent.h / "transcript.json") in prompt
            assert prompt.endswith("\n\n" + content)
        else:
            assert prompt == content
        assert (runtime._agent.h / "prompt.md").read_text() == prompt
        mock_send.assert_not_called()
        payload["config"].instructions.system.content = "Changed after startup."
        for text in ("First review.", "Follow-up review."):
            result = await runtime.invoke(contract.AgentRunRequest(input=text), context)
            assert result.status == "succeeded"
        assert seen == [prompt, prompt]
    finally:
        await runtime.stop()


async def test_system_instructions_do_not_leak_between_runtimes(payload, tmp_path):
    home = tmp_path / "ambient-freehand"
    home.mkdir()
    (home / "AGENTS.md").write_text("Ambient instruction must not be loaded.")
    (tmp_path / "AGENTS.md").write_text("Project instruction must not be loaded.")
    os.environ["FREEHAND_HOME"] = str(home)
    payload["config"].instructions = contract.AgentInstructionsConfig(
        system=contract.AgentInstructionConfig(content="First runtime's instruction.")
    )
    first, second = adapter.FreehandRuntime(), adapter.FreehandRuntime()
    try:
        await first.start(payload)
        payload["config"].instructions = None
        await second.start(payload)
        assert first._agent.prompt == "First runtime's instruction."
        assert "First runtime's instruction." not in second._agent.prompt
        assert second._agent.prompt.startswith("You are a coding agent.")
        for runtime in (first, second):
            assert "Ambient instruction" not in runtime._agent.prompt
            assert "Project instruction" not in runtime._agent.prompt
    finally:
        await first.stop()
        await second.stop()


@pytest.mark.parametrize("part", ["instructions_extension", "system_extension"])
async def test_unsupported_instruction_options_fail_before_creating_state(
    payload, part
):
    instructions = contract.AgentInstructionsConfig(
        system=contract.AgentInstructionConfig(content="Review the code.")
    )
    if part == "instructions_extension":
        instructions.extensions["unknown"] = True
    else:
        instructions.system.extensions["unknown"] = True
    payload["config"].instructions = instructions
    runtime = adapter.FreehandRuntime()
    with pytest.raises(lifecycle.LifecycleError) as caught:
        await runtime.start(payload)
    assert caught.value.code == "freehand_unsupported_config"
    assert runtime._directory is None


async def test_invoke_returns_standard_result_and_usage(runtime, context, mock_send):
    result = await runtime.invoke(contract.AgentRunRequest(input="Finish."), context)
    assert result.status == "succeeded"
    assert result.output == {"response": "done"}
    assert result.usage.input_tokens == 8
    assert result.usage.cached_input_tokens == 2
    assert result.usage.input_tokens_include_cache is True
    assert result.usage.output_tokens == 4
    assert result.usage.total_tokens == 12
    assert result.usage.cost_usd is None
    assert mock_send.call_count == 1


async def test_warm_history_and_usage_are_isolated(
    runtime, payload, context, monkeypatch, model_reply
):
    from freehand.runtime.providers import Responses

    def reply(agent, *_):
        result = copy.deepcopy(model_reply)
        text = "remembered" if "bluebird" in json.dumps(agent.items[:-1]) else "new"
        result["output"][0]["content"][0]["text"] = text
        return result

    monkeypatch.setattr(Responses, "send", lambda self, *args: reply(*args))
    await runtime.invoke(contract.AgentRunRequest(input="Remember bluebird."), context)
    second = await runtime.invoke(
        contract.AgentRunRequest(input="What was it?"), context
    )
    assert second.output["response"] == "remembered"
    assert second.usage.input_tokens == 8
    assert runtime._agent.meta["input_tokens"] == 16
    other = adapter.FreehandRuntime()
    try:
        await other.start(payload)
        assert other._agent.h != runtime._agent.h
        result = await other.invoke(
            contract.AgentRunRequest(input="What was it?"), context
        )
        assert result.output["response"] == "new"
    finally:
        await other.stop()


async def test_native_evidence_survives_stop_and_keeps_prior_invocations(
    payload, tmp_path, mock_send
):
    payload["config"].harness = contract.AgentHarnessConfig(
        settings={"capture_native_artifacts": True}
    )
    payload["runtime_context"]["artifacts"]["root"] = str(tmp_path / "artifacts")
    context = contract.RuntimeContext.from_mapping(payload["runtime_context"])
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        assert "capture_native_artifacts" not in runtime._agent.cfg
        first = await runtime.invoke(
            contract.AgentRunRequest(input="First evidence."), context
        )
        paths = [
            Path(context.artifacts.root) / artifact.path for artifact in first.artifacts
        ]
        original = {path: path.read_bytes() for path in paths}
        second = await runtime.invoke(
            contract.AgentRunRequest(input="Second evidence."), context
        )
        assert {artifact.kind for artifact in first.artifacts} == {
            "native_transcript",
            "native_journal",
        }
        assert {artifact.kind for artifact in second.artifacts} == {
            "native_transcript",
            "native_journal",
        }
        second_transcript = next(
            Path(context.artifacts.root) / artifact.path
            for artifact in second.artifacts
            if artifact.kind == "native_transcript"
        )
        assert "Second evidence." in second_transcript.read_text()
        assert not set(artifact.path for artifact in first.artifacts).intersection(
            artifact.path for artifact in second.artifacts
        )
    finally:
        await runtime.stop()
    assert all(path.read_bytes() == data for path, data in original.items())
    assert all("fixture-key" not in data.decode() for data in original.values())


async def test_native_failure_preserves_requested_evidence(
    payload, tmp_path, mock_send
):
    payload["config"].harness = contract.AgentHarnessConfig(
        settings={"capture_native_artifacts": True}
    )
    payload["runtime_context"]["artifacts"]["root"] = str(tmp_path / "artifacts")
    context = contract.RuntimeContext.from_mapping(payload["runtime_context"])
    mock_send.side_effect = ValueError("provider failure")
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        result = await runtime.invoke(
            contract.AgentRunRequest(input="Keep failure evidence."), context
        )
        assert result.status == "failed"
        assert any(
            artifact.kind == "native_transcript" for artifact in result.artifacts
        )
    finally:
        await runtime.stop()


async def test_native_capture_requires_an_output_root_before_inference(
    payload, mock_send
):
    payload["config"].harness = contract.AgentHarnessConfig(
        settings={"capture_native_artifacts": True}
    )
    runtime = adapter.FreehandRuntime()
    with pytest.raises(lifecycle.LifecycleError) as error:
        await runtime.start(payload)
    assert error.value.code == "freehand_artifacts_required"
    assert runtime._directory is None
    mock_send.assert_not_called()


async def test_native_turn_limit_is_a_failure_with_partial_usage(
    runtime, context, model_reply, mock_send
):
    runtime._agent.cfg["max_turns"] = 1
    model_reply["status"] = "incomplete"
    result = await runtime.invoke(contract.AgentRunRequest(input="Continue."), context)
    assert result.status == "failed"
    assert result.error.extensions["native_status"] == "stopped_max_turns"
    assert result.usage.input_tokens == 8
    assert mock_send.call_count == 1


@pytest.mark.parametrize("usage", [None, {}, {"output_tokens": 4}])
async def test_missing_counters_remain_unknown(
    runtime, context, model_reply, mock_send, usage
):
    model_reply["usage"] = usage
    result = await runtime.invoke(contract.AgentRunRequest(input="Finish."), context)
    assert result.usage.input_tokens is None
    assert result.usage.cached_input_tokens is None
    assert result.usage.cost_usd is None
    assert result.usage.total_tokens is None


async def test_estimated_native_cost_is_not_reported(
    runtime, context, model_reply, mock_send
):
    runtime._agent.cfg["pricing_per_token"] = {"input": 1, "output": 1}
    result = await runtime.invoke(contract.AgentRunRequest(input="Finish."), context)
    assert runtime._agent.meta["cost_usd"] > 0
    assert result.usage.cost_usd is None


async def test_provider_reported_cost_is_invocation_local(
    runtime, context, model_reply, mock_send
):
    model_reply["usage"]["cost_usd"] = 0.25
    first = await runtime.invoke(contract.AgentRunRequest(input="One."), context)
    second = await runtime.invoke(contract.AgentRunRequest(input="Two."), context)
    assert first.usage.cost_usd == second.usage.cost_usd == 0.25


async def test_exception_is_sanitized_and_runtime_cannot_continue(
    runtime, context, mock_send
):
    mock_send.side_effect = ValueError("private provider response fixture-key")
    result = await runtime.invoke(contract.AgentRunRequest(input="Finish."), context)
    assert result.status == "failed"
    assert result.error.code == "freehand_execution_failed"
    assert "fixture-key" not in json.dumps(result.to_mapping())
    with pytest.raises(lifecycle.LifecycleError, match="Start a new"):
        await runtime.invoke(contract.AgentRunRequest(input="Again."), context)


async def test_deadline_aborts_native_work_and_rejects_later_invocations(
    runtime, context, monkeypatch
):
    entered = threading.Event()
    finished = threading.Event()
    agent = runtime._agent

    def blocking_send(*_):
        entered.set()
        try:
            agent._cancel.wait(3)
            agent._check_cancel()
        finally:
            finished.set()

    monkeypatch.setattr(agent.provider, "send", blocking_send)
    deadline = asyncio.timeout(None)
    monkeypatch.setattr(adapter.asyncio, "timeout_at", lambda _: deadline)
    pending = asyncio.create_task(
        runtime.invoke(contract.AgentRunRequest(input="Wait."), context)
    )
    assert await asyncio.to_thread(entered.wait, 5)
    deadline.reschedule(asyncio.get_running_loop().time())
    result = await pending
    assert entered.is_set() and finished.is_set()
    assert result.error.code == "timeout"
    assert result.error.extensions["owner"] == "fabric_runtime"
    assert runtime._task is None


async def test_deadline_kills_the_native_shell_process(
    runtime, context, model_reply, mock_send, tmp_path, monkeypatch
):
    model_reply["output"] = [
        {
            "type": "function_call",
            "name": "bash",
            "call_id": "shell-deadline",
            "arguments": json.dumps(
                {"command": "echo $$ > shell.pid; sleep 60", "timeout_s": 60}
            ),
        }
    ]
    deadline = asyncio.timeout(None)
    readiness = asyncio.timeout(5)
    monkeypatch.setattr(adapter.asyncio, "timeout_at", lambda _: deadline)
    pending = asyncio.create_task(
        runtime.invoke(contract.AgentRunRequest(input="Run the command."), context)
    )
    async with readiness:
        while not (tmp_path / "shell.pid").exists():
            await asyncio.sleep(0.01)
    deadline.reschedule(asyncio.get_running_loop().time())
    result = await pending
    assert result.error.code == "timeout"
    pid = int((tmp_path / "shell.pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


async def test_caller_cancellation_finishes_native_work(runtime, context, monkeypatch):
    entered = threading.Event()
    finished = threading.Event()
    agent = runtime._agent

    def blocking_send(*_):
        entered.set()
        try:
            agent._cancel.wait(3)
            agent._check_cancel()
        finally:
            finished.set()

    monkeypatch.setattr(agent.provider, "send", blocking_send)
    invocation = asyncio.create_task(
        runtime.invoke(contract.AgentRunRequest(input="Wait."), context)
    )
    assert await asyncio.to_thread(entered.wait, 3)
    invocation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await invocation
    assert finished.is_set()
    assert runtime._task is None


@pytest.mark.parametrize("stop_before_release", [False, True])
async def test_unconfirmed_cleanup_keeps_state_until_worker_finishes(
    runtime, context, monkeypatch, model_reply, stop_before_release
):
    entered, release = threading.Event(), threading.Event()

    def blocked_send(*_):
        entered.set()
        release.wait()
        return model_reply

    monkeypatch.setattr(runtime._agent.provider, "send", blocked_send)
    close = MagicMock()
    monkeypatch.setattr(runtime._agent.provider, "close", close, raising=False)
    monkeypatch.setattr(adapter, "_CLEANUP_SECONDS", 0.01)
    deadline = asyncio.timeout(None)
    monkeypatch.setattr(adapter.asyncio, "timeout_at", lambda _: deadline)
    root = Path(runtime._directory.name)
    pending = asyncio.create_task(
        runtime.invoke(contract.AgentRunRequest(input="Wait."), context)
    )
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        deadline.reschedule(asyncio.get_running_loop().time())
        with pytest.raises(lifecycle.LifecycleError) as caught:
            await pending
        assert caught.value.code == "cleanup_unconfirmed"
        assert root.exists()
        assert runtime._task is not None
        if stop_before_release:
            with pytest.raises(lifecycle.LifecycleError) as caught:
                await runtime.stop()
            assert caught.value.code == "cleanup_unconfirmed"
            assert root.exists()
            close.assert_not_called()
            assert runtime._cleanup_thread.is_alive()
    finally:
        release.set()
        if runtime._task is not None:
            await asyncio.wait_for(asyncio.shield(runtime._task), 5)
        if not pending.done():
            await pending
        if runtime._cleanup_thread is not None:
            await asyncio.to_thread(runtime._cleanup_thread.join, 5)
            assert not runtime._cleanup_thread.is_alive()
    await runtime.stop()
    close.assert_called_once()
    assert not root.exists()


@pytest.mark.parametrize("failure", ["abort", "provider"])
async def test_stop_removes_idle_session_even_when_cleanup_raises(
    runtime, monkeypatch, failure
):
    root = Path(runtime._directory.name)
    close = MagicMock(
        side_effect=RuntimeError("provider close failed")
        if failure == "provider"
        else None
    )
    monkeypatch.setattr(runtime._agent.provider, "close", close, raising=False)
    if failure == "abort":
        monkeypatch.setattr(
            runtime,
            "_abort",
            AsyncMock(
                side_effect=lifecycle.LifecycleError(
                    "cleanup_unconfirmed", "abort failed"
                )
            ),
        )
    with pytest.raises((RuntimeError, lifecycle.LifecycleError)):
        await runtime.stop()
    close.assert_called_once()
    assert not root.exists()
    assert runtime._agent is None
    assert runtime._directory is None


async def test_concurrent_invoke_is_rejected(
    runtime, context, monkeypatch, model_reply
):
    entered = threading.Event()
    release = threading.Event()

    def blocking_send(*_):
        entered.set()
        assert release.wait(3)
        return model_reply

    monkeypatch.setattr(runtime._agent.provider, "send", blocking_send)
    first = asyncio.create_task(
        runtime.invoke(contract.AgentRunRequest(input="One."), context)
    )
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        with pytest.raises(lifecycle.LifecycleError) as caught:
            await runtime.invoke(contract.AgentRunRequest(input="Two."), context)
        assert caught.value.code == "runtime_busy"
    finally:
        release.set()
        await first


async def test_stop_removes_session_and_sibling_trace_and_is_idempotent(payload):
    runtime = adapter.FreehandRuntime()
    await runtime.start(payload)
    root = Path(runtime._directory.name)
    assert runtime._agent.trace.dir.is_relative_to(root)
    assert runtime._agent.trace.dir.exists()
    await runtime.stop()
    assert not root.exists()
    await runtime.stop()


async def test_partial_start_cleanup(payload, monkeypatch):
    from nemo_fabric_adapters.freehand.native import FabricAgent

    monkeypatch.setattr(
        FabricAgent, "start", MagicMock(side_effect=ValueError("startup failed"))
    )
    runtime = adapter.FreehandRuntime()
    with pytest.raises(ValueError):
        await runtime.start(payload)
    root = Path(runtime._directory.name)
    await runtime.stop()
    assert not root.exists()


async def test_credentials_do_not_fall_back_to_saved_login(runtime, monkeypatch):
    mock_store = MagicMock(side_effect=AssertionError("ambient credentials accessed"))
    monkeypatch.setattr("freehand.runtime.providers._auth.Store", mock_store)
    assert runtime._agent.credentials() == ("fixture-key", "api_key")
    os.environ.pop("FREEHAND_TEST_API_KEY")
    with pytest.raises(RuntimeError, match="unavailable"):
        runtime._agent.credentials()
    mock_store.assert_not_called()


@pytest.mark.parametrize("provider", ["openai-responses", "openai-chat", "anthropic"])
async def test_provider_selection(payload, provider):
    payload["config"].models["default"].provider = provider
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        assert runtime._agent.provider.name == provider
    finally:
        await runtime.stop()


@pytest.mark.parametrize(
    "change,code",
    [
        (lambda c: c.models.clear(), "freehand_model_required"),
        (
            lambda c: c.models.update(other=c.models["default"]),
            "freehand_model_required",
        ),
        (
            lambda c: setattr(c.models["default"], "provider", "unsupported"),
            "freehand_invalid_provider",
        ),
        (
            lambda c: setattr(
                c.models["default"], "api_key_env", "ABSENT_FREEHAND_CREDENTIAL"
            ),
            "freehand_missing_credential",
        ),
        (
            lambda c: setattr(c.models["default"], "temperature", 0.5),
            "freehand_invalid_sampling_config",
        ),
        (
            lambda c: setattr(
                c, "harness", contract.AgentHarnessConfig(settings={"unused": True})
            ),
            "freehand_unsupported_harness_setting",
        ),
        (
            lambda c: setattr(
                c, "skills", contract.AgentSkillConfig(extensions={"unsupported": True})
            ),
            "freehand_unsupported_skills",
        ),
    ],
)
async def test_start_rejects_unsupported_configuration_before_creating_state(
    payload, change, code
):
    change(payload["config"])
    runtime = adapter.FreehandRuntime()
    with pytest.raises(lifecycle.LifecycleError) as caught:
        await runtime.start(payload)
    assert caught.value.code == code
    assert runtime._agent is None and runtime._directory is None


async def test_missing_harness_is_actionable(payload, monkeypatch):
    monkeypatch.setattr(
        adapter,
        "version",
        MagicMock(side_effect=adapter.PackageNotFoundError("freehand-ai")),
    )
    runtime = adapter.FreehandRuntime()
    with pytest.raises(lifecycle.LifecycleError, match="separately") as caught:
        await runtime.start(payload)
    assert caught.value.code == "freehand_not_installed"
    assert runtime._agent is None and runtime._directory is None


@pytest.mark.parametrize("installed_version", ["0.1.1", "0.1.3", "0.2.0"])
async def test_unsupported_harness_fails_before_native_import(
    payload, monkeypatch, installed_version
):
    monkeypatch.setattr(adapter, "version", lambda _: installed_version)
    monkeypatch.setitem(sys.modules, "nemo_fabric_adapters.freehand.native", None)
    runtime = adapter.FreehandRuntime()
    with pytest.raises(lifecycle.LifecycleError, match="0.1.2") as caught:
        await runtime.start(payload)
    assert caught.value.code == "freehand_unsupported_version"
    assert caught.value.metadata == {
        "installed_version": installed_version,
        "supported_version": "0.1.2",
    }
    assert runtime._agent is None and runtime._directory is None


async def test_harness_import_failure_is_actionable(payload, monkeypatch):
    monkeypatch.setitem(sys.modules, "nemo_fabric_adapters.freehand.native", None)
    runtime = adapter.FreehandRuntime()
    with pytest.raises(lifecycle.LifecycleError, match="separately") as caught:
        await runtime.start(payload)
    assert caught.value.code == "freehand_not_installed"


async def test_missing_bash_fails_before_creating_state(payload, monkeypatch):
    monkeypatch.setattr(adapter.shutil, "which", lambda _: None)
    runtime = adapter.FreehandRuntime()
    with pytest.raises(lifecycle.LifecycleError) as caught:
        await runtime.start(payload)
    assert caught.value.code == "freehand_bash_missing"
    assert runtime._directory is None


async def test_native_exception_timeout_is_not_fabric_deadline(
    runtime, context, mock_send
):
    # A completed worker exception must not be mislabelled as cleanup failure
    # or as a Fabric-owned invocation deadline.
    mock_send.side_effect = TimeoutError("native timeout")
    runtime._agent.cfg["request_max_retries"] = 0
    runtime._agent.cfg["stream_max_retries"] = 0
    result = await runtime.invoke(contract.AgentRunRequest(input="Finish."), context)
    assert result.status == "failed"
    assert result.error.code != "timeout"


async def test_expired_deadline_does_not_clear_native_cancellation(
    runtime, context, mock_send
):
    await runtime.invoke(
        contract.AgentRunRequest(input="Previous invocation."), context
    )
    before = (runtime._agent.h / "transcript.json").read_bytes()
    mock_send.reset_mock()
    submit = runtime._agent.submit
    runtime._agent.submit = MagicMock(wraps=submit)
    context.deadline_millis = 1
    result = await runtime.invoke(contract.AgentRunRequest(input="Finish."), context)
    assert result.error.code == "timeout"
    assert result.usage is None
    assert runtime._task is None
    runtime._agent.submit.assert_not_called()
    mock_send.assert_not_called()
    assert (runtime._agent.h / "transcript.json").read_bytes() == before


async def test_provider_close_failure_still_removes_session(payload, monkeypatch):
    runtime = adapter.FreehandRuntime()
    await runtime.start(payload)
    root = Path(runtime._directory.name)
    monkeypatch.setattr(
        runtime._agent.provider,
        "close",
        MagicMock(side_effect=ValueError("close")),
        raising=False,
    )
    with pytest.raises(ValueError):
        await runtime.stop()
    assert not root.exists()
    await runtime.stop()


def test_chat_missing_usage_is_not_synthesized():
    from nemo_fabric_adapters.freehand.native import ObservedChat

    usage = ObservedChat.usage({})
    assert usage["input_tokens"] is None
    assert usage["output_tokens"] is None
    assert usage["input_tokens_details"]["cached_tokens"] is None


async def test_large_context_uses_native_model_request(runtime, context, mock_send):
    result = await runtime.invoke(
        contract.AgentRunRequest(input="x" * (16 * 1024 * 1024 + 1)), context
    )
    assert result.status == "succeeded"
    mock_send.assert_called_once()


async def test_native_transcript_edits_are_used_on_next_invocation(
    runtime, context, mock_send
):
    await runtime.invoke(
        contract.AgentRunRequest(input="Discard this history."), context
    )
    transcript = runtime._agent.h / "transcript.json"
    transcript.write_text(
        json.dumps(
            {
                "items": [
                    runtime._agent.provider.user(
                        [{"type": "input_text", "text": "Retain this replacement."}]
                    )
                ]
            }
        )
    )
    result = await runtime.invoke(contract.AgentRunRequest(input="Continue."), context)
    assert result.status == "succeeded"
    messages = json.dumps(runtime._agent.items)
    assert "Retain this replacement." in messages
    assert "Discard this history." not in messages
    assert mock_send.call_count == 2


def test_entrypoint_exits_on_eof():
    code = """
import sys
import importlib.abc
import runpy

class BlockNative(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "freehand" or fullname.startswith("freehand."):
            raise ImportError("native harness imports blocked")

sys.meta_path.insert(0, BlockNative())
runpy.run_module("nemo_fabric_adapters.freehand.adapter", run_name="__main__")
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        input="",
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""


async def test_requested_capture_failure_keeps_model_result(
    payload, tmp_path, mock_send
):
    payload["config"].harness = contract.AgentHarnessConfig(
        settings={"capture_native_artifacts": True}
    )
    root = tmp_path / "not-a-directory"
    root.write_text("occupied")
    payload["runtime_context"]["artifacts"]["root"] = str(root)
    context = contract.RuntimeContext.from_mapping(payload["runtime_context"])
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        result = await runtime.invoke(
            contract.AgentRunRequest(input="Finish."), context
        )
        assert result.status == "succeeded"
        assert result.extensions["native_artifact_errors"] == [
            "artifact_directory_unavailable"
        ]
        assert result.artifacts == []
    finally:
        await runtime.stop()


async def test_capture_ignores_existing_freehand_symlink(payload, tmp_path, mock_send):
    root = tmp_path / "artifacts"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "freehand").symlink_to(outside, target_is_directory=True)
    payload["config"].harness = contract.AgentHarnessConfig(
        settings={"capture_native_artifacts": True}
    )
    payload["runtime_context"]["artifacts"]["root"] = str(root)
    context = contract.RuntimeContext.from_mapping(payload["runtime_context"])
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        result = await runtime.invoke(
            contract.AgentRunRequest(input="Finish."), context
        )
        assert result.artifacts
        assert not list(outside.iterdir())
        assert all(
            (root / item.path).resolve().is_relative_to(root)
            for item in result.artifacts
        )
    finally:
        await runtime.stop()


async def test_disabled_bash_keeps_servers_without_command_note(payload):
    payload["config"].tools = contract.AgentToolsConfig(enabled=[])
    payload["config"].mcp = contract.AgentMcpConfig(
        servers={
            "docs": contract.AgentMcpServerConfig(
                transport="stdio", url="python", args=["server.py"]
            )
        }
    )
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        assert "<mcp_servers>" not in runtime._agent.prompt
        home = Path(runtime._directory.name) / "home" / "config.json"
        assert "docs" in json.loads(home.read_text())["mcp_servers"]
    finally:
        await runtime.stop()


async def test_incomplete_evidence_copy_is_removed(
    payload, tmp_path, mock_send, monkeypatch
):
    from contextlib import contextmanager

    original_open = Path.open

    @contextmanager
    def failing_output(path, *args, **kwargs):
        with original_open(path, *args, **kwargs) as stream:
            output = MagicMock(wraps=stream)

            def fail_write(data):
                stream.write(data)
                raise OSError("fixture copy failure")

            output.write.side_effect = fail_write
            yield output

    def open_with_failed_copy(path, *args, **kwargs):
        if args and args[0] == "xb" and path.is_relative_to(root):
            return failing_output(path, *args, **kwargs)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_with_failed_copy)
    payload["config"].harness = contract.AgentHarnessConfig(
        settings={"capture_native_artifacts": True}
    )
    root = tmp_path / "artifacts"
    payload["runtime_context"]["artifacts"]["root"] = str(root)
    context = contract.RuntimeContext.from_mapping(payload["runtime_context"])
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        result = await runtime.invoke(
            contract.AgentRunRequest(input="Finish."), context
        )
        assert result.status == "succeeded"
        assert result.artifacts == []
        assert result.extensions["native_artifact_errors"]
        assert not [p for p in root.rglob("*") if p.is_file()]
    finally:
        await runtime.stop()


@pytest.mark.parametrize(
    "input_tokens,output_tokens,expected_input",
    [
        (2**63, 2**63, 2**63),
        (2**64, 4, None),
        (10**400, 4, None),
    ],
)
async def test_usage_overflow_keeps_answer_and_runtime(
    runtime,
    context,
    mock_send,
    model_reply,
    input_tokens,
    output_tokens,
    expected_input,
):
    model_reply["usage"].update(input_tokens=input_tokens, output_tokens=output_tokens)
    for _ in range(2):
        result = await runtime.invoke(
            contract.AgentRunRequest(input="Finish."), context
        )
        assert result.status == "succeeded"
        assert result.output["response"] == "done"
        assert result.usage.input_tokens == expected_input
        assert result.usage.output_tokens == output_tokens
        assert result.usage.total_tokens is None


async def test_expired_invocation_does_not_relabel_prior_evidence(
    payload, tmp_path, mock_send
):
    payload["config"].harness = contract.AgentHarnessConfig(
        settings={"capture_native_artifacts": True}
    )
    root = tmp_path / "artifacts"
    payload["runtime_context"]["artifacts"]["root"] = str(root)
    context = contract.RuntimeContext.from_mapping(payload["runtime_context"])
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        first = await runtime.invoke(contract.AgentRunRequest(input="First."), context)
        assert first.artifacts
        before = sorted(p.relative_to(root) for p in root.rglob("*"))
        context.deadline_millis = 1
        result = await runtime.invoke(
            contract.AgentRunRequest(input="Never executed."), context
        )
        assert result.error.code == "timeout"
        assert result.artifacts == []
        assert result.usage is None
        assert sorted(p.relative_to(root) for p in root.rglob("*")) == before
    finally:
        await runtime.stop()


@pytest.mark.parametrize(
    "budget,code",
    [
        ({"native_artifact_max_bytes": 1}, "capture_byte_budget_exceeded"),
        ({"native_artifact_timeout_s": 0}, "capture_time_budget_exceeded"),
    ],
)
async def test_capture_budget_preserves_success_and_native_context(
    payload, tmp_path, mock_send, budget, code
):
    payload["config"].harness = contract.AgentHarnessConfig(
        settings={"capture_native_artifacts": True, **budget}
    )
    payload["runtime_context"]["artifacts"]["root"] = str(tmp_path / "artifacts")
    context = contract.RuntimeContext.from_mapping(payload["runtime_context"])
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        for text in ("First turn.", "Second turn."):
            result = await runtime.invoke(contract.AgentRunRequest(input=text), context)
            assert result.status == "succeeded"
            assert result.artifacts == []
            assert any(
                code in error for error in result.extensions["native_artifact_errors"]
            )
        transcript = (runtime._agent.h / "transcript.json").read_text()
        assert "First turn." in transcript and "Second turn." in transcript
        assert not any(name in runtime._agent.cfg for name in budget)
    finally:
        await runtime.stop()


@pytest.mark.parametrize("no_auth", [False, True])
async def test_endpoint_policy_rejects_before_native_start(payload, no_auth):
    model = payload["config"].models["default"]
    if no_auth:
        model.base_url = None
        model.settings = {"auth": "none"}
        code = "freehand_endpoint_required"
    else:
        model.base_url = "http://remote.example/v1"
        code = "freehand_invalid_endpoint"
    runtime = adapter.FreehandRuntime()
    with pytest.raises(lifecycle.LifecycleError) as error:
        await runtime.start(payload)
    assert error.value.code == code
    assert runtime._agent is None and runtime._directory is None


async def test_capture_deadline_returns_answer_during_blocked_io(
    payload, context, tmp_path, mock_send, monkeypatch
):
    entered, release = threading.Event(), threading.Event()
    deadline = asyncio.timeout(None)

    def blocked_export(agent, ctx, *, cancelled, **kwargs):
        entered.set()
        release.wait(5)
        assert cancelled.is_set()
        return [], ["capture_time_budget_exceeded"]

    monkeypatch.setattr(adapter, "export_evidence", blocked_export)
    monkeypatch.setattr(adapter.asyncio, "timeout", lambda _: deadline)
    payload["config"].harness = contract.AgentHarnessConfig(
        settings={"capture_native_artifacts": True}
    )
    payload["runtime_context"]["artifacts"]["root"] = str(tmp_path / "artifacts")
    context = contract.RuntimeContext.from_mapping(payload["runtime_context"])
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        pending = asyncio.create_task(
            runtime.invoke(contract.AgentRunRequest(input="Finish."), context)
        )
        assert await asyncio.to_thread(entered.wait, 5)
        deadline.reschedule(asyncio.get_running_loop().time())
        result = await pending
        assert result.status == "succeeded"
        assert result.extensions["native_artifact_errors"] == [
            "capture_time_budget_exceeded"
        ]
        assert not runtime._capture_task.done()
        second = await runtime.invoke(
            contract.AgentRunRequest(input="Continue."), context
        )
        assert second.status == "succeeded"
        assert second.extensions["native_artifact_errors"] == [
            "previous_capture_pending"
        ]
    finally:
        release.set()
        if runtime._capture_task is not None:
            await runtime._capture_task
        await runtime.stop()


@pytest.mark.parametrize("provider", ["openai-responses", "openai-chat"])
async def test_no_auth_native_session_headers_are_not_credentials(
    payload, api_server, provider, monkeypatch
):
    from nemo_fabric_adapters.freehand import transport

    # Apply the remote HTTPS rule even to the fixture's loopback URL, so a
    # session-affinity header misclassified as a credential fails the request.
    monkeypatch.setattr(transport, "CREDENTIAL_URL_PATTERN", r"^https://")
    model = payload["config"].models["default"]
    model.provider = provider
    model.base_url = f"{api_server}/v1"
    model.settings = {"auth": "none"}
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        result = await runtime.invoke(
            contract.AgentRunRequest(input="Say hello."),
            contract.RuntimeContext.from_mapping(payload["runtime_context"]),
        )
        assert result.status == "succeeded", result.to_mapping()
    finally:
        await runtime.stop()


@pytest.mark.parametrize(
    "cost,expected",
    [
        (10**400, None),
        (float("inf"), None),
        (float("nan"), None),
        (-1, None),
        (True, None),
        ("0.25", None),
        (0.0, 0.0),
        (0.25, 0.25),
    ],
)
async def test_raw_chat_usage_preserves_answer_counters_and_warm_runtime(
    payload, monkeypatch, cost, expected
):
    payload["config"].models["default"].provider = "openai-chat"
    raw = {
        "model": "fixture-model",
        "choices": [
            {
                "message": {"role": "assistant", "content": "done"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 8,
            "completion_tokens": 4,
            "prompt_tokens_details": {"cached_tokens": 2},
            "cost": cost,
        },
    }

    def send(provider, *_):
        # Parse an actual Chat reply rather than returning normalized usage.
        return provider.from_json(raw)

    monkeypatch.setattr("freehand.runtime.providers.Chat.send", send)
    runtime = adapter.FreehandRuntime()
    context = contract.RuntimeContext.from_mapping(payload["runtime_context"])
    try:
        await runtime.start(payload)
        for _ in range(2):
            result = await runtime.invoke(
                contract.AgentRunRequest(input="Finish."), context
            )
            assert result.status == "succeeded", result.to_mapping()
            assert result.output["response"] == "done"
            assert result.usage.input_tokens == 8
            assert result.usage.output_tokens == 4
            assert result.usage.cached_input_tokens == 2
            assert result.usage.total_tokens == 12
            assert result.usage.cost_usd == expected
        assert raw["usage"]["cost"] is cost
    finally:
        await runtime.stop()


@pytest.mark.parametrize(
    "usage",
    [
        {"prompt_tokens": float("inf"), "completion_tokens": 4},
        {
            "prompt_tokens": "invalid",
            "completion_tokens": 4,
            "prompt_tokens_details": {"cached_tokens": float("inf")},
        },
        ["invalid"],
    ],
)
def test_raw_chat_usage_invalid_optional_counters(usage):
    from nemo_fabric_adapters.freehand.native import ObservedChat

    parsed = ObservedChat().from_json(
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "done"},
                    "finish_reason": "stop",
                }
            ],
            "usage": usage,
        }
    )
    assert parsed["output"]["content"] == "done"
    assert parsed["usage"]["input_tokens"] is None
    assert parsed["usage"]["input_tokens_details"]["cached_tokens"] is None


@pytest.mark.parametrize("mode", ["replace", "append"])
async def test_skill_and_mcp_discovery_survive_native_compaction(
    payload, tmp_path, mock_send, mode
):
    skill = tmp_path / "review" / "SKILL.md"
    skill.parent.mkdir()
    skill.write_text("---\nname: review\ndescription: Review code.\n---\n")
    config = payload["config"]
    config.skills = contract.AgentSkillConfig(paths=[skill])
    config.mcp = contract.AgentMcpConfig(
        servers={"docs": contract.AgentMcpServerConfig(transport="stdio", url="true")}
    )
    config.instructions = contract.AgentInstructionsConfig(
        system=contract.AgentInstructionConfig(content="CUSTOM_POLICY", mode=mode)
    )
    config.harness = contract.AgentHarnessConfig(
        settings={
            "compaction": {
                "enabled": True,
                "threshold_tokens": 100000,
                "keep_recent_tokens": 0,
            }
        }
    )
    runtime = adapter.FreehandRuntime()
    try:
        await runtime.start(payload)
        context = contract.RuntimeContext.from_mapping(payload["runtime_context"])
        for number in range(3):
            result = await runtime.invoke(
                contract.AgentRunRequest(
                    input=f"Turn {number}: " + "old history " * 1000
                ),
                context,
            )
            assert result.status == "succeeded"
        assert runtime._agent.compact_context(force=True)
        result = await runtime.invoke(
            contract.AgentRunRequest(input="Continue after compaction."), context
        )
        assert result.status == "succeeded"
        prompt = runtime._agent.provider.body(runtime._agent, False)["instructions"]
        assert prompt.count("CUSTOM_POLICY") == 1
        assert prompt.count("<skills>") == 1
        assert str(skill) in prompt
        assert prompt.count("<mcp_servers>") == 1
        assert "nemo_fabric_adapters.freehand.mcp_cli" in prompt
        assert (runtime._agent.h / "prompt.md").read_text() == prompt
        assert "<skills>" not in json.dumps(runtime._agent.items)
        assert "<mcp_servers>" not in json.dumps(runtime._agent.items)
    finally:
        await runtime.stop()
