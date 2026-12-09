# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import gc
import json
import os
import queue
import subprocess
import sys
import time
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import pytest
from nemo_fabric import Fabric
from nemo_fabric_adapter_contract.codec import ContractValidationError
from nemo_fabric_adapter_contract.models import AgentConfig
from nemo_fabric_adapter_contract.models import AgentRunRequest
from nemo_fabric_adapter_contract.models import AgentRunResult
from nemo_fabric_adapter_contract.models import AgentRunStatus
from nemo_fabric_adapter_contract.models import RuntimeContext
from nemo_fabric_adapters.codex import adapter
from openai_codex import AsyncCodex, AsyncThread, AsyncTurnHandle, JsonRpcError
from openai_codex.types import TurnStatus


def lifecycle_start_payload(payload):
    config, context, _ = runtime_input(payload)
    return {
        **payload,
        "config": config,
        "runtime_context": context,
        "request": None,
    }


def runtime_input(payload):
    return (
        AgentConfig.from_mapping(payload["config"]),
        RuntimeContext.from_mapping(payload["runtime_context"]),
        payload["base_dir"],
    )


def lifecycle_invocation(payload):
    request = {
        key: value for key, value in payload["request"].items() if key != "request_id"
    }
    return AgentRunRequest.from_mapping(request), runtime_input(payload)[1]


def result_view(result: AgentRunResult) -> dict[str, Any]:
    assert isinstance(result, AgentRunResult)
    output = dict(result.output)
    raw_usage = output.get("usage")
    if isinstance(raw_usage, dict) and any(
        name in raw_usage for name in ("input_tokens", "output_tokens", "total_tokens")
    ):
        assert result.usage is not None
    output["failed"] = result.status is AgentRunStatus.FAILED
    output["error"] = None if result.error is None else result.error.to_mapping()
    return output


async def invoke_once_async(payload):
    runtime = adapter.CodexRuntime()
    await runtime.start(lifecycle_start_payload(payload))
    try:
        return result_view(await runtime.invoke(*lifecycle_invocation(payload)))
    finally:
        await runtime.stop()


def invoke_once(payload):
    return asyncio.run(invoke_once_async(payload))


def runtime_start_error(payload):
    async def scenario() -> adapter.lifecycle.LifecycleError:
        runtime = adapter.CodexRuntime()
        with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
            await runtime.start(lifecycle_start_payload(payload))
        return caught.value

    return asyncio.run(scenario())


@pytest.fixture(name="codex_payload")
def codex_payload_fixture(tmp_path, deadline_millis):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return {
        "agent_name": "codex-test",
        "base_dir": str(tmp_path),
        "config": {
            "harness": {
                "settings": {
                    "sandbox": "workspace-write",
                    "config_overrides": {
                        "features.web_search": False,
                        "model_reasoning_effort": "high",
                    },
                },
            },
            "models": {
                "default": {
                    "provider": "openai",
                    "model": "openai/gpt-5.4",
                }
            },
            "instructions": {
                "system": {"content": "Review carefully.", "mode": "replace"}
            },
            "runtime": {},
        },
        "runtime_context": {
            "deadline_millis": deadline_millis,
            "runtime_id": "runtime-1",
            "invocation_id": "invocation-1",
            "request_id": "request-1",
            "environment": {
                "environment_id": "environment-codex-1",
                "provider": "local",
                "control_location": "in_env_control",
                "ownership": "caller_owned",
                "workspace": str(workspace),
            },
            "artifacts": {"root": str(tmp_path / "artifacts")},
        },
        "request": {"input": "Inspect the change."},
    }


def configure_mcp(payload, servers):
    payload["config"]["mcp"] = {"servers": servers}


def successful_result(response="done"):
    return SimpleNamespace(
        id="turn-1",
        status=TurnStatus.completed,
        error=None,
        started_at=100,
        completed_at=101,
        duration_ms=1000,
        final_response=response,
        items=[
            {
                "id": "item-1",
                "type": "agentMessage",
                "phase": "final_answer",
                "text": response,
            }
        ],
        usage={"total": {"inputTokens": 10, "outputTokens": 3}},
    )


def test_agent_run_result_discards_oversized_token_count():
    result = adapter._agent_run_result(
        {"response": "done", "usage": {"input_tokens": 1 << 64}}
    )

    assert result.usage is None


@pytest.mark.parametrize("failed", [False, True])
def test_native_usage_preserves_known_counters_without_inventing_cost(failed):
    output = {
        "response": "done",
        "failed": failed,
        "usage": {
            "total": {
                "inputTokens": 40,
                "cachedInputTokens": 10,
                "outputTokens": 8,
                "totalTokens": 48,
            },
            "last": {"inputTokens": 3, "outputTokens": 1, "totalTokens": 4},
            "estimated_cost_usd": 0.25,
        },
    }

    result = adapter._agent_run_result(output)

    assert result.usage.to_mapping() == {
        "input_tokens": 40,
        "cached_input_tokens": 10,
        "input_tokens_include_cache": True,
        "output_tokens": 8,
        "total_tokens": 48,
    }
    assert result.usage.cost_usd is None
    assert result.output["usage"] == output["usage"]


def test_cumulative_usage_is_invocation_local_and_missing_counts_are_not_guessed():
    totals = dict.fromkeys(
        ("input_tokens", "cached_input_tokens", "output_tokens", "total_tokens"), 0
    )
    first = adapter._agent_run_result(
        {"usage": {"total": {"inputTokens": 40, "outputTokens": 8}}}, totals
    )
    second = adapter._agent_run_result(
        {
            "usage": {
                "total": {"inputTokens": 60, "outputTokens": 12, "cachedInputTokens": 5}
            }
        },
        totals,
    )
    assert first.usage.input_tokens == 40
    assert second.usage.input_tokens == 20
    assert second.usage.output_tokens == 4
    assert second.usage.cached_input_tokens is None
    assert second.usage.total_tokens is None
    adapter._agent_run_result({}, totals)
    missing_baseline = adapter._agent_run_result(
        {"usage": {"total": {"inputTokens": 90}}}, totals
    )
    assert missing_baseline.usage is None
    resumed = adapter._agent_run_result(
        {"usage": {"total": {"inputTokens": 100}}}, totals
    )
    assert resumed.usage.input_tokens == 10


@pytest.mark.parametrize("invalid", [-1, 1 << 64, True, 1.5, "20", None])
def test_native_usage_rejects_invalid_counters_independently(invalid):
    result = adapter._agent_run_result(
        {
            "usage": {"total": {"inputTokens": invalid, "outputTokens": 8}},
        }
    )
    assert result.usage.input_tokens is None
    assert result.usage.output_tokens == 8
    assert result.usage.cost_usd is None


def test_reset_cumulative_counter_rebaselines_without_negative_usage():
    totals = {"input_tokens": 40, "output_tokens": 8}
    reset = adapter._agent_run_result(
        {"usage": {"total": {"inputTokens": 10, "outputTokens": 12}}}, totals
    )
    assert reset.usage.input_tokens is None
    assert reset.usage.output_tokens == 4
    resumed = adapter._agent_run_result(
        {"usage": {"total": {"inputTokens": 20, "outputTokens": 14}}}, totals
    )
    assert resumed.usage.input_tokens == 10
    assert resumed.usage.output_tokens == 2


def mock_turn_handle(result=None):
    mock_handle = MagicMock(spec=AsyncTurnHandle)
    outcome = successful_result() if result is None else result
    if isinstance(outcome, BaseException):
        mock_handle.run.side_effect = outcome
    else:
        mock_handle.run.return_value = outcome
    mock_handle.interrupted = False

    async def mark_interrupted():
        mock_handle.interrupted = True

    mock_handle.interrupt.side_effect = mark_interrupted
    return mock_handle


def mock_thread(thread_id, result=None):
    mock_sdk_thread = MagicMock(spec=AsyncThread)
    mock_sdk_thread.id = thread_id
    mock_sdk_thread.handle = mock_turn_handle(result)
    mock_sdk_thread.turn.return_value = mock_sdk_thread.handle
    return mock_sdk_thread


def atif_plugin_config(output_directory: Path) -> dict[str, Any]:
    return {
        "version": 1,
        "components": [
            {
                "kind": "observability",
                "config": {
                    "version": 4,
                    "atif": {
                        "enabled": True,
                        "output_directory": str(output_directory),
                        "filename_template": "trajectory-{session_id}.atif.json",
                    },
                },
            }
        ],
    }


def relay_settings(tmp_path: Path, plugin_config: dict[str, Any]):
    return adapter.CodexRelaySettings(
        gateway=adapter.relay_gateway.RelayGatewayLaunch(
            executable=tmp_path / "nemo-relay",
            config_path=tmp_path / "relay" / "config.toml",
            bind="127.0.0.1:43210",
            url="http://127.0.0.1:43210",
            log_path=tmp_path / "relay" / "gateway.log",
        ),
        plugin_config=plugin_config,
    )


def install_mock_relay(monkeypatch, relay: adapter.CodexRelaySettings):
    monkeypatch.setattr(adapter, "prepare_codex_relay", MagicMock(return_value=relay))
    monkeypatch.setattr(
        adapter.relay_gateway,
        "start_relay_gateway",
        MagicMock(return_value=MagicMock()),
    )
    monkeypatch.setattr(adapter.relay_gateway, "stop_relay_gateway", MagicMock())


@pytest.fixture(name="mock_codex")
def mock_codex_fixture(monkeypatch):
    mock_codex = MagicMock(spec=AsyncCodex)
    mock_codex.instances = []
    mock_codex.next_thread_id = "thread-123"
    mock_codex.next_result = None
    mock_codex.next_thread = None
    mock_codex.mcp_auth_statuses = {}
    mock_codex.report_mcp_auth_statuses = True
    mock_codex.mcp_login_success = True
    mock_codex.mcp_login_error = None
    mock_codex.oauth_authorization_url = "https://auth.example.test/authorize"
    mock_codex.login_params = None
    mock_codex.global_notifications = queue.Queue()

    async def protocol_request(method, params, *, response_model):
        if method == "skills/extraRoots/set":
            return None
        if method == "mcpServerStatus/list":
            return response_model(
                data=[
                    {
                        "name": name,
                        "authStatus": status,
                        "resourceTemplates": [],
                        "resources": [],
                        "tools": {},
                    }
                    for name, status in mock_codex.mcp_auth_statuses.items()
                ]
            )
        if method == "mcpServer/oauth/login":
            mock_codex.login_params = params
            return response_model(authorizationUrl=mock_codex.oauth_authorization_url)
        raise AssertionError(f"unexpected Codex protocol request: {method}")

    async def next_notification():
        params = mock_codex.login_params
        assert params is not None
        return SimpleNamespace(
            method="mcpServer/oauthLogin/completed",
            payload=adapter.McpServerOauthLoginCompletedNotification(
                error=mock_codex.mcp_login_error,
                name=params["name"],
                success=mock_codex.mcp_login_success,
                threadId=params["threadId"],
            ),
        )

    mock_codex.skill_request = AsyncMock(side_effect=protocol_request)
    mock_codex.next_notification = AsyncMock(side_effect=next_notification)
    mock_codex.close_error = None

    def build_client(*, config):
        mock_client = MagicMock(spec=AsyncCodex)
        mock_client.config = config
        mock_client.closed = False
        mock_client.thread = None
        mock_client._client = SimpleNamespace(
            request=mock_codex.skill_request,
            next_notification=mock_codex.next_notification,
            _sync=SimpleNamespace(
                _router=SimpleNamespace(
                    _global_notifications=mock_codex.global_notifications
                )
            ),
        )

        async def close():
            if mock_codex.close_error is not None:
                raise mock_codex.close_error
            mock_client.closed = True

        async def thread_start(**kwargs):
            config = kwargs.get("config") or {}
            for name, server in config.get("mcp_servers", {}).items():
                if (
                    server.get("auth") == "oauth"
                    and mock_codex.report_mcp_auth_statuses
                ):
                    mock_codex.mcp_auth_statuses.setdefault(
                        name, adapter.McpAuthStatus.o_auth
                    )
            mock_client.thread = (
                mock_codex.next_thread
                if mock_codex.next_thread is not None
                else mock_thread(mock_codex.next_thread_id, mock_codex.next_result)
            )
            return mock_client.thread

        mock_client.close.side_effect = close
        mock_client.thread_start.side_effect = thread_start
        mock_codex.instances.append(mock_client)
        return mock_client

    mock_codex.side_effect = build_client
    monkeypatch.setattr(adapter, "AsyncCodex", mock_codex)
    return mock_codex


def test_explicit_openai_api_key_logs_in_under_invocation_home(
    codex_payload, mock_codex, monkeypatch, tmp_path
):
    codex_payload["config"]["models"]["default"]["api_key_env"] = (
        "FABRIC_CODEX_TEST_KEY"
    )
    monkeypatch.setenv("FABRIC_CODEX_TEST_KEY", "test-api-key")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "existing-codex-home"))
    codex_payload["runtime_context"]["environment"]["env"] = {
        "CODEX_HOME": str(tmp_path / "artifacts" / "unsafe-home")
    }

    output = invoke_once(codex_payload)

    assert output["completed"] is True
    client = mock_codex.instances[0]
    client.login_api_key.assert_awaited_once_with("test-api-key")
    assert client.config.env["OPENAI_API_KEY"] == "test-api-key"
    api_key_home = Path(client.config.env["CODEX_HOME"])
    assert not api_key_home.is_relative_to(tmp_path / "artifacts")
    assert not api_key_home.exists()
    assert os.environ["CODEX_HOME"] == str(tmp_path / "existing-codex-home")


def test_explicit_openai_api_key_missing_fails_before_thread_start(
    codex_payload, mock_codex, monkeypatch
):
    codex_payload["config"]["models"]["default"]["api_key_env"] = (
        "FABRIC_CODEX_TEST_KEY"
    )
    monkeypatch.delenv("FABRIC_CODEX_TEST_KEY", raising=False)

    error = runtime_start_error(codex_payload)

    assert error.code == "codex_invalid_configuration"
    assert "FABRIC_CODEX_TEST_KEY is required" in error.message
    assert mock_codex.instances == []


def test_explicit_openai_api_key_failed_login_removes_private_home(
    codex_payload, mock_codex, monkeypatch, tmp_path
):
    codex_payload["config"]["models"]["default"]["api_key_env"] = (
        "FABRIC_CODEX_TEST_KEY"
    )
    monkeypatch.setenv("FABRIC_CODEX_TEST_KEY", "test-api-key")
    build_client = mock_codex.side_effect

    def build_failing_client(*args, **kwargs):
        client = build_client(*args, **kwargs)
        client.login_api_key.side_effect = RuntimeError("login failed")
        return client

    mock_codex.side_effect = build_failing_client

    error = runtime_start_error(codex_payload)

    assert error.code == "codex_turn_failed"
    client = mock_codex.instances[0]
    api_key_home = Path(client.config.env["CODEX_HOME"])
    assert not api_key_home.is_relative_to(tmp_path / "artifacts")
    assert not api_key_home.exists()
    client.close.assert_awaited_once()


def test_explicit_openai_api_key_rejects_temp_home_under_artifacts(
    codex_payload, mock_codex, monkeypatch, tmp_path
):
    codex_payload["config"]["models"]["default"]["api_key_env"] = (
        "FABRIC_CODEX_TEST_KEY"
    )
    monkeypatch.setenv("FABRIC_CODEX_TEST_KEY", "test-api-key")
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    monkeypatch.setattr(adapter.tempfile, "tempdir", str(artifact_root))

    error = runtime_start_error(codex_payload)

    assert error.code == "codex_invalid_configuration"
    assert mock_codex.instances == []
    assert list(artifact_root.iterdir()) == []


def test_single_invocation_uses_native_thread_and_turn_contract(
    codex_payload, mock_codex, tmp_path
):
    os.environ["CODEX_HOME"] = str(tmp_path / "codex-home")
    os.environ["CODEX_INTERNAL_ORIGINATOR_OVERRIDE"] = "parent-codex"
    os.environ["DBUS_SESSION_BUS_ADDRESS"] = "unix:path=/run/user/1000/bus"
    os.environ["FABRIC_UNRELATED_SECRET"] = "do-not-forward"
    os.environ["XDG_RUNTIME_DIR"] = "/run/user/1000"
    codex_payload["runtime_context"]["environment"]["env"] = {
        "CODEX_EXPLICIT": "forward-me"
    }

    output = invoke_once(codex_payload)

    assert output["completed"] is True
    assert output["adapter"] == "sdk"
    assert output["mode"] == "codex_sdk_runtime"
    assert output["thread_id"] == "thread-123"
    assert output["turn_id"] == "turn-1"
    assert output["response"] == "done"
    assert output["events"][0]["type"] == "agentMessage"
    assert "command" not in output
    assert "returncode" not in output

    client = mock_codex.instances[0]
    assert client.closed is True
    assert client.config.codex_bin is None
    assert client.config.launch_args_override is None
    assert client.config.cwd == str(
        Path(codex_payload["runtime_context"]["environment"]["workspace"])
    )
    assert client.config.env["CODEX_HOME"] == str(tmp_path / "codex-home")
    assert client.config.env["CODEX_EXPLICIT"] == "forward-me"
    assert client.config.env["CODEX_INTERNAL_ORIGINATOR_OVERRIDE"] == "codex_python_sdk"
    assert (
        client.config.env["DBUS_SESSION_BUS_ADDRESS"] == "unix:path=/run/user/1000/bus"
    )
    assert client.config.env["FABRIC_UNRELATED_SECRET"] == ""
    assert client.config.env["XDG_RUNTIME_DIR"] == "/run/user/1000"
    start = client.thread_start.await_args.kwargs
    assert start["model"] == "gpt-5.4"
    assert start["model_provider"] == "openai"
    assert start["base_instructions"] == "Review carefully."
    assert start["sandbox"] == adapter.Sandbox.workspace_write
    assert start["config"] == {
        "features": {"web_search": False},
        "mcp_optional_startup_grace_ms": 0,
        "model_reasoning_effort": "high",
    }
    client.thread.turn.assert_awaited_once_with(
        "Inspect the change.", effort=None, output_schema=None
    )
    client.models.assert_not_awaited()
    client._client.request.assert_not_awaited()


def test_runtime_stop_reports_close_failure_after_completed_turn(
    codex_payload, mock_codex, caplog
):
    mock_codex.close_error = RuntimeError("close failed")

    async def scenario() -> tuple[dict[str, Any], adapter.lifecycle.LifecycleError]:
        runtime = adapter.CodexRuntime()
        await runtime.start(lifecycle_start_payload(codex_payload))
        output = result_view(await runtime.invoke(*lifecycle_invocation(codex_payload)))
        with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
            await runtime.stop()
        return output, caught.value

    output, error = asyncio.run(scenario())

    assert output["completed"] is True
    assert output["failed"] is False
    assert output["thread_id"] == "thread-123"
    assert output["response"] == "done"
    assert output["error"] is None
    assert error.code == "codex_sdk_stop_failed"
    assert "Codex SDK client failed to close" in caplog.text
    mock_codex.instances[0].close.assert_awaited_once_with()


def test_start_failure_is_not_masked_by_sdk_close_failure(
    codex_payload, mock_codex, monkeypatch, caplog
):
    mock_codex.close_error = RuntimeError("close failed")
    register_skills = AsyncMock(
        side_effect=adapter.AdapterConfigError(
            "codex_skill_registration_failed",
            "Codex skill registration failed",
        )
    )
    monkeypatch.setattr(adapter, "_register_skill_roots", register_skills)

    async def scenario() -> adapter.lifecycle.LifecycleError:
        runtime = adapter.CodexRuntime()
        with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
            await runtime.start(lifecycle_start_payload(codex_payload))
        return caught.value

    error = asyncio.run(scenario())

    assert error.code == "codex_skill_registration_failed"
    assert error.message == "Codex skill registration failed"
    assert "Codex SDK cleanup after start failure also failed" in caplog.text
    register_skills.assert_awaited_once()
    mock_codex.instances[0].close.assert_awaited_once_with()


def test_sdk_maps_native_mcp_servers_into_thread_config(codex_payload, mock_codex):
    os.environ["FABRIC_TEST_MCP_URL"] = "https://mcp.example.test/mcp"
    os.environ["FABRIC_TEST_MCP_HEADER"] = "fabric"
    os.environ["FABRIC_TEST_WINDOWS_HEADER"] = "windows"
    os.environ["FABRIC_TEST_UNBRACED_HEADER"] = "unbraced"
    configure_mcp(
        codex_payload,
        {
            "repo": {
                "transport": "stdio",
                "url": "python",
                "args": [
                    "-m",
                    "repo_mcp",
                    "--root",
                    ".",
                    "--config",
                    "repo config.json",
                ],
                "env": {"REPO_MCP_MODE": "test"},
            },
            "remote": {
                "transport": "streamable-http",
                "url": "${FABRIC_TEST_MCP_URL}",
                "custom_headers": {
                    "X-Tenant": "${FABRIC_TEST_MCP_HEADER}",
                    "X-Windows": "%FABRIC_TEST_WINDOWS_HEADER%",
                    "X-Unbraced": "$FABRIC_TEST_UNBRACED_HEADER",
                    "X-Static": "static",
                },
                "authentication": {
                    "type": "oauth2",
                    "scopes": ["read", "write"],
                    "redirect_uri": "http://127.0.0.1:8765/callback",
                },
            },
        },
    )
    codex_payload["config"]["harness"]["settings"]["config_overrides"][
        "mcp_servers.remote.required"
    ] = True

    output = invoke_once(codex_payload)

    assert output["completed"] is True
    config = mock_codex.instances[0].thread_start.await_args.kwargs["config"]
    assert config["mcp_optional_startup_grace_ms"] == 0
    assert config["mcp_servers"] == {
        "remote": {
            "url": "https://mcp.example.test/mcp",
            "http_headers": {
                "X-Tenant": "fabric",
                "X-Unbraced": "unbraced",
                "X-Windows": (
                    "windows" if os.name == "nt" else "%FABRIC_TEST_WINDOWS_HEADER%"
                ),
                "X-Static": "static",
            },
            "auth": "oauth",
            "scopes": ["read", "write"],
            "required": True,
        },
        "repo": {
            "command": "python",
            "args": [
                "-m",
                "repo_mcp",
                "--root",
                ".",
                "--config",
                "repo config.json",
            ],
            "env": {"REPO_MCP_MODE": "test"},
        },
    }
    assert mock_codex.instances[0].config.env["FABRIC_TEST_MCP_HEADER"] == ""
    assert mock_codex.instances[0].config.env["FABRIC_TEST_WINDOWS_HEADER"] == ""
    assert mock_codex.instances[0].config.env["FABRIC_TEST_UNBRACED_HEADER"] == ""
    assert config["mcp_oauth_callback_url"] == "http://127.0.0.1:8765/callback"


def test_codex_preserves_prefixed_environment_reference_as_static_header(
    codex_payload,
):
    configure_mcp(
        codex_payload,
        {
            "remote": {
                "transport": "streamable-http",
                "url": "https://mcp.example.test/mcp",
                "custom_headers": {"Authorization": "Bearer ${MCP_TOKEN}"},
            }
        },
    )

    assert adapter._native_mcp_servers(runtime_input(codex_payload)[0])["remote"] == {
        "url": "https://mcp.example.test/mcp",
        "http_headers": {"Authorization": "Bearer ${MCP_TOKEN}"},
    }


def mcp_startup_status(name, status, *, thread_id="thread-123", failure_reason=None):
    """Return the notification Codex sends when an MCP server's startup changes."""

    return SimpleNamespace(
        method="mcpServer/startupStatus/updated",
        payload=adapter.McpServerStatusUpdatedNotification(
            name=name,
            status=status,
            threadId=thread_id,
            failureReason=failure_reason,
            # Codex error text can carry URLs or credentials; it is never reported.
            error="token=secret" if status == "failed" else None,
        ),
    )


PARTIAL_MCP_SERVERS = {
    "time": {"transport": "stdio", "url": "mcp-server-time"},
    "offline": {
        "transport": "streamable_http",
        "url": "http://127.0.0.1:9/mcp",
    },
    "missing": {"transport": "stdio", "url": "missing-mcp-server"},
    "login": {"transport": "http", "url": "https://mcp.example.test/mcp"},
}


async def invoke_runtime(payload, before_each):
    runtime = adapter.CodexRuntime()
    await runtime.start(lifecycle_start_payload(payload))
    outputs = []
    try:
        for publish in before_each:
            publish()
            outputs.append(
                result_view(await runtime.invoke(*lifecycle_invocation(payload)))
            )
    finally:
        await runtime.stop()
    return outputs


def test_codex_reports_unavailable_mcp_servers_on_every_result(
    codex_payload, mock_codex, capsys
):
    """Codex reports unavailable MCP servers on every result."""
    configure_mcp(codex_payload, PARTIAL_MCP_SERVERS)
    notifications = mock_codex.global_notifications

    def first():
        for name in PARTIAL_MCP_SERVERS:
            notifications.put(mcp_startup_status(name, "starting"))
        notifications.put(mcp_startup_status("time", "ready"))
        notifications.put(mcp_startup_status("offline", "failed"))
        notifications.put(mcp_startup_status("missing", "failed"))
        notifications.put(
            mcp_startup_status(
                "login", "failed", failure_reason="reauthenticationRequired"
            )
        )
        # Other threads and servers Fabric did not configure are not reported.
        notifications.put(mcp_startup_status("time", "failed", thread_id="other"))
        notifications.put(mcp_startup_status("codex_apps", "failed"))
        notifications.put(SimpleNamespace(method="warning", payload=None))

    outputs = asyncio.run(invoke_runtime(codex_payload, [first, lambda: None]))

    expected = {
        "unavailable_servers": [
            {
                "name": "login",
                "transport": "http",
                "reason": "authentication_required",
            },
            {"name": "missing", "transport": "stdio", "reason": "failed"},
            {"name": "offline", "transport": "streamable-http", "reason": "failed"},
        ]
    }
    assert [output["completed"] for output in outputs] == [True, True]
    assert [output["mcp"] for output in outputs] == [expected, expected]
    assert "secret" not in json.dumps(outputs)
    assert notifications.empty()
    # Warn once per server, on the result where it was first seen unavailable.
    warnings = capsys.readouterr().err.splitlines()
    assert warnings == [
        "NeMo Fabric Codex: MCP server 'login' (http) is unavailable: "
        "authentication_required",
        "NeMo Fabric Codex: MCP server 'missing' (stdio) is unavailable: failed",
        "NeMo Fabric Codex: MCP server 'offline' (streamable-http) is unavailable: "
        "failed",
    ]


def test_codex_reports_current_mcp_server_state(codex_payload, mock_codex, capsys):
    """Codex reports current MCP server state."""
    configure_mcp(codex_payload, PARTIAL_MCP_SERVERS)
    notifications = mock_codex.global_notifications

    outputs = asyncio.run(
        invoke_runtime(
            codex_payload,
            [
                # A server still starting is not reported as unavailable.
                lambda: notifications.put(mcp_startup_status("time", "starting")),
                lambda: notifications.put(mcp_startup_status("time", "failed")),
                lambda: notifications.put(mcp_startup_status("time", "ready")),
                lambda: notifications.put(mcp_startup_status("time", "failed")),
            ],
        )
    )

    unavailable = {"name": "time", "transport": "stdio", "reason": "failed"}
    assert [output.get("mcp") for output in outputs] == [
        None,
        {"unavailable_servers": [unavailable]},
        None,
        {"unavailable_servers": [unavailable]},
    ]
    assert len(capsys.readouterr().err.splitlines()) == 2


def test_codex_omits_mcp_report_when_every_server_starts(codex_payload, mock_codex):
    """Codex omits MCP report when every server starts."""
    configure_mcp(codex_payload, PARTIAL_MCP_SERVERS)

    def ready():
        for name in PARTIAL_MCP_SERVERS:
            mock_codex.global_notifications.put(mcp_startup_status(name, "ready"))

    [output] = asyncio.run(invoke_runtime(codex_payload, [ready]))

    assert output["completed"] is True
    assert "mcp" not in output


def test_codex_leaves_transport_failure_for_sdk_waiters(codex_payload, mock_codex):
    """Codex leaves transport failure for SDK waiters."""
    configure_mcp(codex_payload, PARTIAL_MCP_SERVERS)
    closed = adapter.TransportClosedError("closed")

    def publish():
        mock_codex.global_notifications.put(mcp_startup_status("missing", "failed"))
        mock_codex.global_notifications.put(closed)

    [output] = asyncio.run(invoke_runtime(codex_payload, [publish]))

    assert output["mcp"]["unavailable_servers"][0]["name"] == "missing"
    assert mock_codex.global_notifications.get_nowait() is closed


def test_codex_records_mcp_startup_seen_during_oauth_login(
    codex_payload, mock_codex, monkeypatch
):
    """Codex records MCP startup seen during OAuth login."""
    configure_mcp(
        codex_payload,
        {
            **PARTIAL_MCP_SERVERS,
            "remote": {
                "transport": "streamable-http",
                "url": "https://mcp.example.test/mcp",
                "authentication": {"type": "oauth2"},
            },
        },
    )
    mock_codex.mcp_auth_statuses["remote"] = adapter.McpAuthStatus.not_logged_in
    monkeypatch.setattr(
        adapter, "_open_authorization_url", AsyncMock(return_value=True)
    )
    completion = mock_codex.next_notification.side_effect
    pending = [mcp_startup_status("offline", "failed")]

    async def next_notification():
        return pending.pop() if pending else await completion()

    mock_codex.next_notification.side_effect = next_notification

    output = invoke_once(codex_payload)

    assert output["completed"] is True
    assert output["mcp"] == {
        "unavailable_servers": [
            {"name": "offline", "transport": "streamable-http", "reason": "failed"}
        ]
    }


def test_codex_runs_without_mcp_report_when_sdk_hides_startup_status(
    codex_payload, mock_codex, capsys
):
    """A missing SDK notification queue disables the report, not the runtime."""
    configure_mcp(codex_payload, PARTIAL_MCP_SERVERS)
    original = mock_codex.side_effect

    def build_client(*, config):
        client = original(config=config)
        client._client._sync = None
        return client

    mock_codex.side_effect = build_client

    [output] = asyncio.run(invoke_runtime(codex_payload, [lambda: None]))

    assert output["completed"] is True
    assert "mcp" not in output
    assert "unavailable MCP servers are not reported" in capsys.readouterr().err


def test_codex_rejects_mcp_oauth_client_secret(codex_payload):
    configure_mcp(
        codex_payload,
        {
            "remote": {
                "transport": "streamable-http",
                "url": "https://mcp.example.test/mcp",
                "authentication": {
                    "type": "oauth2",
                    "client_id": "fabric-client",
                    "client_secret_env": "FABRIC_MCP_CLIENT_SECRET",
                },
            },
        },
    )

    with pytest.raises(adapter.AdapterConfigError, match="client_secret_env"):
        adapter.thread_config(*runtime_input(codex_payload)[:2], relay=None)


def test_codex_rejects_mcp_oauth_client_id(codex_payload):
    configure_mcp(
        codex_payload,
        {
            "remote": {
                "transport": "streamable-http",
                "url": "https://mcp.example.test/mcp",
                "authentication": {
                    "type": "oauth2",
                    "client_id": "fabric-client",
                },
            },
        },
    )

    with pytest.raises(adapter.AdapterConfigError, match="client_id"):
        adapter.thread_config(*runtime_input(codex_payload)[:2], relay=None)


async def test_mcp_auth_statuses_paginates_until_cursor_is_none():
    client = MagicMock()
    client.request = AsyncMock(
        side_effect=[
            SimpleNamespace(
                data=[
                    SimpleNamespace(
                        name="first", auth_status=adapter.McpAuthStatus.o_auth
                    )
                ],
                next_cursor="page-2",
            ),
            SimpleNamespace(
                data=[
                    SimpleNamespace(
                        name="second",
                        auth_status=adapter.McpAuthStatus.not_logged_in,
                    )
                ],
                next_cursor=None,
            ),
        ]
    )

    statuses = await adapter._mcp_auth_statuses(
        client, thread_id="thread-123", timeout=1
    )

    assert statuses == {
        "first": adapter.McpAuthStatus.o_auth,
        "second": adapter.McpAuthStatus.not_logged_in,
    }
    assert client.request.await_args_list[0].args[1] == {
        "detail": "toolsAndAuthOnly",
        "threadId": "thread-123",
    }
    assert client.request.await_args_list[1].args[1] == {
        "detail": "toolsAndAuthOnly",
        "threadId": "thread-123",
        "cursor": "page-2",
    }


async def test_mcp_auth_statuses_rejects_repeated_cursor():
    client = MagicMock()
    client.request = AsyncMock(
        side_effect=[
            SimpleNamespace(data=[], next_cursor="repeated"),
            SimpleNamespace(data=[], next_cursor="repeated"),
        ]
    )

    with pytest.raises(
        adapter.AdapterConfigError, match="returned a repeated cursor"
    ) as caught:
        await adapter._mcp_auth_statuses(client, thread_id="thread-123", timeout=1)

    assert caught.value.code == "codex_mcp_authentication_failed"
    assert client.request.await_count == 2


async def test_mcp_auth_statuses_respects_invocation_timeout():
    async def block_request(*args, **kwargs):
        await asyncio.Event().wait()

    client = MagicMock()
    client.request = AsyncMock(side_effect=block_request)

    with pytest.raises(
        adapter.AdapterConfigError, match="status listing timed out"
    ) as caught:
        await adapter._mcp_auth_statuses(client, thread_id="thread-123", timeout=0.01)

    assert caught.value.code == "codex_mcp_authentication_failed"


async def test_mcp_auth_statuses_distinguishes_request_timeout():
    request_timeout = TimeoutError("request transport timed out")
    client = MagicMock()
    client.request = AsyncMock(side_effect=request_timeout)

    with pytest.raises(
        adapter.AdapterConfigError, match="status listing request timed out"
    ) as caught:
        await adapter._mcp_auth_statuses(client, thread_id="thread-123", timeout=1)

    assert caught.value.code == "codex_mcp_authentication_failed"
    assert caught.value.__cause__ is request_timeout


@pytest.mark.parametrize("stalled_step", ["login_request", "browser_launch"])
async def test_mcp_login_deadline_covers_request_and_browser_launch(
    monkeypatch, stalled_step
):
    async def block(*args, **kwargs):
        await asyncio.Event().wait()

    client = MagicMock()
    if stalled_step == "login_request":
        client.request = AsyncMock(side_effect=block)
    else:
        client.request = AsyncMock(
            return_value=MagicMock(authorization_url="https://auth.example.test")
        )
        monkeypatch.setattr(adapter, "_open_authorization_url", block)

    with pytest.raises(adapter.AdapterConfigError, match="login timed out") as caught:
        await adapter._login_mcp_server(
            client, name="remote", scopes=None, thread_id="thread-123", timeout=0.01
        )

    assert caught.value.code == "codex_mcp_authentication_failed"


@pytest.mark.parametrize(
    ("invocation_timeout", "oauth_timeout", "expected_timeout"),
    [(30, 12, 12), (5, 12, 5), (5.1, 12, 6)],
)
def test_codex_logs_into_mcp_server_before_first_turn(
    codex_payload,
    mock_codex,
    monkeypatch,
    invocation_timeout,
    oauth_timeout,
    expected_timeout,
):
    codex_payload["runtime_context"]["deadline_millis"] = int(
        (time.time() + invocation_timeout) * 1000
    )
    configure_mcp(
        codex_payload,
        {
            "remote": {
                "transport": "streamable-http",
                "url": "https://mcp.example.test/mcp",
                "authentication": {
                    "type": "oauth2",
                    "scopes": ["read", "write"],
                    "authorization_timeout_seconds": oauth_timeout,
                },
            },
        },
    )
    mock_codex.mcp_auth_statuses["remote"] = adapter.McpAuthStatus.not_logged_in
    open_browser = AsyncMock(return_value=True)
    monkeypatch.setattr(adapter, "_open_authorization_url", open_browser)
    # Give the login an exact remaining budget, so the rounding check does not
    # depend on how long the runner takes before the adapter reads the clock.
    monkeypatch.setattr(adapter, "_remaining_timeout", lambda _: invocation_timeout)

    output = invoke_once(codex_payload)

    assert output["completed"] is True
    requests = mock_codex.skill_request.await_args_list
    assert [call.args[0] for call in requests] == [
        "mcpServerStatus/list",
        "mcpServer/oauth/login",
    ]
    assert requests[1].args[1] == {
        "name": "remote",
        "scopes": ["read", "write"],
        "threadId": "thread-123",
        "timeoutSecs": expected_timeout,
    }
    open_browser.assert_awaited_once_with(mock_codex.oauth_authorization_url)
    mock_codex.next_notification.assert_awaited_once_with()
    mock_codex.instances[0].thread.turn.assert_awaited_once()


def test_codex_reports_failed_mcp_oauth_login_before_turn(
    codex_payload, mock_codex, monkeypatch
):
    configure_mcp(
        codex_payload,
        {
            "remote": {
                "transport": "streamable-http",
                "url": "https://mcp.example.test/mcp",
                "authentication": {"type": "oauth2"},
            },
        },
    )
    mock_codex.mcp_auth_statuses["remote"] = adapter.McpAuthStatus.not_logged_in
    mock_codex.mcp_login_success = False
    mock_codex.mcp_login_error = "authorization denied"
    monkeypatch.setattr(
        adapter,
        "_open_authorization_url",
        AsyncMock(return_value=True),
    )

    output = invoke_once(codex_payload)

    assert output["failed"] is True
    assert output["error"]["code"] == "codex_mcp_authentication_failed"
    assert output["error"]["message"] == (
        "Codex MCP OAuth login failed for server 'remote'"
    )
    mock_codex.instances[0].thread.turn.assert_not_awaited()


@pytest.mark.parametrize("deadline_expires", [True, False])
def test_codex_reports_timeout_only_when_mcp_login_exhausts_deadline(
    codex_payload, mock_codex, monkeypatch, deadline_expires
):
    codex_payload["runtime_context"]["deadline_millis"] = int(
        (time.time() + (0.2 if deadline_expires else 60)) * 1000
    )
    configure_mcp(
        codex_payload,
        {
            "remote": {
                "transport": "streamable-http",
                "url": "https://mcp.example.test/mcp",
                "authentication": {
                    "type": "oauth2",
                    "authorization_timeout_seconds": 1,
                },
            },
        },
    )
    mock_codex.mcp_auth_statuses["remote"] = adapter.McpAuthStatus.not_logged_in

    async def block(url):
        await asyncio.Event().wait()

    monkeypatch.setattr(adapter, "_open_authorization_url", block)

    output = invoke_once(codex_payload)

    # The login's own shorter timeout is an authentication failure, not expiry.
    assert output["error"]["code"] == (
        "timeout" if deadline_expires else "codex_mcp_authentication_failed"
    )
    mock_codex.instances[0].thread.turn.assert_not_awaited()


def test_codex_reports_missing_mcp_auth_status_before_turn(codex_payload, mock_codex):
    configure_mcp(
        codex_payload,
        {
            "remote": {
                "transport": "streamable-http",
                "url": "https://mcp.example.test/mcp",
                "authentication": {"type": "oauth2"},
            },
        },
    )
    mock_codex.report_mcp_auth_statuses = False

    output = invoke_once(codex_payload)

    assert output["failed"] is True
    assert output["error"] == {
        "code": "codex_mcp_authentication_failed",
        "message": "Codex did not report a status for MCP server 'remote'",
        "retryable": False,
    }
    assert [call.args[0] for call in mock_codex.skill_request.await_args_list] == [
        "mcpServerStatus/list"
    ]
    mock_codex.next_notification.assert_not_awaited()
    mock_codex.instances[0].thread.turn.assert_not_awaited()


@pytest.mark.parametrize("opened", [True, False])
async def test_codex_opens_mcp_authorization_url_without_blocking(monkeypatch, opened):
    process = MagicMock(spec=asyncio.subprocess.Process)
    process.returncode = 0 if opened else 1
    process.wait = AsyncMock(return_value=process.returncode)
    spawn = AsyncMock(return_value=process)
    monkeypatch.setattr(adapter.asyncio, "create_subprocess_exec", spawn)
    assert await adapter._open_authorization_url("https://auth.example.test") is opened
    assert spawn.call_args.args[-1] == "https://auth.example.test"


async def test_browser_launcher_is_reaped_on_cancellation(monkeypatch):
    spawn = asyncio.create_subprocess_exec
    processes = []
    launched = asyncio.Event()

    async def launch_probe(*args, **kwargs):
        if args[0] != sys.executable:
            return await spawn(*args, **kwargs)
        process = await spawn(
            sys.executable, "-c", "import time; time.sleep(60)", **kwargs
        )
        processes.append(process)
        launched.set()
        return process

    monkeypatch.setattr(adapter.asyncio, "create_subprocess_exec", launch_probe)
    task = asyncio.create_task(
        adapter._open_authorization_url("https://auth.example.test")
    )
    try:
        await asyncio.wait_for(launched.wait(), timeout=5)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert len(processes) == 1
    assert processes[0].returncode is not None


def test_codex_rejects_mcp_service_account_authentication(codex_payload):
    configure_mcp(
        codex_payload,
        {
            "remote": {
                "transport": "streamable-http",
                "url": "https://mcp.example.test/mcp",
                "authentication": {
                    "type": "service_account",
                    "client_id": "fabric-client",
                    "client_secret_env": "FABRIC_MCP_CLIENT_SECRET",
                    "token_url": "https://auth.example.test/token",
                },
            },
        },
    )

    with pytest.raises(adapter.AdapterConfigError, match="service_account"):
        adapter.thread_config(*runtime_input(codex_payload)[:2], relay=None)


def test_sdk_registers_native_skill_roots(codex_payload, mock_codex, tmp_path):
    review = tmp_path / "skills" / "review"
    test = tmp_path / "skills" / "test"
    for skill in (review, test):
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            f"---\nname: {skill.name}\ndescription: Test skill.\n---\n",
            encoding="utf-8",
        )
    codex_payload["config"]["skills"] = {"paths": ["skills/review", "skills/test"]}

    output = invoke_once(codex_payload)

    assert output["completed"] is True
    mock_codex.instances[0].thread.turn.assert_awaited_once_with(
        "Inspect the change.",
        effort=None,
        output_schema=None,
    )
    mock_codex.instances[0].models.assert_awaited_once_with()
    mock_codex.instances[0]._client.request.assert_awaited_once_with(
        "skills/extraRoots/set",
        {"extraRoots": [str(review), str(test)]},
        response_model=adapter.SkillsExtraRootsSetResponse,
    )


def test_sdk_closes_when_skill_registration_is_unavailable(
    codex_payload, mock_codex, tmp_path
):
    skill = tmp_path / "skills" / "review"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: review\ndescription: Test skill.\n---\n",
        encoding="utf-8",
    )
    codex_payload["config"]["skills"] = {"paths": ["skills/review"]}
    mock_codex.skill_request = None

    error = runtime_start_error(codex_payload)

    assert error.code == "codex_invalid_configuration"
    client = mock_codex.instances[0]
    client.thread_start.assert_not_awaited()
    assert client.closed is True


def test_thread_options_reject_append_system_instruction(codex_payload):
    codex_payload["config"]["instructions"]["system"]["mode"] = "append"
    config, context, base_dir = runtime_input(codex_payload)

    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        adapter._thread_options(config, context, base_dir, None)

    assert caught.value.code == "unsupported_system_instruction_mode"
    assert caught.value.metadata["field"] == "instructions.system.mode"


@pytest.mark.parametrize("transport", ["sse", "carrier-pigeon"])
def test_sdk_rejects_unsupported_mcp_transport(codex_payload, mock_codex, transport):
    configure_mcp(
        codex_payload,
        {"bad": {"transport": transport, "url": "https://mcp.example.test"}},
    )

    error = runtime_start_error(codex_payload)

    assert error.code == "codex_invalid_configuration"
    assert f"unsupported Codex MCP transport: {transport}" in error.message
    mock_codex.assert_not_called()


def test_sdk_rejects_invalid_native_skill_path(codex_payload, mock_codex, tmp_path):
    missing = tmp_path / "skills" / "missing"
    codex_payload["config"]["skills"] = {"paths": [str(missing)]}

    error = runtime_start_error(codex_payload)

    assert error.code == "codex_invalid_configuration"
    assert "directory containing SKILL.md" in error.message
    mock_codex.assert_not_called()


@pytest.mark.parametrize("skill_paths", [None, "", {}, False])
def test_sdk_rejects_falsy_non_list_skill_paths(codex_payload, mock_codex, skill_paths):
    codex_payload["config"]["skills"] = {"paths": skill_paths}

    with pytest.raises(Exception, match="must be an array"):
        lifecycle_start_payload(codex_payload)
    mock_codex.assert_not_called()


def test_sdk_test_override_can_use_an_explicit_codex_runtime(
    codex_payload, mock_codex, tmp_path, monkeypatch
):
    codex_bin = tmp_path / "bin" / "codex"
    codex_bin.parent.mkdir()
    codex_bin.touch()
    monkeypatch.setenv("FABRIC_TEST_CODEX_BIN", str(codex_bin))

    output = invoke_once(codex_payload)

    assert output["completed"] is True
    assert mock_codex.instances[0].config.codex_bin == str(codex_bin)


@pytest.mark.parametrize("codex_bin", ["bin/codex", "~/bin/codex"])
def test_sdk_test_override_resolves_relative_runtime_from_base_dir(
    codex_payload, codex_bin, monkeypatch
):
    monkeypatch.setenv("FABRIC_TEST_CODEX_BIN", codex_bin)

    config = adapter.sdk_config(*runtime_input(codex_payload), relay=None)

    base_dir = Path(codex_payload["base_dir"])
    assert config.codex_bin == str((base_dir / codex_bin).resolve())


def test_sdk_test_override_keeps_absolute_runtime_path(
    codex_payload, tmp_path, monkeypatch
):
    codex_bin = tmp_path / "bin" / ".." / "codex"
    monkeypatch.setenv("FABRIC_TEST_CODEX_BIN", str(codex_bin))

    config = adapter.sdk_config(*runtime_input(codex_payload), relay=None)

    assert config.codex_bin == str(codex_bin)


async def test_persistent_runtime_reuses_one_client_and_thread(
    codex_payload, mock_codex
):
    start_payload = dict(codex_payload)
    start_payload.pop("request")
    runtime = adapter.CodexRuntime()

    await runtime.start(lifecycle_start_payload(start_payload))
    first = result_view(await runtime.invoke(*lifecycle_invocation(codex_payload)))
    codex_payload["runtime_context"]["invocation_id"] = "invocation-2"
    codex_payload["runtime_context"]["request_id"] = "request-2"
    second_artifacts = Path(codex_payload["base_dir"]) / "second-artifacts"
    codex_payload["runtime_context"]["artifacts"] = {"root": str(second_artifacts)}
    codex_payload["request"]["input"] = "Continue."
    second = result_view(await runtime.invoke(*lifecycle_invocation(codex_payload)))
    await runtime.stop()

    assert first["thread_id"] == second["thread_id"] == "thread-123"
    assert len(mock_codex.instances) == 1
    client = mock_codex.instances[0]
    client.thread_start.assert_awaited_once()
    assert client.thread.turn.await_count == 2
    assert client.thread.turn.await_args_list[1].args[0] == "Continue."
    assert second["state_dir"] == str(second_artifacts / ".fabric" / "codex")
    client.close.assert_awaited_once()


async def test_runtime_ignores_legacy_plan_fields(codex_payload, mock_codex):
    codex_payload["capability_plan"] = {
        "native": {
            "mcp_servers": {
                "ignored": {
                    "transport": "streamable-http",
                    "url": "https://mcp.example.test/ignored",
                }
            }
        }
    }
    codex_payload["telemetry_plan"] = {
        "providers": ["relay"],
        "relay_enabled": True,
    }

    output = await invoke_once_async(codex_payload)

    assert (
        "mcp_servers"
        not in mock_codex.instances[0].thread_start.await_args.kwargs["config"]
    )
    assert "relay_runtime" not in output


async def test_persistent_runtime_registers_skills_once_and_maps_mcp(
    codex_payload, mock_codex, tmp_path
):
    skill = tmp_path / "skills" / "review"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: review\ndescription: Test skill.\n---\n",
        encoding="utf-8",
    )
    codex_payload["config"]["skills"] = {"paths": ["skills/review"]}
    configure_mcp(
        codex_payload,
        {
            "review": {
                "transport": "streamable-http",
                "url": "https://mcp.example.test/review",
            }
        },
    )
    start_payload = dict(codex_payload)
    start_payload.pop("request")
    runtime = adapter.CodexRuntime()

    await runtime.start(lifecycle_start_payload(start_payload))
    await runtime.invoke(*lifecycle_invocation(codex_payload))
    codex_payload["runtime_context"]["invocation_id"] = "invocation-2"
    await runtime.invoke(*lifecycle_invocation(codex_payload))
    await runtime.stop()

    client = mock_codex.instances[0]
    client.models.assert_awaited_once_with()
    client._client.request.assert_awaited_once_with(
        "skills/extraRoots/set",
        {"extraRoots": [str(skill)]},
        response_model=adapter.SkillsExtraRootsSetResponse,
    )
    assert client.thread_start.await_args.kwargs["config"]["mcp_servers"] == {
        "review": {"url": "https://mcp.example.test/review"}
    }
    assert client.thread.turn.await_count == 2


async def test_persistent_runtime_owns_one_relay_gateway(
    codex_payload, mock_codex, monkeypatch, tmp_path
):
    codex_payload["runtime_context"]["telemetry"] = {
        "relay_enabled": True,
        "metadata": {"telemetry_providers": ["relay"]},
    }
    gateway = adapter.relay_gateway.RelayGatewayLaunch(
        executable=tmp_path / "nemo-relay",
        config_path=tmp_path / "relay" / "config.toml",
        bind="127.0.0.1:43210",
        url="http://127.0.0.1:43210",
        log_path=tmp_path / "relay" / "gateway.log",
    )
    relay = adapter.CodexRelaySettings(
        gateway=gateway,
        plugin_config={"version": 1, "components": []},
    )
    process = MagicMock()
    start_gateway = MagicMock(return_value=process)
    stop_gateway = MagicMock()
    monkeypatch.setattr(adapter, "prepare_codex_relay", MagicMock(return_value=relay))
    monkeypatch.setattr(adapter.relay_gateway, "start_relay_gateway", start_gateway)
    monkeypatch.setattr(adapter.relay_gateway, "stop_relay_gateway", stop_gateway)
    start_payload = dict(codex_payload)
    start_payload.pop("request")
    runtime = adapter.CodexRuntime()

    await runtime.start(lifecycle_start_payload(start_payload))
    await runtime.invoke(*lifecycle_invocation(codex_payload))
    codex_payload["runtime_context"]["invocation_id"] = "invocation-2"
    await runtime.invoke(*lifecycle_invocation(codex_payload))
    stop_gateway.assert_not_called()
    await runtime.stop()

    assert len(mock_codex.instances) == 1
    start_gateway.assert_called_once_with(
        launch=gateway,
        cwd=Path(codex_payload["runtime_context"]["environment"]["workspace"]),
    )
    stop_gateway.assert_called_once_with(process)


async def test_relay_waits_for_delayed_atif_before_collecting_artifacts(
    codex_payload, mock_codex, monkeypatch, tmp_path
):
    codex_payload["runtime_context"]["telemetry"] = {
        "relay_enabled": True,
        "metadata": {"telemetry_providers": ["relay"]},
    }
    atif_dir = tmp_path / "relay" / "atif"
    atif_dir.mkdir(parents=True)
    atif_file = atif_dir / "trajectory-session.atif.json"
    relay = relay_settings(tmp_path, atif_plugin_config(atif_dir))
    install_mock_relay(monkeypatch, relay)
    mock_sdk_thread = mock_thread("thread-123")
    write_task = None

    async def finish_turn():
        nonlocal write_task

        async def write_atif():
            await asyncio.sleep(0.05)
            atif_file.write_text(
                json.dumps({"schema_version": "ATIF-v1.7", "steps": []}),
                encoding="utf-8",
            )

        write_task = asyncio.create_task(write_atif())
        return successful_result()

    mock_sdk_thread.handle.run.side_effect = finish_turn
    mock_codex.next_thread = mock_sdk_thread
    runtime = adapter.CodexRuntime()

    await runtime.start(lifecycle_start_payload(codex_payload))
    try:
        output = result_view(await runtime.invoke(*lifecycle_invocation(codex_payload)))
        assert write_task is not None
        await write_task
    finally:
        await runtime.stop()

    assert output["completed"] is True
    assert output["relay_artifacts"] == [{"kind": "atif", "path": str(atif_file)}]


async def test_relay_atif_timeout_fails_successful_turn_explicitly(
    codex_payload, mock_codex, monkeypatch, tmp_path
):
    codex_payload["runtime_context"]["telemetry"] = {
        "relay_enabled": True,
        "metadata": {"telemetry_providers": ["relay"]},
    }
    atif_dir = tmp_path / "relay" / "atif"
    atif_dir.mkdir(parents=True)
    stale_atif = atif_dir / "trajectory-existing.atif.json"
    stale_atif.write_text('{"schema_version":"ATIF-v1.7","steps":[]}', encoding="utf-8")
    late_atif = atif_dir / "trajectory-late.atif.json"
    relay = relay_settings(tmp_path, atif_plugin_config(atif_dir))
    install_mock_relay(monkeypatch, relay)
    wait_for_atif = AsyncMock(return_value=None)
    monkeypatch.setattr(
        adapter.relay_artifacts, "wait_for_finalized_atif", wait_for_atif
    )
    runtime = adapter.CodexRuntime()

    await runtime.start(lifecycle_start_payload(codex_payload))
    try:
        result = await runtime.invoke(*lifecycle_invocation(codex_payload))
        output = result_view(result)
        late_atif.write_text(
            '{"schema_version":"ATIF-v1.7","steps":[]}', encoding="utf-8"
        )
        unavailable = result_view(
            await runtime.invoke(*lifecycle_invocation(codex_payload))
        )
    finally:
        await runtime.stop()

    assert output["failed"] is True
    assert output["error"] == {
        "code": "codex_relay_atif_timeout",
        "message": "NeMo Relay did not finalize an ATIF artifact before the deadline",
        "retryable": False,
        "extensions": {
            "timeout_seconds": adapter.relay_artifacts.ATIF_FINALIZATION_TIMEOUT_SECONDS
        },
    }
    wait_for_atif.assert_awaited_once()
    assert output["relay_runtime"]["enabled"] is True
    assert output["relay_artifacts"] == []
    assert result.usage.input_tokens == 10
    assert result.usage.output_tokens == 3
    assert result.usage.cost_usd is None
    assert unavailable["error"]["code"] == "codex_runtime_unavailable"
    assert "relay_runtime" not in unavailable
    assert "relay_artifacts" not in unavailable


def test_failed_sdk_turn_is_normalized_and_transport_is_closed(
    codex_payload, mock_codex
):
    mock_codex.next_result = RuntimeError("model request failed")

    output = invoke_once(codex_payload)

    assert output["error"] == {
        "code": "codex_turn_failed",
        "message": "model request failed",
        "retryable": False,
    }
    assert mock_codex.instances[0].closed is True


def test_sdk_failure_preserves_jsonrpc_code():
    output = adapter.sdk_failure(JsonRpcError(-32000, "provider failure"))

    assert output["error"]["metadata"] == {
        "sdk_error": "JsonRpcError",
        "jsonrpc_code": -32000,
    }


def test_incomplete_sdk_turn_is_failed(codex_payload, mock_codex):
    result = successful_result(response=None)
    mock_codex.next_result = result

    output = invoke_once(codex_payload)

    assert output["error"]["code"] == "codex_turn_incomplete"
    assert output["turn_status"] == "completed"


def test_custom_provider_requires_explicit_api_key_env(codex_payload, mock_codex):
    model = codex_payload["config"]["models"]["default"]
    model.update(
        {
            "provider": "acme",
            "model": "acme/code-model",
            "base_url": "https://acme.example/v1",
        }
    )

    error = runtime_start_error(codex_payload)

    assert error.code == "codex_invalid_configuration"
    assert "api_key_env is required" in error.message
    mock_codex.assert_not_called()


def test_custom_provider_uses_responses_api_and_configured_credential(
    codex_payload, mock_codex
):
    model = codex_payload["config"]["models"]["default"]
    model.update(
        {
            "provider": "acme",
            "model": "acme/code-model",
            "api_key_env": "ACME_API_KEY",
            "base_url": "https://acme.example/v1/",
        }
    )
    os.environ["ACME_API_KEY"] = "acme-secret"

    output = invoke_once(codex_payload)

    assert output["completed"] is True
    client = mock_codex.instances[0]
    assert client.config.env["ACME_API_KEY"] == "acme-secret"
    start = client.thread_start.await_args.kwargs
    assert start["model"] == "acme/code-model"
    assert start["model_provider"] == "acme"
    assert Path(client.config.env["CODEX_HOME"]).parts[-3:] == (
        ".fabric",
        "codex",
        "custom-provider-home",
    )
    assert start["config"]["features"] == {"web_search": False}
    assert start["config"]["model_providers"] == {
        "acme": {
            "name": "acme",
            "base_url": "https://acme.example/v1",
            "env_key": "ACME_API_KEY",
            "wire_api": "responses",
        }
    }


def test_custom_provider_normalizes_codex_home_creation_failure(
    codex_payload, mock_codex, monkeypatch
):
    model = codex_payload["config"]["models"]["default"]
    model.update(
        {
            "provider": "acme",
            "model": "acme/code-model",
            "api_key_env": "ACME_API_KEY",
            "base_url": "https://acme.example/v1",
        }
    )
    os.environ["ACME_API_KEY"] = "acme-secret"

    async def fail_to_create_home(*_args, **_kwargs):
        raise OSError("read-only filesystem")

    monkeypatch.setattr(adapter.asyncio, "to_thread", fail_to_create_home)

    error = runtime_start_error(codex_payload)

    assert error.code == "codex_runtime_unavailable"
    mock_codex.assert_not_called()


def test_custom_provider_requires_credential(codex_payload, mock_codex):
    model = codex_payload["config"]["models"]["default"]
    model.update(
        {
            "provider": "acme",
            "model": "acme/code-model",
            "api_key_env": "ACME_API_KEY",
            "base_url": "https://acme.example/v1",
        }
    )
    os.environ.pop("ACME_API_KEY", None)

    error = runtime_start_error(codex_payload)

    assert error.code == "codex_invalid_configuration"
    assert "ACME_API_KEY is required" in error.message
    assert not (
        adapter.state_dir(*runtime_input(codex_payload)[1:]) / "custom-provider-home"
    ).exists()
    mock_codex.assert_not_called()


def test_custom_provider_requires_explicit_endpoint(codex_payload, mock_codex):
    model = codex_payload["config"]["models"]["default"]
    model.update(
        {
            "provider": "acme",
            "model": "acme/code-model",
            "api_key_env": "ACME_API_KEY",
        }
    )
    os.environ["ACME_API_KEY"] = "acme-secret"

    error = runtime_start_error(codex_payload)

    assert error.code == "codex_invalid_configuration"
    assert "base_url is required" in error.message
    mock_codex.assert_not_called()


def test_relay_uses_gateway_and_request_scoped_sdk_config(
    codex_payload, mock_codex, monkeypatch, tmp_path
):
    codex_payload["runtime_context"]["telemetry"] = {
        "relay_enabled": True,
        "metadata": {"telemetry_providers": ["relay"]},
    }
    relay_config_path = tmp_path / "relay-config" / "config.toml"
    executable = tmp_path / "bin" / "nemo-relay"
    gateway = adapter.relay_gateway.RelayGatewayLaunch(
        executable=executable,
        config_path=relay_config_path,
        bind="127.0.0.1:43210",
        url="http://127.0.0.1:43210",
        log_path=relay_config_path.parent / "gateway.log",
    )
    relay = adapter.CodexRelaySettings(
        gateway=gateway,
        plugin_config={"version": 1, "components": []},
    )
    process = MagicMock()
    start_gateway = MagicMock(return_value=process)
    stop_gateway = MagicMock()
    monkeypatch.setattr(adapter, "prepare_codex_relay", MagicMock(return_value=relay))
    monkeypatch.setattr(adapter.relay_gateway, "start_relay_gateway", start_gateway)
    monkeypatch.setattr(adapter.relay_gateway, "stop_relay_gateway", stop_gateway)
    os.environ["FABRIC_RELAY_CONFIG_PATH"] = str(tmp_path / "relay.json")

    output = invoke_once(codex_payload)

    client = mock_codex.instances[0]
    start = client.thread_start.await_args.kwargs
    config = start["config"]
    assert start["model_provider"] == "openai"
    assert client.config.env["NEMO_RELAY_GATEWAY_URL"] == gateway.url
    assert config["bypass_hook_trust"] is True
    assert config["features"]["hooks"] is True
    assert config["features"]["multi_agent_v2"]["enabled"] is False
    assert config["features"]["web_search"] is False
    assert config["openai_base_url"] == gateway.url
    assert "model_providers" not in config
    executable_arg = str(executable)
    if sys.platform == "win32":
        executable_arg = subprocess.list2cmdline([executable_arg.replace("\\", "/")])
    assert config["hooks"]["SessionStart"][0]["hooks"][0] == {
        "type": "command",
        "command": f"{executable_arg} hook-forward codex --fail-open",
        "timeout": 45,
    }
    # Relay closes interrupted turns and sessions through teardown hooks,
    # which Codex clamps to 3 seconds.
    for event in ("SessionEnd", "Interrupt"):
        assert config["hooks"][event][0]["hooks"][0] == {
            "type": "command",
            "command": f"{executable_arg} hook-forward codex --fail-open",
            "timeout": 3,
        }
    assert output["relay_runtime"] == {
        "enabled": True,
        "emitter": "codex-sdk/nemo-relay",
        "config_path": str(tmp_path / "relay.json"),
        "gateway_config_path": str(relay_config_path),
        "gateway_url": gateway.url,
        "gateway_log_path": str(gateway.log_path),
    }
    assert output["relay_artifacts"] == []
    start_gateway.assert_called_once_with(
        launch=gateway,
        cwd=Path(codex_payload["runtime_context"]["environment"]["workspace"]),
    )
    stop_gateway.assert_called_once_with(process)


def test_relay_routes_custom_provider_through_gateway(codex_payload, tmp_path):
    model = codex_payload["config"]["models"]["default"]
    model.update(
        {
            "provider": "acme",
            "model": "acme/code-model",
            "api_key_env": "ACME_API_KEY",
            "base_url": "https://acme.example/v1",
        }
    )
    codex_payload["runtime_context"]["telemetry"] = {
        "relay_enabled": True,
        "metadata": {"telemetry_providers": ["relay"]},
    }
    os.environ["ACME_API_KEY"] = "acme-secret"
    gateway = adapter.relay_gateway.RelayGatewayLaunch(
        executable=tmp_path / "nemo-relay",
        config_path=tmp_path / "relay" / "config.toml",
        bind="127.0.0.1:43210",
        url="http://127.0.0.1:43210",
        log_path=tmp_path / "relay" / "gateway.log",
        openai_base_url="https://acme.example/v1",
    )
    relay = adapter.CodexRelaySettings(
        gateway=gateway,
        plugin_config={"version": 1, "components": []},
    )

    adapter.validate_runtime_payload(*runtime_input(codex_payload))
    config = adapter.thread_config(*runtime_input(codex_payload)[:2], relay)

    assert config["model_providers"]["acme"] == {
        "name": "acme",
        "base_url": gateway.url,
        "env_key": "ACME_API_KEY",
        "wire_api": "responses",
    }


def test_prepare_relay_reuses_one_resolved_executable(
    codex_payload, monkeypatch, tmp_path
):
    codex_payload["config"]["models"]["default"].update(
        {
            "provider": "acme",
            "model": "acme/code-model",
            "api_key_env": "ACME_API_KEY",
            "base_url": "https://acme.example/v1/",
        }
    )
    codex_payload["runtime_context"]["telemetry"] = {
        "relay_enabled": True,
        "metadata": {"telemetry_providers": ["relay"]},
    }
    executable = tmp_path / "nemo-relay"
    config_path = tmp_path / "relay-config" / "config.toml"
    plugin_path = config_path.parent / "plugins.toml"
    resolve = MagicMock(return_value=executable)
    contract = MagicMock(
        return_value=adapter.relay_gateway.RelayCliContract(version=(0, 7, 2))
    )
    write = MagicMock(return_value=(config_path, plugin_path))
    load = MagicMock(
        return_value={
            "version": 1,
            "components": [
                {
                    "kind": "observability",
                    "config": {"version": 4, "atif": {"enabled": True}},
                }
            ],
        }
    )
    monkeypatch.setattr(adapter.relay_gateway, "resolve_relay_command", resolve)
    monkeypatch.setattr(adapter.relay_gateway, "relay_cli_contract", contract)
    monkeypatch.setattr(adapter.relay_gateway, "find_available_tcp_port", lambda: 43210)
    monkeypatch.setattr(adapter.common_utils, "load_relay_plugin_config", load)
    monkeypatch.setattr(adapter.common_utils, "write_relay_configs", write)

    config, context, base_dir = runtime_input(codex_payload)
    relay = adapter.prepare_codex_relay(
        codex_payload["agent_name"], config, context, base_dir
    )

    assert relay is not None
    assert relay.gateway.executable == executable
    assert relay.gateway.url == "http://127.0.0.1:43210"
    assert relay.gateway.openai_base_url == "https://acme.example/v1"
    assert relay.plugin_config["components"][0]["config"]["version"] == 4
    resolve.assert_called_once_with(
        Path(codex_payload["base_dir"]).resolve(),
        "nemo-relay",
    )
    contract.assert_called_once_with(executable)
    load.assert_called_once_with(
        {
            "agent_name": "codex-test",
            "base_dir": codex_payload["base_dir"],
            "config": config.to_mapping(),
            "runtime_context": context.to_mapping(),
        },
        relay_release=(0, 7, 2),
    )
    write.assert_called_once_with(
        relay_config={},
        plugin_config={
            "version": 1,
            "components": [
                {
                    "kind": "observability",
                    "config": {"version": 4, "atif": {"enabled": True}},
                }
            ],
        },
    )


def test_prepare_relay_rejects_v2_observability_config(
    codex_payload, monkeypatch, tmp_path
):
    codex_payload["runtime_context"]["telemetry"] = {
        "relay_enabled": True,
        "metadata": {"telemetry_providers": ["relay"]},
    }
    relay_intent_path = tmp_path / "relay.json"
    relay_intent_path.write_text(
        json.dumps({"relay": {"config": {"version": 2}}}),
        encoding="utf-8",
    )
    os.environ["FABRIC_RELAY_CONFIG_PATH"] = str(relay_intent_path)
    executable = tmp_path / "nemo-relay"
    executable.touch()
    monkeypatch.setattr(
        adapter.relay_gateway,
        "resolve_relay_command",
        MagicMock(return_value=executable),
    )
    monkeypatch.setattr(
        adapter.relay_gateway,
        "relay_cli_contract",
        MagicMock(
            return_value=adapter.relay_gateway.RelayCliContract(version=(0, 7, 2))
        ),
    )

    config, context, base_dir = runtime_input(codex_payload)
    with pytest.raises(adapter.AdapterRelayError) as caught:
        adapter.prepare_codex_relay(
            codex_payload["agent_name"], config, context, base_dir
        )

    assert caught.value.code == "codex_relay_configuration_failed"
    assert isinstance(caught.value.__cause__, ValueError)
    assert str(caught.value.__cause__) == (
        "unsupported NeMo Relay observability config version 2; expected version 4"
    )


@pytest.mark.usefixtures("mock_codex")
def test_relay_stop_failure_is_reported_by_runtime_stop(
    codex_payload, monkeypatch, tmp_path
):
    gateway = adapter.relay_gateway.RelayGatewayLaunch(
        executable=tmp_path / "nemo-relay",
        config_path=tmp_path / "relay" / "config.toml",
        bind="127.0.0.1:43210",
        url="http://127.0.0.1:43210",
        log_path=tmp_path / "relay" / "gateway.log",
    )
    relay = adapter.CodexRelaySettings(
        gateway=gateway,
        plugin_config={"version": 1, "components": []},
    )
    monkeypatch.setattr(adapter, "prepare_codex_relay", lambda *_: relay)
    monkeypatch.setattr(
        adapter.relay_gateway, "start_relay_gateway", lambda **_: MagicMock()
    )
    monkeypatch.setattr(
        adapter.relay_gateway,
        "stop_relay_gateway",
        MagicMock(side_effect=adapter.relay_gateway.RelayGatewayError("stuck")),
    )

    async def scenario() -> tuple[dict[str, Any], adapter.lifecycle.LifecycleError]:
        runtime = adapter.CodexRuntime()
        await runtime.start(lifecycle_start_payload(codex_payload))
        output = result_view(await runtime.invoke(*lifecycle_invocation(codex_payload)))
        with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
            await runtime.stop()
        return output, caught.value

    output, error = asyncio.run(scenario())

    assert output["completed"] is True
    assert error.code == "codex_relay_stop_failed"


@pytest.mark.parametrize(
    "effort",
    [None, "none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"],
)
def test_native_sdk_controls_and_telemetry_are_request_scoped(
    codex_payload, mock_codex, effort
):
    settings = codex_payload["config"]["harness"]["settings"]
    settings.update(
        {
            "personality": "pragmatic",
            "reasoning_effort": effort,
            "output_schema": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
            },
        }
    )
    codex_payload["runtime_context"]["telemetry"] = {
        "relay_enabled": False,
        "metadata": {
            "telemetry_providers": ["native"],
            "native_config": {
                "components": [
                    {
                        "kind": "observability",
                        "enabled": True,
                        "config": {
                            "opentelemetry": {
                                "enabled": True,
                                "endpoint": "http://localhost:4318/v1/traces",
                                "transport": "http_binary",
                                "resource_attributes": {
                                    "deployment.environment": "test"
                                },
                            }
                        },
                    }
                ]
            },
        },
    }

    output = invoke_once(codex_payload)

    assert output["failed"] is False
    client = mock_codex.instances[0]
    start = client.thread_start.await_args.kwargs
    assert start["personality"] == adapter.Personality.pragmatic
    assert "service_name" not in start
    assert start["config"]["otel"] == {
        "environment": "test",
        "trace_exporter": {
            "otlp-http": {
                "endpoint": "http://localhost:4318/v1/traces",
                "protocol": "binary",
            }
        },
    }
    turn = client.thread.turn.await_args.kwargs
    assert turn["effort"] == (
        None if effort is None else adapter.ReasoningEffort(effort)
    )
    assert turn["output_schema"]["required"] == ["summary"]


def test_native_telemetry_requires_mapping(codex_payload):
    codex_payload["runtime_context"]["telemetry"] = {
        "relay_enabled": False,
        "metadata": {
            "telemetry_providers": ["native"],
            "native_config": [],
        },
    }

    with pytest.raises(
        adapter.AdapterConfigError, match="native_config must be a mapping"
    ):
        adapter.native_codex_telemetry_config(runtime_input(codex_payload)[1])


@pytest.mark.parametrize("deadline_expires", [True, False])
def test_timeout_interrupts_native_turn_and_closes_sdk(
    codex_payload, mock_codex, deadline_expires
):
    mock_blocking_thread = mock_thread("thread-timeout")

    async def block():
        await asyncio.sleep(60)

    # An SDK timeout before Fabric's deadline is not invocation expiry.
    mock_blocking_thread.handle.run.side_effect = (
        block if deadline_expires else TimeoutError("SDK request timed out")
    )
    mock_codex.next_thread = mock_blocking_thread
    codex_payload["runtime_context"]["deadline_millis"] = int(
        (time.time() + (0.05 if deadline_expires else 60)) * 1000
    )

    output = invoke_once(codex_payload)

    client = mock_codex.instances[0]
    assert output["error"]["code"] == (
        "timeout" if deadline_expires else "codex_timed_out"
    )
    assert client.thread.handle.interrupted is True
    assert client.closed is True


@pytest.mark.parametrize("deadline_expires", [True, False])
async def test_inventory_timeout_blocks_turn_and_reuse(
    codex_payload, mock_codex, deadline_expires
):
    runtime = adapter.CodexRuntime()
    await runtime.start(lifecycle_start_payload(codex_payload))
    client = mock_codex.instances[0]
    runtime._allowed_skill_files = frozenset()

    async def time_out(method, params, *, response_model):
        assert method == "skills/list"
        if deadline_expires:
            await asyncio.sleep(60)
        raise TimeoutError("SDK request timed out")

    mock_codex.skill_request.side_effect = time_out
    codex_payload["runtime_context"]["deadline_millis"] = int(
        (time.time() + (0.05 if deadline_expires else 60)) * 1000
    )
    try:
        first = result_view(await runtime.invoke(*lifecycle_invocation(codex_payload)))
        second = result_view(await runtime.invoke(*lifecycle_invocation(codex_payload)))
        assert first["error"]["code"] == (
            "timeout" if deadline_expires else "codex_timed_out"
        )
        assert "skills" not in first
        assert second["error"]["code"] == "codex_runtime_unavailable"
        client.thread.turn.assert_not_awaited()
    finally:
        await runtime.stop()
    assert client.closed is True


@pytest.mark.usefixtures("mock_codex")
def test_adapter_rejects_structured_input(codex_payload):
    codex_payload["request"]["input"] = {
        "messages": [{"role": "user", "content": "Inspect the change."}]
    }

    output = invoke_once(codex_payload)

    assert output["error"]["code"] == "codex_invalid_request"


def test_descriptor_has_no_codex_binary_requirement():
    descriptor = json.loads(
        (
            Path(__file__).parents[2]
            / "adapters"
            / "python"
            / "codex"
            / "codex.fabric-adapter.json"
        ).read_text(encoding="utf-8")
    )

    assert descriptor["capabilities"]["metadata"]["health_checks"] == [
        "live",
        "active",
        "ready",
    ]
    assert descriptor["adapter_id"] == "nvidia.fabric.codex"
    assert descriptor["settings_schema"]["properties"]["reasoning_effort"]["enum"] == [
        effort.value for effort in adapter.ReasoningEffort
    ]
    assert descriptor["runner"] == {
        "module": "nemo_fabric_adapters.codex.adapter",
    }
    assert descriptor["config"]["accepts"] == [
        "models",
        "models.base_url",
        "instructions.system",
        "mcp",
        "mcp.auth.oauth2",
        "skills",
    ]
    assert descriptor["config"]["system_instruction_modes"] == ["replace"]
    assert descriptor["model_schema"]["if"]["properties"]["provider"] == {
        "const": "openai"
    }
    assert descriptor["model_schema"]["else"]["required"] == [
        "base_url",
        "api_key_env",
    ]
    assert descriptor["model_schema"]["properties"]["settings"] == {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }
    assert "requirements" not in descriptor


def test_codex_config_resolves_sdk_adapter():
    from examples.code_review_agent import BASE_DIR, codex_config

    config = codex_config()
    skill_path = Path(__file__).parents[2] / "skills" / "nemo-fabric-integrate"
    config.add_skill_path(skill_path)
    config.add_mcp_server(
        "github",
        transport="streamable-http",
        url="https://mcp.example.test/mcp",
        exposure="harness_native",
    )
    plan = Fabric().plan(config, base_dir=BASE_DIR)

    assert plan.adapter.adapter_id == "nvidia.fabric.codex"
    assert plan.config.runtime.input_schema == "text"
    assert plan.config.harness.settings["reasoning_effort"] == "high"
    native = plan["capability_plan"]["native"]
    assert native["skill_paths"] == [str(skill_path)]
    assert native["mcp_servers"]["github"] == {
        "transport": "streamable-http",
        "url": "https://mcp.example.test/mcp",
        "exposure": "harness_native",
    }
    unsupported = plan["capability_plan"]["unsupported"]
    assert not unsupported.get("skill_paths")
    assert not unsupported.get("mcp_servers")


def test_environment_does_not_mutate_parent(codex_payload):
    os.environ["FABRIC_UNRELATED_SECRET"] = "parent-value"

    child = adapter.child_environment(*runtime_input(codex_payload))

    assert child["FABRIC_UNRELATED_SECRET"] == ""
    assert os.environ["FABRIC_UNRELATED_SECRET"] == "parent-value"


def test_environment_preserves_runtime_telemetry_env(codex_payload):
    codex_payload["runtime_context"]["telemetry"] = {
        "relay_enabled": False,
        "env": {
            "FABRIC_RELAY_ENABLED": "true",
            "FABRIC_RELAY_CONFIG_PATH": "/tmp/relay.json",
            "CODEX_EXPLICIT": "telemetry",
        },
    }
    codex_payload["runtime_context"]["environment"]["env"] = {
        "CODEX_EXPLICIT": "configured"
    }
    os.environ["FABRIC_RELAY_CONFIG_PATH"] = "/tmp/parent-relay.json"

    child = adapter.child_environment(*runtime_input(codex_payload))

    assert child["FABRIC_RELAY_ENABLED"] == "true"
    assert child["FABRIC_RELAY_CONFIG_PATH"] == "/tmp/relay.json"
    assert child["CODEX_EXPLICIT"] == "configured"


@pytest.mark.parametrize(
    "telemetry_env",
    [
        [],
        {1: "value"},
        {"OTEL_EXPORTER_OTLP_ENDPOINT": 4318},
    ],
)
def test_environment_rejects_non_string_runtime_telemetry_env(
    codex_payload, telemetry_env
):
    codex_payload["runtime_context"]["telemetry"] = {
        "relay_enabled": False,
        "env": telemetry_env,
    }

    with pytest.raises(ContractValidationError, match=r"telemetry\.env"):
        runtime_input(codex_payload)


@pytest.mark.parametrize("telemetry", [[], "invalid"])
def test_environment_rejects_non_mapping_runtime_telemetry(codex_payload, telemetry):
    codex_payload["runtime_context"]["telemetry"] = telemetry

    with pytest.raises(ContractValidationError, match="telemetry"):
        runtime_input(codex_payload)


def test_runtime_context_validation_uses_lifecycle_error():
    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        adapter._runtime_context({"runtime_context": {}})

    assert caught.value.code == "codex_invalid_runtime_context"


def test_main_serves_persistent_runtime(monkeypatch):
    serve = MagicMock()
    monkeypatch.setattr(adapter.lifecycle, "serve", serve)

    adapter.main()

    serve.assert_called_once_with(
        adapter.CodexRuntime, config_loader=AgentConfig.from_mapping
    )


@pytest.mark.parametrize("effort", [True, 1, [], {}, "", "unknown"])
def test_native_reasoning_effort_rejected_before_startup(
    codex_payload, mock_codex, monkeypatch, effort
):
    codex_payload["config"]["harness"]["settings"]["reasoning_effort"] = effort
    prepare_relay = MagicMock()
    monkeypatch.setattr(adapter, "prepare_codex_relay", prepare_relay)

    error = runtime_start_error(codex_payload)

    assert error.code == "codex_invalid_configuration"
    assert error.message in {
        "reasoning_effort is invalid",
        "harness.settings.reasoning_effort must be a non-empty string",
    }
    prepare_relay.assert_not_called()
    assert mock_codex.instances == []


@pytest.fixture(name="codex_health")
async def codex_health_fixture(codex_payload, mock_codex):
    from openai_codex.generated.v2_all import ThreadReadResponse

    runtime = adapter.CodexRuntime()
    await runtime.start(lifecycle_start_payload(codex_payload))
    client, thread = runtime._client, runtime._thread
    process = MagicMock(spec=subprocess.Popen)
    process.poll.return_value = None
    client._initialized = True
    client._client._sync = SimpleNamespace(_proc=process)
    thread._codex = client
    thread.read = AsyncMock(
        return_value=ThreadReadResponse.model_validate(
            {
                "thread": {
                    "id": thread.id,
                    "sessionId": thread.id,
                    "cliVersion": "0.154.0",
                    "createdAt": 1,
                    "updatedAt": 1,
                    "cwd": codex_payload["runtime_context"]["environment"]["workspace"],
                    "ephemeral": False,
                    "modelProvider": "openai",
                    "preview": "",
                    "source": "appServer",
                    "status": {"type": "idle"},
                    "turns": [],
                }
            }
        )
    )
    try:
        yield runtime, client, thread, process
    finally:
        await runtime.stop()


@pytest.mark.parametrize("level", ["live", "active", "ready"])
async def test_health_uses_native_evidence(codex_health, level):
    from nemo_fabric_adapter_contract.models import AdapterCheckResult

    runtime, client, thread, process = codex_health
    result = await runtime.check(level)

    AdapterCheckResult.from_mapping(result)
    assert (result["outcome"], result["reason_code"], result["activity"]) == (
        "passed",
        None,
        "idle",
    )
    assert (
        result["source"]
        == {
            "live": "fabric.adapter.liveness",
            "active": "fabric.adapter.interface",
            "ready": "fabric.adapter.readiness",
        }[level]
    )
    assert result["observed_at"] is not None
    process.poll.assert_called()
    if level == "live":
        thread.read.assert_not_awaited()
    else:
        thread.read.assert_awaited_once_with(include_turns=False)
    thread.turn.assert_not_awaited()
    client.close.assert_not_awaited()


@pytest.mark.parametrize("level", ["live", "active", "ready"])
async def test_health_detects_owned_process_exit(codex_health, level):
    runtime, _, thread, process = codex_health
    process.poll.return_value = 1

    result = await runtime.check(level)

    assert (result["outcome"], result["reason_code"], result["activity"]) == (
        "failed",
        "agent_exited",
        "stopped",
    )
    thread.read.assert_not_awaited()


@pytest.mark.parametrize("level", ["active", "ready"])
@pytest.mark.parametrize(
    "change", ["unchanged", "unusable", "uninitialized", "process"]
)
@pytest.mark.parametrize("exited", [False, True])
async def test_health_preserves_owned_process_exit_during_native_error(
    codex_health, level, change, exited
):
    runtime, client, thread, process = codex_health

    async def read(**kwargs):
        if exited:
            process.poll.return_value = 7
        if change == "unusable":
            runtime._unusable = True
        elif change == "uninitialized":
            client._initialized = False
        elif change == "process":
            client._client._sync._proc = MagicMock(spec=subprocess.Popen)
        raise RuntimeError("private-native-probe-detail")

    thread.read.side_effect = read
    result = await runtime.check(level)

    if change == "process" or (not exited and change != "unchanged"):
        expected = ("unknown", "observation_changed", "unknown")
    elif exited:
        expected = ("failed", "agent_exited", "stopped")
    else:
        expected = ("unknown", "probe_error", "idle")
    assert (result["outcome"], result["reason_code"], result["activity"]) == expected
    assert (result["observed_at"] is None) == (
        result["reason_code"] == "observation_changed"
    )
    assert "private-native-probe-detail" not in json.dumps(result)
    client.close.assert_not_awaited()


@pytest.mark.parametrize(
    ("status", "level", "outcome", "reason"),
    [
        ("notLoaded", "active", "failed", "session_closed"),
        ("notLoaded", "ready", "failed", "session_closed"),
        ("systemError", "active", "passed", None),
        ("systemError", "ready", "failed", "health_failed"),
        ("active", "ready", "passed", None),
    ],
)
async def test_health_qualifies_native_thread_status(
    codex_health, status, level, outcome, reason
):
    from openai_codex.generated.v2_all import ThreadStatus

    runtime, _, thread, _ = codex_health
    native = {"type": status}
    if status == "active":
        native["activeFlags"] = []
    thread.read.return_value.thread.status = ThreadStatus.model_validate(native)

    result = await runtime.check(level)

    assert (result["outcome"], result["reason_code"]) == (outcome, reason)


@pytest.mark.parametrize(
    "invalid",
    [
        "missing_process",
        "uninitialized",
        "unusable",
        "foreign_thread",
        "wrong_id",
        "malformed",
        "probe_error",
    ],
)
async def test_health_does_not_promote_invalid_evidence(codex_health, invalid):
    runtime, client, thread, _ = codex_health
    if invalid == "missing_process":
        client._client._sync._proc = None
    elif invalid == "uninitialized":
        client._initialized = False
    elif invalid == "unusable":
        runtime._unusable = True
    elif invalid == "foreign_thread":
        thread._codex = object()
    elif invalid == "wrong_id":
        thread.read.return_value.thread.id = "other-thread"
    elif invalid == "malformed":
        thread.read.return_value = {"thread": {"status": {"type": "idle"}}}
    else:
        thread.read.side_effect = RuntimeError("credential-bearing native error")

    result = await runtime.check("ready")

    assert result["outcome"] != "passed"
    assert "credential-bearing" not in json.dumps(result)
    client.close.assert_not_awaited()


@pytest.mark.parametrize("level", ["active", "ready"])
async def test_health_reports_current_native_probe_cancellation(codex_health, level):
    runtime, client, thread, _ = codex_health
    thread.read.side_effect = asyncio.CancelledError

    result = await runtime.check(level)

    assert (result["outcome"], result["reason_code"], result["activity"]) == (
        "unknown",
        "probe_error",
        "idle",
    )
    assert result["observed_at"] is not None
    thread.read.assert_awaited_once_with(include_turns=False)
    client.close.assert_not_awaited()


@pytest.mark.parametrize(
    "change",
    [
        "stop",
        "client",
        "process",
        "thread",
        "thread_id",
        "unusable",
        "initialized",
        "thread_owner",
        "config",
        "runtime_id",
    ],
)
async def test_health_invalidates_observation_when_ownership_changes(
    codex_health, change
):
    runtime, client, thread, _ = codex_health
    response = thread.read.return_value

    async def read(**kwargs):
        if change == "stop":
            await runtime.stop()
        elif change == "client":
            runtime._client = MagicMock(spec=AsyncCodex)
        elif change == "process":
            client._client._sync._proc = MagicMock(spec=subprocess.Popen)
        elif change == "thread":
            runtime._thread = MagicMock(spec=AsyncThread)
        elif change == "thread_id":
            thread.id = "replacement-id"
        elif change == "initialized":
            client._initialized = False
        elif change == "thread_owner":
            thread._codex = object()
        elif change == "config":
            runtime._config = object()
        elif change == "runtime_id":
            runtime._fabric_runtime_id = "replacement-runtime"
        else:
            runtime._unusable = True
        return response

    thread.read.side_effect = read
    result = await runtime.check("ready")

    assert (result["outcome"], result["reason_code"]) == (
        "unknown",
        "observation_changed",
    )
    if change == "client":
        runtime._client = client


async def test_health_native_request_is_bounded_and_recovers_after_timeouts(
    codex_health,
):
    runtime, client, thread, _ = codex_health
    entered, release = asyncio.Event(), asyncio.Event()
    response = thread.read.return_value

    async def read(**kwargs):
        entered.set()
        await release.wait()
        return response

    thread.read.side_effect = read
    try:
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.02):
                await runtime.check("ready")
        await entered.wait()
        for _ in range(5):
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0.01):
                    await runtime.check("active")
        assert thread.read.await_count == 1
        assert not runtime._health_task.cancelled()
        client.close.assert_not_awaited()
    finally:
        release.set()
        await asyncio.sleep(0)
    thread.read.side_effect = None
    assert (await runtime.check("ready"))["outcome"] == "passed"
    assert thread.read.await_count == 2


async def test_health_passes_during_invocation(codex_health, codex_payload):
    runtime, _, thread, _ = codex_health
    entered, release = asyncio.Event(), asyncio.Event()
    handle = thread.turn.return_value

    async def run():
        entered.set()
        await release.wait()
        return successful_result()

    handle.run.side_effect = run
    invocation = asyncio.create_task(
        runtime.invoke(*lifecycle_invocation(codex_payload))
    )
    try:
        await entered.wait()
        for level in ("live", "active", "ready"):
            async with asyncio.timeout(1):
                result = await runtime.check(level)
            assert (result["outcome"], result["activity"]) == ("passed", "busy")
            assert not invocation.done()
        handle.interrupt.assert_not_awaited()
    finally:
        release.set()
        await invocation
    assert (await runtime.check("ready"))["activity"] == "idle"


async def test_health_unstarted_and_unsupported():
    runtime = adapter.CodexRuntime()
    assert (await runtime.check("ready"))["reason_code"] == "runtime_unavailable"
    result = await runtime.check("other")
    assert (result["outcome"], result["reason_code"]) == (
        "unsupported",
        "unsupported_level",
    )


async def test_health_timeout_consumes_late_native_errors_without_logging(codex_health):
    runtime, _, thread, _ = codex_health
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    diagnostics = []
    release = asyncio.Event()
    pending = None

    async def delayed_error(*_args, **_kwargs):
        await release.wait()
        raise RuntimeError("private-native-health-detail")

    thread.read.side_effect = delayed_error
    loop.set_exception_handler(
        lambda _loop, context: diagnostics.append(context["message"])
    )
    try:
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.03):
                await runtime.check("ready")
        pending = runtime._health_task
        assert pending is not None and not pending.done()
        pending_ref = weakref.ref(pending)
        release.set()
        await asyncio.wait({pending})
        await asyncio.sleep(0)
        assert not pending.cancelled()
        runtime._health_task = None
        pending = None
        gc.collect()
        assert pending_ref() is None
        assert diagnostics == []
        thread.read.assert_awaited_once()
    finally:
        release.set()
        if pending is not None:
            await asyncio.gather(pending, return_exceptions=True)
        loop.set_exception_handler(previous_handler)


@pytest.mark.parametrize("completion", ["error", "cancelled"])
async def test_health_obtains_fresh_evidence_after_an_older_probe_fails(
    codex_health, completion
):
    runtime, _, thread, _ = codex_health
    release = asyncio.Event()

    async def diagnostic(*_args, **_kwargs):
        if thread.read.await_count == 1:
            await release.wait()
            if completion == "cancelled":
                raise asyncio.CancelledError
            raise RuntimeError("private-prior-probe-detail")
        return thread.read.return_value

    thread.read.side_effect = diagnostic
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.03):
            await runtime.check("ready")
    pending = runtime._health_task
    assert pending is not None and not pending.done()
    checking = asyncio.create_task(runtime.check("ready"))
    try:
        await asyncio.sleep(0)
        assert thread.read.await_count == 1
        assert not checking.done()
        release.set()
        result = await asyncio.wait_for(checking, 1)
        assert (result["outcome"], result["reason_code"]) == ("passed", None)
        assert thread.read.await_count == 2
    finally:
        release.set()
        await asyncio.gather(pending, checking, return_exceptions=True)


@pytest.mark.parametrize("hosts", [["MODEL.TEST."], []])
def test_codex_relay_propagates_explicit_http_model_hosts(
    codex_payload, monkeypatch, tmp_path, hosts
):
    import tomllib

    codex_payload["config"]["harness"]["settings"]["insecure_http_model_hosts"] = hosts
    codex_payload["runtime_context"]["telemetry"] = {
        "relay_enabled": True,
        "metadata": {"telemetry_providers": ["relay"]},
    }
    intent = tmp_path / "relay.json"
    intent.write_text(
        json.dumps({"relay": {"config": {"version": 1, "components": []}}})
    )
    os.environ["FABRIC_RELAY_CONFIG_PATH"] = str(intent)
    monkeypatch.setattr(
        adapter.relay_gateway,
        "resolve_relay_command",
        MagicMock(return_value=tmp_path / "nemo-relay"),
    )
    monkeypatch.setattr(
        adapter.relay_gateway,
        "relay_cli_contract",
        MagicMock(
            return_value=adapter.relay_gateway.RelayCliContract(version=(0, 11, 0))
        ),
    )
    config, context, base_dir = runtime_input(codex_payload)
    relay = adapter.prepare_codex_relay(
        codex_payload["agent_name"], config, context, base_dir
    )
    with relay.gateway.config_path.open("rb") as stream:
        gateway_config = tomllib.load(stream)
    assert gateway_config == {
        "upstream": {"insecure_http_model_hosts": (["model.test"] if hosts else [])}
    }


@pytest.mark.parametrize(
    ("hosts", "version", "message"),
    [
        (["model.test:80"], (0, 11, 0), "insecure_http_model_hosts"),
        (["model.test"], (0, 10, 4), ">=0.11.0"),
        ([], (0, 10, 4), ">=0.11.0"),
    ],
)
def test_codex_relay_reports_invalid_or_unsupported_http_model_hosts(
    codex_payload, monkeypatch, tmp_path, hosts, version, message
):
    codex_payload["config"]["harness"]["settings"]["insecure_http_model_hosts"] = hosts
    codex_payload["runtime_context"]["telemetry"] = {"relay_enabled": True}
    monkeypatch.setattr(
        adapter.relay_gateway,
        "resolve_relay_command",
        MagicMock(return_value=tmp_path / "nemo-relay"),
    )
    monkeypatch.setattr(
        adapter.relay_gateway,
        "relay_cli_contract",
        MagicMock(return_value=adapter.relay_gateway.RelayCliContract(version=version)),
    )
    write_configs = MagicMock()
    monkeypatch.setattr(adapter.common_utils, "write_relay_configs", write_configs)
    config, context, base_dir = runtime_input(codex_payload)
    with pytest.raises(adapter.AdapterRelayError, match=message) as caught:
        adapter.prepare_codex_relay(
            codex_payload["agent_name"], config, context, base_dir
        )

    assert caught.value.code == "codex_relay_invalid_http_model_hosts"
    assert isinstance(caught.value.__cause__, adapter.RelayHttpModelError)
    write_configs.assert_not_called()
