# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deep Agents keeps one session per stateful streamable HTTP MCP server per runtime.

These tests run the real Deep Agents runtime against an in-process streamable
HTTP MCP server. A scripted chat model issues the tool calls.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any

import httpx
import pytest
import pytest_asyncio
import uvicorn
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from mcp.server.fastmcp import Context
from mcp.server.fastmcp import FastMCP
from nemo_fabric_adapter_contract.models import AgentConfig
from nemo_fabric_adapter_contract.models import AgentRunRequest
from nemo_fabric_adapter_contract.models import AgentRunStatus
from nemo_fabric_adapter_contract.models import RuntimeContext
from nemo_fabric_adapters.deepagents import adapter
from sse_starlette.sse import AppStatus

MISSING = "<missing>"


@dataclass
class McpServer:
    """A running MCP server and what it observed."""

    url: str
    app: FastMCP
    initialized: list[str] = field(default_factory=list)
    terminated: list[str] = field(default_factory=list)
    calls: list[tuple[str, str, str]] = field(default_factory=list)

    def live_sessions(self) -> int:
        return len(self.app.session_manager._server_instances)

    def sessions_of(self, tool: str) -> list[str]:
        return [session for name, session, _ in self.calls if name == tool]

    def results_of(self, tool: str) -> list[str]:
        return [result for name, _, result in self.calls if name == tool]


async def _serve(port: int, stateless: bool) -> AsyncIterator[McpServer]:
    # sse-starlette keeps a process-wide shutdown flag that an earlier server's
    # shutdown leaves set, which would end this server's SSE responses at once.
    AppStatus.should_exit = False
    app = FastMCP("stateful", stateless_http=stateless)
    server = McpServer(url=f"http://127.0.0.1:{port}/mcp", app=app)
    state: dict[str, dict[str, str]] = {}

    def session_of(ctx: Context) -> str:
        return ctx.request_context.request.headers.get("mcp-session-id", "")

    @app.tool()
    def remember(key: str, value: str, ctx: Context) -> str:
        """Store a value in this MCP session."""
        state.setdefault(session_of(ctx), {})[key] = value
        server.calls.append(("remember", session_of(ctx), value))
        return f"stored {key}"

    @app.tool()
    def recall(key: str, ctx: Context) -> str:
        """Read a value stored earlier in this MCP session."""
        result = state.get(session_of(ctx), {}).get(key, MISSING)
        server.calls.append(("recall", session_of(ctx), result))
        return result

    http_app = app.streamable_http_app()

    async def recording_app(scope, receive, send):
        if scope["type"] != "http":
            return await http_app(scope, receive, send)
        request_session = dict(scope["headers"]).get(b"mcp-session-id", b"").decode()
        if scope["method"] == "DELETE" and request_session:
            server.terminated.append(request_session)

        async def recording_send(message):
            if message["type"] == "http.response.start" and not request_session:
                for key, value in message.get("headers", []):
                    if key.lower() == b"mcp-session-id":
                        server.initialized.append(value.decode())
            await send(message)

        return await http_app(scope, receive, recording_send)

    uvicorn_server = uvicorn.Server(
        uvicorn.Config(
            recording_app,
            host="127.0.0.1",
            port=port,
            log_config=None,
            access_log=False,
            ws="none",
        )
    )
    serving = asyncio.create_task(uvicorn_server.serve())
    try:
        async with asyncio.timeout(5):
            while not uvicorn_server.started:
                await asyncio.sleep(0.01)
        yield server
    finally:
        uvicorn_server.should_exit = True
        await asyncio.wait_for(serving, 10)


@pytest_asyncio.fixture(name="stateful_server", loop_scope="function")
async def stateful_server_fixture(unused_tcp_port):
    async for server in _serve(unused_tcp_port, stateless=False):
        yield server


@pytest_asyncio.fixture(name="stateless_server", loop_scope="function")
async def stateless_server_fixture(unused_tcp_port):
    async for server in _serve(unused_tcp_port, stateless=True):
        yield server


def _call(*calls: tuple[str, dict[str, str]]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args, "id": f"{name}-{index}", "type": "tool_call"}
            for index, (name, args) in enumerate(calls)
        ],
    )


def _done() -> AIMessage:
    return AIMessage(content="done")


@pytest.fixture(name="script_models")
def script_models_fixture(monkeypatch):
    """Give each started runtime the next scripted chat model."""
    scripts: list[list[AIMessage]] = []

    def build_chat_model(*_args: Any, **_kwargs: Any) -> tuple[Any, str, None]:
        model = GenericFakeChatModel(messages=iter(scripts.pop(0)))
        object.__setattr__(model, "bind_tools", lambda _tools, **_kw: model)
        return model, "scripted", None

    monkeypatch.setattr(adapter, "build_chat_model", build_chat_model)
    monkeypatch.setenv("FABRIC_MCP_SESSION_TEST_KEY", "local-test-only")
    return scripts


class Runtime:
    """A started Deep Agents runtime with a numbered invocation helper."""

    def __init__(self, base: Path, runtime_id: str, url: str) -> None:
        base.mkdir()
        self.runtime = adapter.DeepAgentsRuntime()
        self.turns = 0
        self.context = {
            "runtime_id": runtime_id,
            "invocation_id": "start",
            "request_id": "start",
            "environment": {
                "environment_id": "mcp-sessions",
                "provider": "test",
                "control_location": "in_env_control",
                "workspace": str(base),
                "ownership": "caller_owned",
            },
            "artifacts": {},
        }
        self.payload = {
            "base_dir": str(base),
            "config": AgentConfig.from_mapping(
                {
                    "harness": {"settings": {}},
                    "models": {
                        "default": {
                            "provider": "nvidia",
                            "model": "scripted",
                            "api_key_env": "FABRIC_MCP_SESSION_TEST_KEY",
                            "base_url": "http://127.0.0.1:9/v1",
                        }
                    },
                    "mcp": {
                        "servers": {
                            "state": {"transport": "streamable_http", "url": url}
                        }
                    },
                }
            ),
            "runtime_context": self.context,
        }

    async def start(self) -> Runtime:
        await self.runtime.start(self.payload)
        return self

    async def turn(self) -> AgentRunStatus:
        self.turns += 1
        context = RuntimeContext.from_mapping(
            {
                **self.context,
                "invocation_id": f"turn-{self.turns}",
                "request_id": f"turn-{self.turns}",
            }
        )
        result = await self.runtime.invoke(
            AgentRunRequest.from_mapping({"input": "use the tools"}), context
        )
        return result.status


async def test_stateful_server_keeps_one_session_per_runtime(
    tmp_path, stateful_server, script_models
):
    """Warm turns share a session; another runtime gets its own; stop releases both."""
    remember = ("remember", {"key": "k", "value": "first"})
    recall = ("recall", {"key": "k"})
    script_models.append([_call(remember), _done(), _call(recall), _done()])
    script_models.append(
        [
            _call(recall),
            _call(("remember", {"key": "k", "value": "second"})),
            _call(recall),
            _done(),
        ]
    )
    first = await Runtime(tmp_path / "a", "rt-a", stateful_server.url).start()
    second = None
    try:
        assert len(stateful_server.initialized) == 1
        assert await first.turn() == AgentRunStatus.SUCCEEDED
        assert await first.turn() == AgentRunStatus.SUCCEEDED
        second = await Runtime(tmp_path / "b", "rt-b", stateful_server.url).start()
        assert await second.turn() == AgentRunStatus.SUCCEEDED
        assert stateful_server.live_sessions() == 2
    finally:
        await first.runtime.stop()
        if second is not None:
            await second.runtime.stop()

    assert stateful_server.results_of("recall") == ["first", MISSING, "second"]
    first_session, second_session = stateful_server.initialized
    assert stateful_server.sessions_of("remember") == [first_session, second_session]
    assert stateful_server.sessions_of("recall") == [
        first_session,
        second_session,
        second_session,
    ]
    assert sorted(stateful_server.terminated) == sorted(stateful_server.initialized)
    assert stateful_server.live_sessions() == 0


async def test_parallel_tool_calls_share_the_session(
    tmp_path, stateful_server, script_models
):
    script_models.append(
        [
            _call(
                ("remember", {"key": "a", "value": "1"}),
                ("remember", {"key": "b", "value": "2"}),
            ),
            _call(("recall", {"key": "a"}), ("recall", {"key": "b"})),
            _done(),
        ]
    )
    runtime = await Runtime(tmp_path / "a", "rt-a", stateful_server.url).start()
    try:
        assert await runtime.turn() == AgentRunStatus.SUCCEEDED
    finally:
        await runtime.runtime.stop()

    assert sorted(stateful_server.results_of("recall")) == ["1", "2"]
    assert {session for _, session, _ in stateful_server.calls} == set(
        stateful_server.initialized
    )
    assert len(stateful_server.initialized) == 1


async def test_ended_session_fails_the_call_and_the_next_call_reconnects(
    tmp_path, stateful_server, script_models
):
    """A session the server ended is not retried; the next turn opens a new one."""
    remember = ("remember", {"key": "k", "value": "lost"})
    recall = ("recall", {"key": "k"})
    script_models.append([_call(recall), _call(remember), _call(recall), _done()])
    runtime = await Runtime(tmp_path / "a", "rt-a", stateful_server.url).start()
    try:
        async with httpx.AsyncClient() as client:
            response = await client.delete(
                stateful_server.url,
                headers={"mcp-session-id": stateful_server.initialized[0]},
            )
        assert response.status_code == 200
        assert await runtime.turn() == AgentRunStatus.FAILED
        assert stateful_server.calls == []
        assert await runtime.turn() == AgentRunStatus.SUCCEEDED
    finally:
        await runtime.runtime.stop()

    assert stateful_server.results_of("recall") == ["lost"]
    assert len(stateful_server.initialized) == 2
    assert stateful_server.live_sessions() == 0


async def test_stateless_server_keeps_a_session_per_call(
    tmp_path, stateless_server, script_models
):
    script_models.append(
        [
            _call(("remember", {"key": "k", "value": "v"})),
            _call(("recall", {"key": "k"})),
            _done(),
        ]
    )
    runtime = await Runtime(tmp_path / "a", "rt-a", stateless_server.url).start()
    try:
        assert runtime.runtime._mcp_sessions == []
        assert await runtime.turn() == AgentRunStatus.SUCCEEDED
    finally:
        await runtime.runtime.stop()

    assert [name for name, _, _ in stateless_server.calls] == ["remember", "recall"]
    assert stateless_server.initialized == []
    assert stateless_server.terminated == []


async def test_failed_start_closes_the_session(
    tmp_path, stateful_server, script_models, monkeypatch
):
    async def fail_checkpointer(_path: Any) -> Any:
        raise RuntimeError("checkpointer unavailable")

    script_models.append([_done()])
    monkeypatch.setattr(adapter, "open_checkpointer", fail_checkpointer)
    runtime = Runtime(tmp_path / "a", "rt-a", stateful_server.url)
    with pytest.raises(RuntimeError, match="checkpointer unavailable"):
        await runtime.start()

    assert len(stateful_server.initialized) == 1
    assert stateful_server.terminated == stateful_server.initialized
    assert stateful_server.live_sessions() == 0


async def test_failed_tool_load_closes_the_session(
    tmp_path, stateful_server, script_models, monkeypatch
):
    import langchain_mcp_adapters.tools as mcp_tools

    async def fail_load(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("tool listing failed")

    script_models.append([_done()])
    monkeypatch.setattr(mcp_tools, "load_mcp_tools", fail_load)
    runtime = await Runtime(tmp_path / "a", "rt-a", stateful_server.url).start()
    try:
        # The server is reported as unavailable and its session is not kept.
        assert runtime.runtime._mcp_sessions == []
        assert [entry["name"] for entry in runtime.runtime._mcp_unavailable] == [
            "state"
        ]
        assert len(stateful_server.initialized) == 1
        assert stateful_server.terminated == stateful_server.initialized
        assert stateful_server.live_sessions() == 0
    finally:
        await runtime.runtime.stop()


async def test_open_gives_up_when_initialize_never_answers(monkeypatch):
    import langchain_mcp_adapters.sessions as mcp_sessions

    @asynccontextmanager
    async def hung_session(_connection: Any) -> AsyncIterator[Any]:
        await asyncio.Event().wait()
        yield None

    monkeypatch.setattr(mcp_sessions, "create_session", hung_session)
    monkeypatch.setattr(adapter, "MCP_DISCOVERY_TIMEOUT_SECONDS", 0.05)
    holder = adapter.PersistentMcpSession(
        "state", {"transport": "streamable_http", "url": "http://127.0.0.1:9/mcp"}
    )
    with pytest.raises(TimeoutError):
        await holder.session()
    assert holder._owner is None
    await asyncio.wait_for(holder.close(), timeout=1)


async def test_close_cancels_a_session_task_that_does_not_exit(monkeypatch):
    monkeypatch.setattr(adapter, "MCP_SESSION_CLOSE_GRACE_SECONDS", 0.05)
    holder = adapter.PersistentMcpSession(
        "state", {"transport": "streamable_http", "url": "http://127.0.0.1:9/mcp"}
    )

    async def ignore_release() -> None:
        await asyncio.Event().wait()

    owner = asyncio.create_task(ignore_release())
    holder._owner = owner
    holder._release = asyncio.Event()
    holder._session = object()

    await asyncio.wait_for(holder.close(), timeout=1)
    assert owner.done()
    with pytest.raises(RuntimeError, match="closed"):
        await holder.session()
