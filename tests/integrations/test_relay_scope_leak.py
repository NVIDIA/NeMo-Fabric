# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Integration coverage for overlapping LangGraph runs on Relay's shared scope stack.

Relay restores the stack after an out-of-order sibling pop. The Deep Agents adapter
still captures a baseline and quarantines telemetry if a scope is ever stranded, so
these tests drive the actual Relay callback and scope rather than a stub.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import uuid
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
from nemo_fabric_adapter_contract.models import RuntimeContext
from nemo_fabric_adapters.deepagents import adapter
from nemo_fabric_adapters.common.utils import relay_request_context

nemo_relay = pytest.importorskip("nemo_relay", reason="requires the nemo-relay extra")

from nemo_relay.integrations.langchain.callbacks import (  # noqa: E402
    NemoRelayCallbackHandler,
)


@pytest.fixture(autouse=True)
def isolated_scope_stack(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Give each test its own Relay scope stack; the stack is process-global."""

    os.environ["XDG_CONFIG_HOME"] = str(tmp_path / "xdg-config")
    monkeypatch.chdir(tmp_path)
    token = nemo_relay._scope_stack_var.set(nemo_relay.create_scope_stack())
    try:
        yield
    finally:
        nemo_relay._scope_stack_var.reset(token)


@pytest.fixture(name="make_runtime_context")
def make_runtime_context_fixture(
    tmp_path: Path,
) -> Callable[[str, str], RuntimeContext]:
    def make(request_id: str, invocation_id: str) -> RuntimeContext:
        return RuntimeContext.from_mapping(
            {
                "runtime_id": "runtime-1",
                "invocation_id": invocation_id,
                "request_id": request_id,
                "environment": {
                    "environment_id": "test-environment",
                    "provider": "test",
                    "control_location": "in_env_control",
                    "workspace": str(tmp_path),
                    "ownership": "caller_owned",
                },
                "artifacts": {},
            }
        )

    return make


async def _overlapping_chain_runs(handler: NemoRelayCallbackHandler) -> None:
    """Close two sibling chain runs out of LIFO order, as LangGraph's tasks do."""

    run_a, run_b = uuid.uuid4(), uuid.uuid4()
    a_started, b_started, allow_b_end = (asyncio.Event() for _ in range(3))

    async def drive_a() -> None:
        handler.on_chain_start({}, {"task": "A"}, run_id=run_a, name="A")
        a_started.set()
        await b_started.wait()
        handler.on_chain_end({"done": "A"}, run_id=run_a)
        allow_b_end.set()

    async def drive_b() -> None:
        await a_started.wait()
        handler.on_chain_start({}, {"task": "B"}, run_id=run_b, name="B")
        b_started.set()
        await allow_b_end.wait()
        handler.on_chain_end({"done": "B"}, run_id=run_b)

    await asyncio.gather(asyncio.create_task(drive_a()), asyncio.create_task(drive_b()))


async def test_overlapping_chain_runs_leave_the_shared_stack_restored():
    handler = NemoRelayCallbackHandler()
    baseline = nemo_relay.scope.get_handle()

    with nemo_relay.scope.scope("deepagents-request", nemo_relay.ScopeType.Agent):
        await _overlapping_chain_runs(handler)

    assert handler._scope_handles == {}
    assert nemo_relay.scope.get_handle().uuid == baseline.uuid
    assert adapter._scope_top_unchanged(baseline) is True


async def test_a_clean_turn_leaves_the_stack_restored():
    """The detector must not report damage for a properly nested turn."""

    baseline = adapter._current_scope_handle()
    with nemo_relay.scope.scope("deepagents-request", nemo_relay.ScopeType.Agent):
        await asyncio.sleep(0)

    assert adapter._scope_top_unchanged(baseline) is True


@pytest.mark.parametrize(
    "request_ids",
    [
        [
            "018f47a4-3af7-7d94-8e61-9f0f89b5d312",
            "018f47a4-3af7-7d94-8e61-9f0f89b5d313",
        ],
        ["request-first", "request-second"],
    ],
)
def test_two_turns_share_a_real_relay_root_and_restore_scope(request_ids):
    root = "018f47a4-3af7-7d94-8e61-9f0f89b5d314"
    baseline = nemo_relay.scope.get_handle()
    roots = []
    for request_id in request_ids:
        context, metadata = relay_request_context(request_id, root)
        with context:
            with nemo_relay.scope.scope("turn", nemo_relay.ScopeType.Agent):
                propagation = nemo_relay.capture_propagation_context()
                roots.append(str(propagation.root_uuid))
                assert metadata["nemo_fabric_request_id"] == request_id
        assert nemo_relay.scope.get_handle().uuid == baseline.uuid
    assert roots == [root, root]


class _RecordingScope:
    """The real Relay scope, with a note of which turns opened one."""

    def __init__(self) -> None:
        self.opened: list[str] = []
        self.parent_uuids: list[str] = []
        self.metadata: list[object] = []

    pop = staticmethod(nemo_relay.scope.pop)

    def push(self, name: str, scope_type: object, **kwargs: object):
        self.opened.append(name)
        self.parent_uuids.append(str(nemo_relay.scope.get_handle().uuid))
        self.metadata.append(kwargs.get("metadata"))
        return nemo_relay.scope.push(name, scope_type, **kwargs)


class _NoopPlugin:
    """Stand-in for the Relay plugin, which needs a live gateway config to start."""

    @contextlib.asynccontextmanager
    async def activate(self, config: object):
        yield SimpleNamespace(
            report={"config": {"diagnostics": [], "runtime_diagnostics": []}}
        )


async def test_uuid_request_id_seeds_real_relay_parent(
    monkeypatch, make_runtime_context
):
    async def fake_invoke(agent, user_message, thread_id, callbacks=None):
        return {"messages": []}, [], []

    monkeypatch.setattr(adapter, "invoke_compiled_agent", fake_invoke)

    baseline = nemo_relay.scope.get_handle()
    recording_scope = _RecordingScope()
    runtime = adapter.DeepAgentsRuntime()
    runtime._agent = object()
    runtime._relay_plugin = _NoopPlugin()
    runtime._relay_plugin_config = {}
    runtime._relay_scope = recording_scope
    runtime._relay_scope_type = nemo_relay.ScopeType
    runtime._callback_handler_type = NemoRelayCallbackHandler
    request_id = "018f47a4-3af7-7d94-8e61-9f0f89b5d312"

    outcome = await runtime._invoke_with_telemetry(
        "hello",
        make_runtime_context(request_id, "invocation-1"),
        None,
    )

    assert outcome.error is None
    assert outcome.telemetry_error is None
    assert recording_scope.parent_uuids == [request_id]
    assert recording_scope.metadata == [
        {
            "nemo_fabric_request_id": request_id,
            "nemo_fabric_invocation_id": "invocation-1",
            "nemo_fabric_runtime_id": "runtime-1",
        }
    ]
    assert nemo_relay.scope.get_handle().uuid == baseline.uuid


@pytest.mark.parametrize(
    ("failure", "recover"),
    [
        (LookupError("model not found"), False),
        (LookupError("model not found"), True),
        (asyncio.CancelledError(), False),
    ],
)
async def test_request_scope_reports_the_agent_outcome(
    monkeypatch, make_runtime_context, failure, recover
):
    async def rejecting_chain(agent, user_message, thread_id, callbacks):
        (handler,) = callbacks
        run_id = uuid.uuid4()
        handler.on_chain_start({}, {}, run_id=run_id, name="inner-chain")
        try:
            raise failure
        except (LookupError, asyncio.CancelledError) as exc:
            handler.on_chain_error(exc, run_id=run_id)
            if not recover:
                raise
        return {"messages": []}, [], []

    monkeypatch.setattr(adapter, "invoke_compiled_agent", rejecting_chain)
    runtime = adapter.DeepAgentsRuntime()
    runtime._relay_plugin = _NoopPlugin()
    runtime._relay_scope = nemo_relay.scope
    runtime._relay_scope_type = nemo_relay.ScopeType
    runtime._callback_handler_type = NemoRelayCallbackHandler
    ends = {}

    def record(event):
        if event.scope_category == "end":
            ends[event.name] = event.metadata

    nemo_relay.subscribers.register("fabric-request-status", record)
    try:
        turn = runtime._invoke_with_telemetry(
            "hello", make_runtime_context("request-1", "invocation-1"), None
        )
        if isinstance(failure, asyncio.CancelledError):
            with pytest.raises(asyncio.CancelledError):
                await turn
        else:
            outcome = await turn
            assert outcome.telemetry_error is None
            assert outcome.error == (
                None if recover else "LookupError: model not found"
            )
        await nemo_relay.subscribers.flush_async()
    finally:
        nemo_relay.subscribers.deregister("fabric-request-status")

    assert ends["inner-chain"]["otel.status_code"] == "ERROR"
    root = ends["deepagents-request"]
    if recover:
        assert root["otel.status_code"] == "OK"
        assert "exception.type" not in root
    else:
        assert root["otel.status_code"] == "ERROR"
        assert root["exception.type"] == type(failure).__name__
        assert root["otel.status_description"] == (str(failure) or "cancelled")


async def test_overlapping_turns_stay_telemetry_clean(
    monkeypatch, make_runtime_context
):
    """Two ordered turns end to end: real scope, real callback, real stack."""

    async def fake_invoke(agent, user_message, thread_id, callbacks=None):
        if callbacks:
            await _overlapping_chain_runs(callbacks[0])
        return {"messages": []}, [], []

    monkeypatch.setattr(adapter, "invoke_compiled_agent", fake_invoke)
    recording_scope = _RecordingScope()
    runtime = adapter.DeepAgentsRuntime()
    runtime._agent = object()
    runtime._relay_plugin = _NoopPlugin()
    runtime._relay_plugin_config = {}
    runtime._relay_scope = recording_scope
    runtime._relay_scope_type = nemo_relay.ScopeType
    runtime._callback_handler_type = NemoRelayCallbackHandler

    first = await runtime._invoke_with_telemetry(
        "hello", make_runtime_context("request-1", "invocation-1"), None
    )
    second = await runtime._invoke_with_telemetry(
        "hello again", make_runtime_context("request-2", "invocation-2"), None
    )

    assert (first.error, first.telemetry_error) == (None, None)
    assert (second.error, second.telemetry_error) == (None, None)
    assert runtime._telemetry_quarantine is None
    assert recording_scope.opened == ["deepagents-request", "deepagents-request"]
