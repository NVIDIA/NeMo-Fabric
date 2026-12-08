# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pi cold resume through the real SDK, native core, lifecycle host, and Pi store."""

import asyncio
import json
import shutil
from pathlib import Path
from uuid import uuid4

import pytest
import pytest_asyncio
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from nemo_fabric import Fabric, FabricConfig, RunRequest, SessionRef
from nemo_fabric.errors import FabricError

ROOT = Path(__file__).resolve().parents[2]
ADAPTER_ROOT = ROOT / "adapters" / "typescript" / "pi"
ENTRYPOINT = ADAPTER_ROOT / "dist" / "cli.js"
SDK_PACKAGE = ROOT / "adapters" / "typescript" / "node_modules" / "@earendil-works" / "pi-coding-agent"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not ENTRYPOINT.exists() or not SDK_PACKAGE.exists(),
    reason="build the Pi TypeScript adapter and install its development dependencies",
)


@pytest_asyncio.fixture(name="echo_model", loop_scope="function")
async def echo_model_fixture(unused_tcp_port):
    app = FastAPI()
    requests = []

    @app.post("/v1/chat/completions")
    async def complete(request: Request):
        requests.append(await request.json())
        common = {
            "id": f"resume-{len(requests)}",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-4.1-mini",
        }
        chunks = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": f"answer-{len(requests)}"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        body = [f"data: {json.dumps({**common, **chunk})}\n\n" for chunk in chunks]
        body.append("data: [DONE]\n\n")
        return StreamingResponse(iter(body), media_type="text/event-stream")

    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=unused_tcp_port,
            log_config=None,
            access_log=False,
            lifespan="off",
        )
    )
    serving = asyncio.create_task(server.serve())
    try:
        async with asyncio.timeout(5):
            while not server.started:
                await asyncio.sleep(0.01)
        yield f"http://127.0.0.1:{unused_tcp_port}/v1", requests
    finally:
        server.should_exit = True
        await asyncio.wait_for(serving, 5)


def _config(tmp_path, endpoint, name="pi-resume", keep_state=True):
    return FabricConfig.from_mapping(
        {
            "metadata": {"name": name},
            "harness": {"adapter_id": "nvidia.fabric.pi"},
            "discovery": {
                "local_paths": [str(ADAPTER_ROOT / "pi.fabric-adapter.json")]
            },
            "models": {
                "default": {
                    "provider": "openai",
                    "model": "gpt-4.1-mini",
                    "api": "openai-completions",
                    "base_url": endpoint,
                    "api_key_env": "PI_RESUME_KEY",
                }
            },
            "tools": {"enabled": []},
            "runtime": {"keep_state": keep_state, "artifacts": str(tmp_path / "artifacts")},
            "environment": {
                "provider": "local",
                "workspace": str(tmp_path),
                "env": {"PI_RESUME_KEY": "local-test-fixture"},
            },
        }
    )


def _sent(request):
    return json.dumps(request["messages"])


async def test_pi_resume_restores_selected_history_after_agent_rename(tmp_path, echo_model):
    endpoint, requests = echo_model
    config = _config(tmp_path, endpoint)
    nonce = "cedar-" + uuid4().hex
    other = "birch-" + uuid4().hex

    async with await Fabric().start_runtime(config, base_dir=tmp_path) as first:
        reference = first.session_ref
        assert isinstance(reference, SessionRef)
        assert reference.adapter_id == "nvidia.fabric.pi"
        first_id = first.runtime_id
        result = await first.invoke(input=f"Remember the codename {nonce}.")
        assert result.status == "succeeded"
        assert result.session_ref == reference
        saved = reference.to_mapping()

    async with await Fabric().start_runtime(config, base_dir=tmp_path) as second:
        assert second.session_ref != reference
        assert (await second.invoke(input=f"Remember the codename {other}.")).status == "succeeded"

    renamed = config.model_copy(deep=True)
    renamed.metadata.name = "pi-resume-renamed"
    selected = SessionRef.from_mapping(saved)
    async with await Fabric().start_runtime(renamed, base_dir=tmp_path, session_ref=selected) as resumed:
        assert resumed.runtime_id != first_id
        assert resumed.session_ref == selected
        assert resumed.recovery_warnings == ()
        result = await resumed.invoke(input="What is the codename?")
        assert result.status == "succeeded"
        assert result.session_ref == selected

    sent = _sent(requests[-1])
    assert nonce in sent
    assert other not in sent
    assert sent.count(nonce) == 1

    async with await Fabric().start_runtime(config, base_dir=tmp_path) as fresh:
        assert fresh.session_ref not in (reference, None)
        await fresh.invoke(input="Hello.")
    assert nonce not in _sent(requests[-1])


async def test_pi_resume_reopens_an_empty_conversation(tmp_path, echo_model):
    endpoint, requests = echo_model
    config = _config(tmp_path, endpoint)
    async with await Fabric().start_runtime(config, base_dir=tmp_path) as first:
        reference = first.session_ref
        assert reference is not None
    assert requests == []
    async with await Fabric().start_runtime(config, base_dir=tmp_path, session_ref=reference) as resumed:
        assert resumed.session_ref == reference
        assert (await resumed.invoke(input="First prompt.")).status == "succeeded"


async def test_pi_without_keep_state_returns_no_reference(tmp_path, echo_model):
    endpoint, _requests = echo_model
    config = _config(tmp_path, endpoint, keep_state=False)
    async with await Fabric().start_runtime(config, base_dir=tmp_path) as runtime:
        assert runtime.session_ref is None
        result = await runtime.invoke(input="Hello.")
        assert result.status == "succeeded"
        assert result.session_ref is None


async def test_pi_resume_requires_acknowledgment_after_an_unfinished_turn(tmp_path, echo_model):
    endpoint, requests = echo_model
    config = _config(tmp_path, endpoint)
    async with await Fabric().start_runtime(config, base_dir=tmp_path) as first:
        reference = first.session_ref
        assert (await first.invoke(input="Prepare the invoice.")).status == "succeeded"

    # Simulate a host killed after the model requested a tool and before its result.
    state = tmp_path / "artifacts" / ".fabric" / "state" / "nvidia.fabric.pi"
    [session_file] = state.glob("*/pi-sessions/*.jsonl")
    entries = [json.loads(line) for line in session_file.read_text().splitlines()][1:]
    leaf = entries[-1]["id"]
    now = "2026-12-01T00:00:00.000Z"
    with session_file.open("a") as stream:
        for record in (
            {"type": "message", "id": "crash001", "parentId": leaf, "timestamp": now,
             "message": {"role": "user", "content": [{"type": "text", "text": "Send the invoice."}], "timestamp": 0}},
            {"type": "message", "id": "crash002", "parentId": "crash001", "timestamp": now,
             "message": {"role": "assistant", "stopReason": "toolUse", "api": "openai-completions",
                         "provider": "openai", "model": "gpt-4.1-mini", "timestamp": 0,
                         "content": [{"type": "toolCall", "id": "call-1", "name": "bash", "arguments": {}}]}},
        ):
            stream.write(json.dumps(record) + "\n")
    turns = session_file.parent.parent / ".fabric-turns" / f"{reference.session_id}.json"
    turns.write_text(json.dumps({
        "format": "nemo-fabric.pi-turn/v1", "session_id": reference.session_id, "state": "running",
        "leaf_id": leaf, "entry_count": len(entries),
    }))

    before = len(requests)
    async with await Fabric().start_runtime(config, base_dir=tmp_path, session_ref=reference) as resumed:
        [warning] = resumed.recovery_warnings
        assert warning.code == "session_recovery_required"
        denied = await resumed.invoke(input="Continue.")
        assert denied.status == "failed"
        assert denied.error.code == "session_recovery_required"
        assert len(requests) == before
        allowed = await resumed.invoke(
            request=RunRequest(input="Continue with the reviewed state.", acknowledge_recovery=True)
        )
        assert allowed.status == "succeeded"
        assert len(requests) == before + 1


async def test_pi_resume_fails_explicitly_for_truncated_history(tmp_path, echo_model):
    endpoint, _requests = echo_model
    config = _config(tmp_path, endpoint)
    async with await Fabric().start_runtime(config, base_dir=tmp_path) as first:
        reference = first.session_ref
        await first.invoke(input="Remember Cedar.")
    [session_file] = (tmp_path / "artifacts").glob(".fabric/state/nvidia.fabric.pi/*/pi-sessions/*.jsonl")
    original = session_file.read_bytes()[:-1]
    session_file.write_bytes(original)
    with pytest.raises(FabricError) as failure:
        await Fabric().start_runtime(config, base_dir=tmp_path, session_ref=reference)
    assert "session_incompatible" in str(failure.value)
    assert session_file.read_bytes() == original
