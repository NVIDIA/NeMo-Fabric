# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the packaged NOCA adapter through Fabric without a real desktop."""

import os
from pathlib import Path

import pytest
from nemo_fabric import Fabric, FabricConfig, FabricConfigError


@pytest.fixture(name="config")
def config_fixture(tmp_path):
    return {
        "metadata": {"name": "desktop"},
        "harness": {
            "adapter_id": "nvidia.fabric.noca",
            "resolution": "preinstalled",
            "settings": {
                "base_host": "desktop.test",
                "computer_use_port": 9000,
                "auth_token_env": "DESKTOP_TOKEN",
            },
        },
        "models": {
            "default": {
                "provider": "openai",
                "model": "test-model",
                "base_url": "https://inference.local/v1",
                "api_key_env": "MODEL_KEY",
                "max_tokens": 512,
                "temperature": 0,
            }
        },
        "environment": {"provider": "local", "workspace": str(tmp_path)},
    }


@pytest.fixture(name="agent")
def agent_fixture(tmp_path):
    # Each command runs in a separate process, like the standalone CLI.
    binary = tmp_path / "noca-agent"
    binary.write_text("""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

_, _, directory, cmd, *args = sys.argv
env = os.environ
assert env["NOCA_AGENT_MODELS__DEFAULT__MODEL"] == "test-model"
assert env["NOCA_AGENT_MODELS__DEFAULT__MAX_OUTPUT_TOKENS"] == "512"
assert float(env["NOCA_AGENT_MODELS__DEFAULT__TEMPERATURE"]) == 0
assert env["NOCA_AGENT_MODELS__DEFAULT__API_KEY"] == "model-fixture"
assert env["NOCA_AGENT_SERVICES__AUTH_TOKEN"] == "desktop-fixture"
assert env["NOCA_AGENT_SERVICES__COMPUTER_USE_PORT"] == "9000"
assert "NOCA_AGENT_CONFIG" not in env and "--approve-tools" not in args
if cmd == "config":
    assert args == ["--check"]
    task, data = None, {}
else:
    task = args[args.index("--task-id")+1]
    path = Path(directory) / task
    if cmd == "run":
        assert "--mode" in args and "sequential" in args
        path.write_text("pending")
    if not path.exists():
        print(json.dumps({"command":cmd,"task_id":task,"ok":False,"error":{"code":"task_not_found","message":"desktop-fixture"}}))
        sys.exit(4)
    if cmd == "respond":
        assert "--request-id" in args and "q1" in args
        path.write_text(args[args.index("--decision")+1])
    if cmd == "stop":
        path.write_text("stopped")
    if cmd == "resume" and path.read_text()=="approve":
        path.write_text("succeeded")
    state = path.read_text()
    data = {"status":state if state in ("succeeded","stopped") else "awaiting_input",
            "steps":[], "final":{"conclusion":"done"} if state=="succeeded" else None,
            "requests":[{"id":"q1","status":"pending","payload":{"approvals":["click"]}}] if state=="pending" else []}
    if cmd=="respond":
        data = {"id":"q1","status":"answered"}
    if cmd=="stop":
        data = {"status":"applied","task_status":"stopped"}
print(json.dumps({"command":cmd,"task_id":task,"ok":True,"data":data}))
""")
    binary.chmod(0o700)
    os.environ.update(
        PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        MODEL_KEY="model-fixture",
        DESKTOP_TOKEN="desktop-fixture",
        NOCA_AGENT_CONFIG="/wrong",
    )
    return binary


@pytest.mark.usefixtures("agent")
async def test_packaged_adapter_preserves_the_approval_boundary(config, tmp_path):
    fabric = Fabric()
    cfg = FabricConfig.from_mapping(config)
    plan = fabric.plan(cfg, base_dir=tmp_path)
    assert not plan.capabilities.cancellation
    assert (await fabric.doctor(cfg, base_dir=tmp_path)).status == "pass"
    runtime = await fabric.start_runtime(cfg, base_dir=tmp_path)
    try:
        pending = await runtime.invoke(input="Select the window")
        assert pending.output["status"] == "awaiting_input"
        task = pending.output["task_id"]
        request = pending.output["requests"][0]
        assert request["payload"]["approvals"] == ["click"]
        answered = await runtime.invoke(
            input={
                "command": "respond",
                "task_id": task,
                "request_id": request["id"],
                "decision": "approve",
            }
        )
        assert answered.output["status"] == "awaiting_input"
        done = await runtime.invoke(input={"command": "resume", "task_id": task})
        assert done.output["status"] == "succeeded"
        assert done.output["final"]["conclusion"] == "done"
    finally:
        await runtime.stop()


@pytest.mark.parametrize("invalid", ["settings", "model", "many", "approval"])
def test_planning_rejects_unsupported_config(config, tmp_path, invalid):
    if invalid == "settings":
        del config["harness"]["settings"]["base_host"]
    if invalid == "model":
        del config["models"]["default"]["base_url"]
    if invalid == "many":
        config["models"]["extra"] = config["models"]["default"].copy()
    if invalid == "approval":
        config["harness"]["settings"]["approve_tools"] = True
    with pytest.raises(FabricConfigError):
        Fabric().plan(FabricConfig.from_mapping(config), base_dir=tmp_path)
