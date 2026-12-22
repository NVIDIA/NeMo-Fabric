# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the packaged NOCA adapter through Fabric without a real desktop."""

import os
import shutil
from pathlib import Path

import pytest
from nemo_fabric import (
    Fabric,
    FabricConfig,
    FabricConfigError,
    FabricRuntimeError,
    inspect_adapter,
)
from nemo_fabric_adapter_catalog import get_adapter_descriptor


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
    if os.name != "posix":
        pytest.skip("The NOCA process fixture uses an executable POSIX script")
    # Each command runs in a separate process, like the standalone CLI.
    binary = tmp_path / "noca-agent"
    shutil.copyfile(Path(__file__).parents[1] / "fixtures" / "noca_agent.py", binary)
    binary.chmod(0o700)
    os.environ.update(
        PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        MODEL_KEY="model-fixture",
        DESKTOP_TOKEN="desktop-fixture",
        NOCA_AGENT_CONFIG="/wrong",
    )
    return binary


def test_minimal_configuration_plans_without_the_cli_or_credentials(config, tmp_path):
    config["harness"]["settings"] = {"base_host": "desktop.test"}
    config["models"]["default"] = {
        "provider": "openai",
        "model": "test-model",
        "base_url": "https://inference.local/v1",
    }
    cfg = FabricConfig.from_mapping(config)
    plan = Fabric().plan(cfg, base_dir=tmp_path)
    descriptor = get_adapter_descriptor("nvidia.fabric.noca")
    assert not inspect_adapter(cfg, descriptor).issues
    assert not plan.capabilities.cancellation
    assert descriptor["capabilities"] == {
        "cancellation": False,
        "service": False,
        "updates": False,
        "session_resume": False,
        "streaming": False,
    }


@pytest.mark.usefixtures("agent")
async def test_packaged_adapter_preserves_the_approval_boundary(config, tmp_path):
    fabric = Fabric()
    cfg = FabricConfig.from_mapping(config)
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


@pytest.mark.parametrize(
    "url",
    [
        "https://inference.test/v1?version=1",
        "https://inference.test/v1#fragment",
        "https://user@inference.test/v1",
        "http:///v1",
        "https://inference.test:wrong/v1",
        "https://bad host/v1",
    ],
)
def test_rejects_unsupported_model_urls_before_startup(config, tmp_path, url):
    config["models"]["default"]["base_url"] = url
    cfg = FabricConfig.from_mapping(config)
    assert inspect_adapter(cfg, get_adapter_descriptor("nvidia.fabric.noca")).issues
    with pytest.raises(FabricConfigError):
        Fabric().plan(cfg, base_dir=tmp_path)


@pytest.mark.parametrize("invalid", ["settings", "model", "many", "approval"])
def test_planning_rejects_unsupported_config(config, tmp_path, invalid):
    if invalid == "settings":
        del config["harness"]["settings"]
    if invalid == "model":
        del config["models"]["default"]["base_url"]
    if invalid == "many":
        config["models"]["extra"] = config["models"]["default"].copy()
    if invalid == "approval":
        config["harness"]["settings"]["approve_tools"] = True
    assert inspect_adapter(
        FabricConfig.from_mapping(config), get_adapter_descriptor("nvidia.fabric.noca")
    ).issues
    with pytest.raises(FabricConfigError):
        Fabric().plan(FabricConfig.from_mapping(config), base_dir=tmp_path)


@pytest.mark.usefixtures("agent")
async def test_retained_tasks_can_be_denied_inspected_and_stopped_across_restarts(
    config, tmp_path
):
    config["runtime"] = {"keep_state": True, "artifacts": str(tmp_path / "artifacts")}
    cfg = FabricConfig.from_mapping(config)
    fabric = Fabric()

    async def send(command, **fields):
        return await fabric.run(
            cfg,
            input={"command": command, "task_id": "trial", **fields},
            base_dir=tmp_path,
        )

    await send("run", query="Click")
    await send("respond", request_id="q1", decision="deny")
    reply = await send("resume")
    assert reply.output["requests"][0]["payload"]["question"] == "Another window?"
    cancelled = await send("stop")
    assert cancelled.status == "cancelled"
    assert (await send("status")).output["status"] == "stopped"


@pytest.mark.usefixtures("agent")
async def test_ephemeral_state_is_private_and_cli_diagnostics_do_not_escape(
    config, tmp_path
):
    cfg = FabricConfig.from_mapping(config)
    fabric = Fabric()
    await fabric.run(
        cfg,
        input={"command": "run", "task_id": "trial", "query": "Click"},
        base_dir=tmp_path,
    )
    result = await fabric.run(
        cfg, input={"command": "result", "task_id": "trial"}, base_dir=tmp_path
    )
    assert result.status == "failed"
    assert result.error.code == "noca_task_not_found"
    assert "desktop-fixture" not in str(result.to_mapping())


@pytest.mark.usefixtures("agent")
async def test_answer_is_data_and_only_task_observations_are_copied(config, tmp_path):
    # Exercise the symlinked temporary directory used by macOS.
    (tmp_path / "temp").mkdir()
    temp_alias = tmp_path / "temp-alias"
    temp_alias.symlink_to(tmp_path / "temp", target_is_directory=True)
    os.environ["TMPDIR"] = str(temp_alias)
    output = tmp_path / "artifacts"
    config["runtime"] = {"artifacts": str(output)}
    runtime = await Fabric().start_runtime(
        FabricConfig.from_mapping(config), base_dir=tmp_path
    )
    try:
        first = await runtime.invoke(input="Click")
        task = first.output["task_id"]
        await runtime.invoke(
            input={
                "command": "respond",
                "task_id": task,
                "request_id": "q1",
                "decision": "deny",
            }
        )
        await runtime.invoke(input={"command": "resume", "task_id": task})
        await runtime.invoke(
            input={
                "command": "respond",
                "task_id": task,
                "request_id": "q1",
                "answer": "--approve-tools",
            }
        )
        result = await runtime.invoke(input={"command": "resume", "task_id": task})
        assert result.output["status"] == "succeeded"
        observations = [
            artifact
            for artifact in result.artifacts.artifacts
            if artifact.kind == "observation"
        ]
        assert len(observations) == 1
        assert observations[0].name == "window.png"
    finally:
        await runtime.stop()


@pytest.mark.usefixtures("agent")
async def test_missing_credential_identifies_field_without_leaking_other_credentials(
    config, tmp_path
):
    del os.environ["DESKTOP_TOKEN"]
    with pytest.raises(FabricRuntimeError) as failure:
        await Fabric().run(
            FabricConfig.from_mapping(config), input="Observe", base_dir=tmp_path
        )
    assert "auth_token_env" in str(failure.value)
    assert "model-fixture" not in str(failure.value)


@pytest.mark.usefixtures("agent")
@pytest.mark.parametrize(
    "command",
    [
        {"command": "run", "task_id": "../other", "query": "Click"},
        {"command": "run", "task_id": "check", "query": "Click", "approve_tools": True},
        {
            "command": "respond",
            "task_id": "check",
            "request_id": "q1",
            "answer": "Yes",
            "decision": "approve",
        },
    ],
)
async def test_rejects_invalid_commands_before_running_the_task(
    config, tmp_path, command
):
    with pytest.raises(FabricRuntimeError, match="noca_invalid_input"):
        await Fabric().run(
            FabricConfig.from_mapping(config), input=command, base_dir=tmp_path
        )
