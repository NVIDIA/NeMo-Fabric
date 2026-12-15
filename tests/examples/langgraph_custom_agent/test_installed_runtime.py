# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the installed example from an independent workspace."""

import os
from pathlib import Path
import subprocess

import pytest

from examples.langgraph_custom_agent.consumer.config import public_config
from nemo_fabric import EnvironmentConfig, Fabric


@pytest.mark.parametrize("editable", [False, True])
async def test_installed_example_runs_from_workspace(
    tmp_path,
    python_adapter_environment,
    api_server,
    editable,
):
    example = Path(__file__).resolve().parents[3] / "examples/langgraph_custom_agent"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    shadow = workspace / "nemo_fabric_example_langgraph"
    shadow.mkdir()
    marker = "workspace shadow was imported"
    (shadow / "__init__.py").write_text(f"raise RuntimeError({marker!r})\n")
    support = tmp_path / "adapter-support"
    support.mkdir()
    python = python_adapter_environment(support)
    command = [
        "uv",
        "pip",
        "install",
        "--python",
        str(python),
        "--no-deps",
    ]
    if editable:
        command.append("--editable")
    subprocess.run([*command, str(example)], check=True, capture_output=True, text=True)
    unisolated = subprocess.run(
        [str(python), "-c", "import nemo_fabric_example_langgraph"],
        cwd=workspace,
        capture_output=True,
        text=True,
    )
    assert unisolated.returncode != 0
    assert marker in unisolated.stderr
    descriptor_directory = subprocess.check_output(
        [
            str(python),
            "-I",
            "-c",
            "from nemo_fabric_example_langgraph.consumer.config import DESCRIPTOR_DIRECTORY; print(DESCRIPTOR_DIRECTORY)",
        ],
        cwd=workspace,
        text=True,
    ).strip()
    os.environ["ADAPTER_PYTHON"] = str(python)
    config = public_config(model="fixture-model")
    config.discovery.local_paths = [Path(descriptor_directory)]
    config.models["default"].base_url = f"{api_server}/v1"
    config.models["default"].api_key_env = "FABRIC_LANGGRAPH_TEST_KEY"
    config.environment = EnvironmentConfig(
        provider="local",
        workspace=str(workspace),
        env={"FABRIC_LANGGRAPH_TEST_KEY": "test-only-local-model"},
    )
    config.runtime.artifacts = str(tmp_path / "artifacts")
    async with await Fabric().start_runtime(config, base_dir=workspace) as runtime:
        first = await runtime.invoke(input="Team lunch is at noon.")
        second = await runtime.invoke(input="The meeting starts at one.")
    assert first.status == second.status == "succeeded"
    assert first.output["classification"] == "benign"
    assert second.output["previous_classification"] == "benign"
