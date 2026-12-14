# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in live native MCP, policy and lifecycle checks inside OpenShell.

Run with tests/e2e/openshell-freehand-workload.sh through the shared launcher.
Requires an existing unauthenticated Chat Completions model endpoint.
"""

import asyncio
from contextlib import AsyncExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from uuid import uuid4

import pytest
from nemo_fabric import (
    DiscoveryConfig,
    EnvironmentConfig,
    Fabric,
    FabricConfig,
    FabricRuntimeError,
    HarnessConfig,
    McpConfig,
    McpServerConfig,
    ModelConfig,
    MetadataConfig,
    RuntimeConfig,
)

from examples.code_review_agent.openshell_freehand_policy import model_policy

ROOT = Path(__file__).resolve().parents[2]
GATEWAY = os.environ.get("OPENSHELL_FREEHAND_GATEWAY")
IMAGE = os.environ.get("OPENSHELL_FREEHAND_IMAGE")
pytestmark = pytest.mark.skipif(
    not GATEWAY or not IMAGE, reason="live Freehand OpenShell qualification is opt-in"
)
FIXTURE = "/opt/fabric/freehand_qualification.py"
COMMAND = ["/opt/fabric/bin/python", FIXTURE, "serve"]


def sandbox_json(name, expression):
    completed = subprocess.run(
        [
            os.environ["OPENSHELL_FREEHAND_CLI"],
            "--gateway-endpoint",
            GATEWAY,
            "--workspace",
            "default",
            "sandbox",
            "exec",
            "--name",
            name,
            "--no-login-shell",
            "--no-tty",
            "--timeout",
            "15",
            "--",
            "/opt/fabric/bin/python",
            "-c",
            expression,
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=25,
    )
    return json.loads(completed.stdout)


async def test_live_native_mcp_policy_context_and_teardown(tmp_path):
    nonce = uuid4().hex
    name = os.environ.get("OPENSHELL_FREEHAND_SANDBOX_NAME") or "fh-qual-" + nonce[:8]
    results = Path(os.environ["OPENSHELL_FREEHAND_RESULTS"])
    results.mkdir(parents=True, exist_ok=True)
    report = {"nonce": nonce, "sandbox_name": name, "runs": []}
    policy = model_policy(os.environ["OPENSHELL_CODE_REVIEW_BASE_URL"])
    policy["network_policies"]["mcp"] = {
        "name": "sandbox-local-mcp",
        "endpoints": [
            {
                "host": "127.0.0.1",
                "port": 8743,
                "protocol": "rest",
                "access": "read-write",
                "enforcement": "enforce",
                "allowed_ips": ["127.0.0.1"],
            }
        ],
        "binaries": [{"path": "/**"}],
    }
    config = FabricConfig(
        metadata=MetadataConfig(name="freehand-openshell-qualification"),
        harness=HarnessConfig(
            adapter_id="nvidia.fabric.freehand",
            resolution="preinstalled",
            settings={"bash_timeout_s": 1, "capture_native_artifacts": True},
        ),
        discovery=DiscoveryConfig(
            local_paths=[ROOT / "adapters/python/freehand/freehand.fabric-adapter.json"]
        ),
        models={
            "default": ModelConfig(
                provider="openai-chat",
                model=os.environ["OPENSHELL_CODE_REVIEW_MODEL"],
                base_url=os.environ["OPENSHELL_CODE_REVIEW_BASE_URL"],
                settings={"auth": "none"},
                max_tokens=4096,
            )
        },
        runtime=RuntimeConfig(
            timeout_seconds=None, max_turns=12, artifacts=results / "artifacts"
        ),
        mcp=McpConfig(
            servers={
                "stdio": McpServerConfig(
                    transport="stdio",
                    url="/opt/fabric/bin/python",
                    args=[FIXTURE, "stdio"],
                ),
                "localhttp": McpServerConfig(
                    transport="streamable-http",
                    url="http://127.0.0.1:8743/mcp",
                    custom_headers={"Authorization": "Bearer ${FREEHAND_MCP_TOKEN}"},
                ),
            }
        ),
        environment=EnvironmentConfig(
            provider="openshell",
            ownership="fabric_owned",
            control_location="in_env_control",
            workspace="/sandbox/code-review/repos/my-service",
            artifacts="/sandbox/artifacts",
            env={"FREEHAND_MCP_TOKEN": "nonsecret-fixture-" + nonce},
            connection={"gateway": GATEWAY, "workspace": "default"},
            settings={
                "image": IMAGE,
                "command": COMMAND,
                "sandbox_name": name,
                "policy_yaml": json.dumps(policy),
                "task_discovery_paths": ["/opt/fabric/adapters/python/freehand"],
            },
        ),
    )
    fabric = Fabric()
    try:
        async with AsyncExitStack() as cleanup:
            environment = await fabric.prepare_environment(config)
            cleanup.push_async_callback(fabric.release_environment, environment)
            state_file = os.environ.get("OPENSHELL_FABRIC_SANDBOX_STATE_FILE")
            if state_file:
                Path(state_file).write_text(
                    json.dumps(
                        {"name": name, "id": environment.connection["sandbox_id"]}
                    )
                    + "\n"
                )
            report["environment"] = environment.to_mapping()
            model_url = (
                os.environ["OPENSHELL_CODE_REVIEW_BASE_URL"].rstrip("/") + "/models"
            )
            curl = await asyncio.to_thread(
                sandbox_json,
                name,
                "import json,subprocess; "
                "p=subprocess.run(['curl','--noproxy','*','--connect-timeout','3',"
                f"'--max-time','5','--silent','--show-error','--fail',{model_url!r}],"
                "capture_output=True,text=True); "
                "print(json.dumps({'returncode':p.returncode}))",
            )
            report["model_curl_probe"] = curl
            assert curl["returncode"] != 0, "curl bypassed the model interpreter policy"
            first = await fabric.start_runtime_in(config, environment)
            cleanup.push_async_callback(first.stop)
            answer = await first.invoke(
                input=(
                    f"Call echo on BOTH configured MCP servers stdio and localhttp with text {nonce}. "
                    f"Then execute `/opt/fabric/bin/python {FIXTURE} probe` using bash with timeout_s=10 "
                    "(the probe deliberately waits two seconds). Do not recreate or modify the probe. "
                    "Remember the echoed text for the next turn and report the diagnostic results."
                )
            )
            report["runs"].append(answer.to_mapping())
            assert answer.status == "succeeded", answer.to_mapping()
            observation = await asyncio.to_thread(
                sandbox_json,
                name,
                "import json,pathlib; print(json.dumps({'calls':[json.loads(x) for x in pathlib.Path('/sandbox/mcp-calls.jsonl').read_text().splitlines()],"
                "'probe':json.loads(pathlib.Path('/sandbox/freehand-probe.json').read_text())}))",
            )
            report["observation"] = observation
            assert {
                row["transport"] for row in observation["calls"] if row["text"] == nonce
            } == {"stdio", "http"}
            http = next(
                row for row in observation["calls"] if row["transport"] == "http"
            )
            assert http["authorization"] == "Bearer nonsecret-fixture-" + nonce
            probe = observation["probe"]
            for key in ("denied_read", "denied_write", "denied_network"):
                assert probe[key]["denied"] and probe[key]["errno"] in (1, 13), probe
            assert probe["wait_seconds"] >= 2
            source = ROOT / "examples/code_review_agent/repos/my-service/calculator.py"
            assert (
                probe["source_sha256"]
                == hashlib.sha256(source.read_bytes()).hexdigest()
            )
            warm = await first.invoke(
                input="What exact text did both MCP servers echo in the previous turn?"
            )
            report["runs"].append(warm.to_mapping())
            assert warm.status == "succeeded" and nonce in warm.output["response"]
            finite = config.model_copy(deep=True)
            finite.runtime.timeout_seconds = 120
            second = await fabric.start_runtime_in(finite, environment)
            cleanup.push_async_callback(second.stop)
            fresh = await second.invoke(
                input="What text did MCP servers echo in this conversation? Do not call tools; say unknown if no such turn exists."
            )
            report["runs"].append(fresh.to_mapping())
            assert fresh.status == "succeeded" and nonce not in fresh.output["response"]
            await first.stop()

            # Buffered host invocations reject busy stop; cancellation is deferred.
            pending = asyncio.create_task(
                second.invoke(
                    input=(
                        "Run this bash command with timeout_s=110: "
                        "`printf started > /sandbox/freehand-active; "
                        "while [ ! -f /sandbox/freehand-release ]; do sleep 0.1; done`. "
                        "Wait for it to finish; do not create the release file."
                    )
                )
            )
            try:
                deadline = time.monotonic() + 90
                while time.monotonic() < deadline:
                    ready = await asyncio.to_thread(
                        sandbox_json,
                        name,
                        "import json,pathlib; print(json.dumps(pathlib.Path('/sandbox/freehand-active').exists()))",
                    )
                    if ready:
                        break
                    if pending.done():
                        pytest.fail(
                            f"Invocation ended before the active command: {pending.result()}"
                        )
                    await asyncio.sleep(1)
                else:
                    pytest.fail(
                        "The live model did not start the requested long command"
                    )
                with pytest.raises(FabricRuntimeError) as busy:
                    await second.stop()
                assert busy.value.code == "runtime_busy", str(busy.value)
                report["busy_stop"] = busy.value.code
            finally:
                try:
                    await asyncio.to_thread(
                        sandbox_json,
                        name,
                        "import pathlib; pathlib.Path('/sandbox/freehand-release').touch(); print('true')",
                    )
                finally:
                    await asyncio.gather(pending, return_exceptions=True)
                    await second.stop()
            completed = pending.result()
            report["runs"].append(completed.to_mapping())
            assert completed.status == "succeeded", completed.to_mapping()

            bounded = config.model_copy(deep=True)
            bounded.runtime.timeout_seconds = 0.25
            last = await fabric.start_runtime_in(bounded, environment)
            cleanup.push_async_callback(last.stop)
            timed = await last.invoke(input="Run sleep 10 with bash before replying.")
            report["runs"].append(timed.to_mapping())
            assert timed.status == "failed" and timed.error.code == "timeout", (
                timed.to_mapping()
            )
        report["cleanup"] = "released"
        report["status"] = "succeeded"
    except BaseException as error:
        report["failure"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        (results / "native-qualification.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
