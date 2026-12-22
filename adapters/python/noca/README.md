<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NOCA Adapter for NVIDIA NeMo Fabric

The experimental `nvidia.fabric.noca` adapter runs the standalone NVIDIA-Labs Open Computer Agent (NOCA) against one existing desktop. NOCA plans, runs and assesses the task. You supply the desktop services, an isolated environment for the agent, and one OpenAI Chat Completions endpoint with tool calling.

## Installation

Install `nemo-fabric[noca]` in the Fabric environment. Install the [NOCA agent](https://github.com/NVIDIA/NOCA/blob/1bcba6019da8d70424b801c494d4e33d4993fc68/agent/README.md) separately. This adapter was tested with `noca-agent` 0.1.0 at that revision on Linux. The adapter requires Python 3.11 or later. The agent requires Python 3.12 or later.

```bash
pip install 'nemo-fabric[noca]'
uv tool install 'git+https://github.com/NVIDIA/NOCA.git@1bcba6019da8d70424b801c494d4e33d4993fc68#subdirectory=agent'
noca-agent --help
```

Activate your Fabric environment and set `export ADAPTER_PYTHON="$(command -v python)"` on POSIX systems so the adapter uses that environment. Ensure the adapter process can find `noca-agent` on `PATH`. For a separate adapter interpreter, install `nemo-fabric-adapters-noca` there and set `ADAPTER_PYTHON` to that interpreter. Startup runs `noca-agent config --check` offline.

## Run a Task

Set `MODEL_API_KEY` and `DESKTOP_TOKEN` in the adapter environment. Replace the model, endpoint and desktop host below. Use an isolated test desktop. A task can expose window contents to the model and request actions on your desktop.

```python
import asyncio

from nemo_fabric import Fabric, FabricConfig

config = FabricConfig.from_mapping({
    "metadata": {"name": "desktop"},
    "harness": {
        "adapter_id": "nvidia.fabric.noca",
        "resolution": "preinstalled",
        "settings": {
            "base_host": "desktop.example.com",
            "auth_token_env": "DESKTOP_TOKEN",
        },
    },
    "models": {
        "default": {
            "provider": "openai",
            "model": "your-model",
            "base_url": "https://model.example.com/v1",
            "api_key_env": "MODEL_API_KEY",
        }
    },
    "environment": {"provider": "local", "workspace": "."},
    "runtime": {"artifacts": "./artifacts", "keep_state": True},
})


async def main():
    runtime = await Fabric().start_runtime(config)
    try:
        result = await runtime.invoke(
            input="Use accessibility windows to report the focused window title."
        )
        if result.error:
            print(result.error.code, result.error.message)
            return
        print(result.output["task_id"], result.output["status"])
        if result.output["status"] == "awaiting_input":
            print(result.output["requests"])
        elif result.output["status"] == "succeeded":
            print(result.output["final"])
    finally:
        await runtime.stop()


asyncio.run(main())
```

A string starts a new sequential task with a generated ID. Use an explicit task ID when you need to inspect the task after a client disconnect. Each invocation accepts one JSON object from the table below as `input`. IDs must start with a letter or digit and contain at most 128 ASCII letters, digits, dots, underscores or hyphens.

| Operation | Input |
| --- | --- |
| Start | `{"command":"run","task_id":"check","query":"Identify the focused window."}` |
| Inspect | `{"command":"status","task_id":"check"}` |
| Reject a pending action | `{"command":"respond","task_id":"check","request_id":"request-id","decision":"deny"}` |
| Answer a question | `{"command":"respond","task_id":"check","request_id":"request-id","answer":"Use the scratch desktop."}` |
| Continue after responding | `{"command":"resume","task_id":"check"}` |
| Retrieve the assessment and available observations | `{"command":"result","task_id":"check"}` |
| Cancel a pending task | `{"command":"stop","task_id":"check"}` |

Fabric reports the outcome of the invocation. Check `output.status` for the underlying task. When NOCA reports `awaiting_input`, read each request's `id` and `payload`. Review the exact tool and arguments under `payload.approvals` before deciding whether to send `approve` or `deny`. For a question, supply an `answer` instead. Respond to all pending requests, then invoke `resume` explicitly. The adapter never passes `--approve-tools`.

A stopped task reports Fabric `cancelled` and NOCA `stopped`. Fabric orders invocations, so a second invocation cannot interrupt an active call. During an active call, use the [native NOCA controls](https://github.com/NVIDIA/NOCA/blob/1bcba6019da8d70424b801c494d4e33d4993fc68/agent/docs/configuration.md) with the same state directory and service configuration if necessary. After a timeout, check status with the same task ID. A decision or stop may have taken effect before the status check timed out. A timeout cannot reverse an action already sent. If resume reports `noca_recovery_required`, inspect the retained NOCA state before deciding whether to start another task.

## Settings and State

- The [descriptor](noca.fabric-adapter.json) lists the supported fields. One named model supplies every NOCA role. Use an HTTP or HTTPS base URL without credentials, query parameters or a fragment. NOCA completes validation at startup. Omit `api_key_env` for anonymous inference. Use `max_tokens` for the model output limit and `temperature` for sampling.
- Set `base_host` without a scheme, port or path. NOCA connects over HTTPS. The defaults for `computer_use_port`, `browser_port` and `terminal_use_port` are 8000, 8001 and 8002. Use `ca_file` for a private service CA and `model_ca_file` for a private inference CA. Prefer absolute paths for both CA bundles. NOCA resolves relative paths from the adapter workspace. The adapter passes credentials by environment variable. Supply variable names in the configuration.
- Limit network access and service permissions to the intended desktop operations. NOCA can also request local commands and file access. Local command and file tools have not been qualified under OpenShell. The adapter exposes no Fabric tool filter. Use a separate environment and state directory per trust boundary.
- By default, the private task directory is temporary. Stopping the Fabric runtime removes it. `Fabric.run` stops its runtime after one invocation. For cross-runtime access, set `runtime.keep_state` with a retained artifact directory. Reopen the same configuration and use a task ID. The task store is under `<artifact root>/.fabric/state/nvidia.fabric.noca/<agent name>/noca`. NOCA also needs writable temporary storage under `/tmp` for local task tools.
- Treat task state, prompts, responses and screenshot artifacts as sensitive. When Fabric supplies an artifact root, the adapter copies referenced observation files from the task's artifact directory and returns relative artifact references.

## Verify the CLI Integration

From a Fabric development checkout, set `FABRIC_NOCA_TEST_COMMAND` to the absolute path of the installed `noca-agent` executable in its POSIX virtual environment. Run `uv run --no-sync pytest tests/adapters/test_noca.py -k native`.
These tests use the Python interpreter next to the CLI to create temporary task state. They exercise pending input, cancellation and recovery without a model or desktop.
