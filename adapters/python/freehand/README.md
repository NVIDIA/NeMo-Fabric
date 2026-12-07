<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Freehand Adapter for NVIDIA NeMo Fabric

Run Microsoft Freehand 0.1.2 through the buffered NeMo Fabric lifecycle. One runtime owns one temporary native session and retains its conversation across ordered invocations.

## Installation

Install the runtime, adapter, and pinned harness together:

```bash
pip install 'nemo-fabric[freehand]'
```

For a separate adapter environment, install `nemo-fabric-adapters-freehand[harness]` and set `ADAPTER_PYTHON` to its interpreter. The bare adapter package installs the descriptor and lifecycle support without Freehand; `harness` and `full` both add `freehand-ai==0.1.2`.

Freehand requires POSIX bash on Linux or macOS. Use WSL for Windows execution.

## Start, Invoke, and Stop

Set `MODEL_API_KEY` in the adapter environment, then run the following Python example from the repository root or an installed SDK environment:

```python
import asyncio
from nemo_fabric import (
    EnvironmentConfig, Fabric, FabricConfig, HarnessConfig,
    MetadataConfig, ModelConfig, RuntimeConfig,
)

async def main():
    config = FabricConfig(
        metadata=MetadataConfig(name="freehand"),
        harness=HarnessConfig(adapter_id="nvidia.fabric.freehand"),
        models={"default": ModelConfig(
            provider="openai-responses",
            model="gpt-5.4",
            api_key_env="MODEL_API_KEY",
        )},
        environment=EnvironmentConfig(provider="local", workspace="."),
        runtime=RuntimeConfig(max_turns=20, timeout_seconds=120),
    )
    async with await Fabric().start_runtime(config) as runtime:
        await runtime.invoke(input="Remember that the project codename is Bluebird.")
        result = await runtime.invoke(input="What is the project codename?")
        print(result.status, result.output)

asyncio.run(main())
```

Startup initializes the native agent without inference. Each invocation uses `Agent.submit()` on the retained agent. Successful output has the shape `{"response": "..."}`. Stop releases the agent and deletes its temporary session and sibling call trace, including after partial startup. The configured workspace is preserved.

## Supported Configuration

| Setting | Behavior |
| --- | --- |
| `models` | Exactly one model; preserve its model ID unchanged. |
| Model `provider` | `openai-responses`, `openai-chat`, or `anthropic`; these values select Freehand's native API protocol. |
| Model `base_url` | Optional for Responses and Anthropic; required for `openai-chat`. Include the API version expected by the endpoint. |
| Model `api_key_env` | Required environment-variable name. A missing or empty variable fails startup; saved Freehand credentials are not used. |
| `runtime.max_turns` | Maximum loop iterations per invocation. Omission retains Freehand's 1,000-iteration default. |
| `runtime.timeout_seconds` | Fabric's total invocation deadline. Expiry aborts native work and requires a new runtime. |
| `environment.workspace` | Existing working directory for native shell commands. |

The adapter preserves Freehand's bundled prompt. It rejects system-instruction overrides, sampling settings, custom harness settings, skills, MCP, tool policies, and registered workflows. It does not load the user's project instruction files or attach user lifecycle hooks. Calls use API-key authentication; interactive sign-in is outside this adapter's scope.

## Results and Limits

Only native `done` and `replied` statuses count as success. Turn limits, refusal, context exhaustion, and native errors return failed results. Available usage is invocation-local, including on failed runs. Missing counters remain unknown; provider-reported cost is separate from Freehand's price-table estimates and only the former populates normalized cost.

Retained context is bounded at 16 MiB of serialized native messages before each model request. Exceeding the bound fails the invocation and requires a new runtime. Shell output and transcript edits otherwise follow Freehand's native behavior. NeMo Fabric supplies no additional sandbox; use a dedicated workspace and the appropriate process/container boundary for shell execution.

Phase 1 supports one active invocation per runtime. User-facing cancellation/steering, cold resume, native interfaces, OpenShell deployment qualification, Harbor qualification, Relay, and streaming are deferred. Internal timeout cleanup does not advertise the optional cancellation capability.
