<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NVIDIA NeMo Fabric Examples

This directory holds runnable NeMo Fabric examples.

**NOTICE AND DISCLAIMER:** This software automatically retrieves, accesses or interacts with external materials.  Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses.  You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

New to NeMo Fabric? Start with the [onboarding notebooks](notebooks/README.md) for a
guided, human-facing tour of the Python SDK, then come back to the runnable
examples below.

## Onboarding notebooks

[`notebooks`](notebooks/README.md) is a two-notebook tour of the Python SDK:
a quickstart (configure, plan, diagnose, run, inspect, and multi-turn) and a
variations notebook that runs the same agent across available harnesses and
varies its capabilities and telemetry.

## Code review agent

[`code_review_agent`](code_review_agent/README.md) demonstrates the
application-facing Python SDK contract:

- constructing complete `FabricConfig` values with Pydantic models;
- creating harness, environment, capability, and telemetry variants from deep
  copies;
- resolving relative workspace and skill paths with `base_dir`;
- running maintained Hermes Agent, Codex, Claude, Cline, Deep Agents, and Pi
  adapters through the Python SDK.

Complete the [code-review setup](code_review_agent/README.md#set-up), then run:

```bash
just build-all
.venv/bin/python -m examples.code_review_agent \
  --input "Reply with exactly: NeMo Fabric works"
```

The Pi variant supports Relay telemetry with `nemo-relay-cli-bin>=0.9.0,<0.12.0` and an
explicit extension path. Pass
`--variant pi --relay --stream --pi-relay-extension-path <PATH>` to collect
per-invocation model-turn ATOF records for successful Relay redirects, then
print one JSON document containing `atof_records` and the separate terminal
`result`. Relay retains redirect-decision marks in configured ATOF artifacts, while
Pi's startup `model_redirect` marks are not included in `atof_records`.

The [OpenShell Code Review example](code_review_agent/README.md#run-hermes-in-openshell) packages Hermes Agent inside the sandbox and uses the normal SDK/provider lifecycle from the host. It runs two review turns and can collect NeMo Relay evidence.

The [FreeHand variant](code_review_agent/README.md#freehand-variant) runs code reviews with a retained conversation across invocations.

## Decision models

[`decision_models`](decision_models/README.md) groups examples by functional purpose. The [tool-call guard](decision_models/tool_call_guard/README.md), currently implemented with Pi, demonstrates allowing reads and blocking writes with Nemotron 3.5 Decision through an existing endpoint. The main model remains conversational; auxiliary decision usage is recorded separately from NeMo Fabric's normalized chat usage.

## Native Interfaces

The [native interface examples](interfaces/README.md) are organized by harness. Each harness README provides setup, runnable commands, and manual checks for its supported interfaces.

The [Hermes interface examples](interfaces/hermes/README.md) exercise the managed API and provide a manual terminal/browser TUI host. Terminal and browser clients share one runtime-owned TUI service; SDK execution can be disabled explicitly for native-only use.

## LangGraph Custom Agent

[`langgraph_custom_agent`](langgraph_custom_agent/README.md) demonstrates how
to build a dedicated NeMo Fabric adapter for a custom agent. It uses a small
email-phishing agent built directly with LangGraph and keeps each responsibility
in a separate directory:

- `consumer/` configures and runs the example with `FabricConfig`.
- `adapter/` receives `AgentConfig` and manages `start`, `invoke`, and `stop`.
- `agent/` contains the LangGraph application without NeMo Fabric-specific
  code.

Start with the model-backed example. You can then vary its model settings, add
a stdio MCP tool, or enable NeMo Relay telemetry.

The [OpenShell SDK path](langgraph_custom_agent/README.md#run-the-custom-agent-in-openshell)
packages this same custom agent in a sandbox image while the host consumer
keeps the normal SDK lifecycle.

## Harbor

[`harbor`](harbor/README.md) demonstrates how to evaluate NeMo Fabric agents with
Harbor while preserving NeMo Fabric's typed configuration workflow. Harbor manages
the task environment, retries, concurrency, verification, rewards, and result
layout. `FabricAgent` translates Harbor inputs—including the harness, model,
skills, MCP servers, tool policy, and telemetry—into the final `FabricConfig`.

The walkthroughs include:

- a calculator walkthrough with a deterministic, credential-free integration
  smoke test and optional LLM-backed Hermes Agent and Claude runs;
- an NVIDIA-labs Object Oriented Agents (NOOA) BenchAgent walkthrough with
  Harbor reward, Relay ATOF/ATIF verification, and a real SWE-Bench task; and
- a SWE-Bench workflow for running Hermes Agent, OpenCode, and Claude, comparing
  capability variations, inspecting Relay telemetry, and verifying real coding
  tasks.

Start with the shared setup and execution model in the
[Harbor guide](harbor/README.md).

## Native System Stats

[`system_stats`](system_stats/README.md) demonstrates a real temporary worker-memory spike, native sampled peak/mean/range, retained per-invocation artifacts, and Linux cgroup constraints without a model endpoint or Relay collector.

## Software Evidence

[Selected software evidence](provenance/README.md) reproduces six execution paths, separate venvs, disabled collection and stable version comparison with explicit coverage limits.
