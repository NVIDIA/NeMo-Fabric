<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

<!-- Keep this page aligned with README.md. Package-page differences: absolute links, registry links for adapters, installation commands, and a brief Learn More section in place of Extensibility, Documentation, and Roadmap. -->

# NVIDIA NeMo Fabric

[![License](https://img.shields.io/github/license/NVIDIA/NeMo-Fabric)](https://github.com/NVIDIA/NeMo-Fabric/blob/main/LICENSE)
[![GitHub](https://img.shields.io/badge/github-repo-blue?logo=github)](https://github.com/NVIDIA/NeMo-Fabric/)
[![Release](https://img.shields.io/github/v/release/NVIDIA/NeMo-Fabric?color=green)](https://github.com/NVIDIA/NeMo-Fabric/releases)
[![PyPI](https://img.shields.io/pypi/v/nemo-fabric?color=4B8BBE&logo=pypi)](https://pypi.org/project/nemo-fabric/)
[![Crates.io](https://img.shields.io/crates/v/nemo-fabric-core?label=nemo-fabric-core&color=B7410E&logo=rust)](https://crates.io/crates/nemo-fabric-core)

![Applications, evaluation systems, and rollout platforms send FabricConfig through the Python SDK to the Rust core, which normalizes configuration, runs harness adapters, and returns RunResult; optional NeMo Relay captures telemetry.](https://raw.githubusercontent.com/NVIDIA/NeMo-Fabric/main/assets/fabric-hero.svg)

NeMo Fabric gives applications, evaluation systems, and rollout platforms a consistent interface for running agent harnesses and custom agents.

- **Compose runs:** Configure models, tools, skills, plugins, MCP servers, subagents, and runtime settings consistently.
- **Validate before execution:** Detect unsupported configurations before starting a runtime.
- **Switch harnesses:** Reuse the consumer integration while adapters handle harness-specific behavior.
- **Compare outcomes:** Collect normalized results, errors, artifacts, lifecycle events, and telemetry references.

## Install

Install the Python SDK and core runtime from [PyPI](https://pypi.org/project/nemo-fabric/):

```bash
pip install nemo-fabric
```

For example, install the Claude Code adapter and its harness with the SDK:

```bash
pip install "nemo-fabric[claude]"
```

Harnesses have different installation and Python version requirements. Refer to the [installation guide](https://github.com/NVIDIA/NeMo-Fabric/blob/main/docs/getting-started/install.mdx) and the [adapter guides](https://github.com/NVIDIA/NeMo-Fabric/blob/main/adapters/README.md) for extras, separate harness installation, and TypeScript adapter setup.

## Supported Agent Harnesses

NeMo Fabric includes adapters for the following harnesses and execution targets. Select a harness name for its adapter package on PyPI or npm. For setup instructions, refer to the [adapter guides](https://github.com/NVIDIA/NeMo-Fabric/blob/main/adapters/README.md):

| Agent Harness | Tool Policy | MCP | Skills | Telemetry | Native Interfaces |
| --- | :---: | :---: | :---: | :---: | :---: |
| [Claude Code](https://pypi.org/project/nemo-fabric-adapters-claude/) | ✅ | ✅ | ✅ | ✅ | — |
| [Cline](https://www.npmjs.com/package/nemo-fabric-adapters-cline) | ✅ | ✅ | ✅ | — | — |
| [Codex](https://pypi.org/project/nemo-fabric-adapters-codex/) | — | ✅ | ✅ | ✅ | — |
| [Factory Droid](https://www.npmjs.com/package/nemo-fabric-adapters-droid) | ✅ | ✅ | ✅ | — | — |
| [Hermes Agent](https://pypi.org/project/nemo-fabric-adapters-hermes/) | ✅ | ✅ | ✅ | ✅ | ✅ |
| [Kilo Code](https://www.npmjs.com/package/nemo-fabric-adapters-kilo) | ✅ | ✅ | ✅ | — | — |
| [AWS Kiro](https://www.npmjs.com/package/nemo-fabric-adapters-kiro) | — | ✅ | — | — | — |
| [AWS Strands](https://www.npmjs.com/package/nemo-fabric-adapters-strands) | — | ✅ | — | — | — |
| [LangChain Deep Agents](https://pypi.org/project/nemo-fabric-adapters-deepagents/) | ✅ | ✅ | ✅ | ✅ | — |
| [mini-SWE-agent](https://pypi.org/project/nemo-fabric-adapters-mini-swe-agent/) | — | — | — | ✅ | — |
| [NOOA](https://pypi.org/project/nemo-fabric-adapters-nooa/) | — | ✅ | ✅ | ✅ | — |
| [OpenClaw](https://pypi.org/project/nemo-fabric-adapters-openclaw/) | ✅ | ✅ | ✅ | — | ✅ |
| [OpenHands](https://pypi.org/project/nemo-fabric-adapters-openhands/) | ✅ | ✅ | ✅ | — | — |
| [OpenCode](https://www.npmjs.com/package/nemo-fabric-adapters-opencode) | — | ✅ | ✅ | — | — |
| [Pi](https://www.npmjs.com/package/nemo-fabric-adapters-pi) | ✅ | — | ✅ | ✅ | — |
| [Qwen Code](https://www.npmjs.com/package/nemo-fabric-adapters-qwen) | ✅ | ✅ | ✅ | — | — |
| [Remote Agent](https://pypi.org/project/nemo-fabric-adapters-remote-agent/) | — | — | — | ✅ | — |

Native interfaces: harness-native API, dashboard, or TUI access enabled through NeMo Fabric.

✅ Supported · — Not supported. Support may come through normalized configuration, native harness behavior, or a specific target. Refer to each adapter guide or the [complete compatibility matrix](https://github.com/NVIDIA/NeMo-Fabric/blob/main/adapters/README.md#configuration-compatibility) for details and limitations.

## Ecosystem

NeMo Fabric connects supported agent harnesses to benchmarking, training, and deployment workflows.

### Benchmarking and Training

- **[Harbor Framework](https://github.com/harbor-framework/harbor):** Compare harnesses, models, and agent configurations on the same benchmark tasks.
- **[NVIDIA NeMo Gym](https://github.com/NVIDIA-NeMo/Gym):** Evaluate interchangeable harnesses in shared task environments and collect training rollouts.
- **[NVIDIA NeMo Polar](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server):** Switch harnesses while keeping the same task and reinforcement learning rollout workflow.

### Deployment and Management

- **[NVIDIA NemoClaw](https://github.com/NVIDIA/NemoClaw):** Deploy and manage sandboxed agents through a common workflow across harnesses.
- **[NVIDIA NeMo Helix](https://github.com/NVIDIA-NeMo/nemo-helix):** Run, evaluate, and improve agents through platform-managed workflows.

Refer to the [ecosystem guide](https://github.com/NVIDIA/NeMo-Fabric/blob/main/docs/about-nemo-fabric/ecosystem.mdx) for integration status and details.

## Learn More

- Refer to the [NeMo Fabric documentation](https://docs.nvidia.com/nemo/fabric) for installation, configuration, and usage guidance.
- Find source code, examples, and contribution instructions in the [GitHub repository](https://github.com/NVIDIA/NeMo-Fabric).
