<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Decision model examples

These examples integrate decision models with NVIDIA NeMo Fabric harnesses. Examples are organized by functional purpose; each documents the harnesses it currently supports.

| Example | Purpose | Current harness |
| --- | --- | --- |
| [Tool-call guard](tool_call_guard/README.md) | Evaluate proposed tool calls with Nemotron 3.5 Decision before execution | Pi |

Run examples from the repository root. The tool-call guard starts with:

```bash
.venv/bin/python -m examples.decision_models.tool_call_guard
```

See the example for installation, configuration, running, reading results, and limitations.
