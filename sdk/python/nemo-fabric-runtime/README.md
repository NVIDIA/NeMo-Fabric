<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NVIDIA NeMo Fabric Runtime

`nemo-fabric-runtime` provides the Python SDK and native Rust bindings for
NVIDIA NeMo Fabric, a runtime execution layer for agents.


```bash
pip install nemo-fabric-runtime
```

Install the `streaming` extra to include the matching collector for the default
embedded NeMo Relay ATOF streaming path:

```bash
pip install "nemo-fabric-runtime[streaming]"
```

The package exposes the `nemo_fabric` Python module for typed agent
configuration, validation, run planning, runtime lifecycle management,
normalized results, artifacts, diagnostics, and telemetry references.

Sharing anonymous lifecycle metrics with NVIDIA is optional and disabled by default. Set `TelemetryConfig(usage_enabled=True)` to opt in independently of Relay and native tracing.

Refer to the [NeMo Fabric documentation](https://docs.nvidia.com/nemo/fabric)
for installation and usage guidance. Source code is available in the
[NVIDIA NeMo Fabric repository](https://github.com/NVIDIA/nemo-fabric/).
