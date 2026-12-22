<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NVIDIA NeMo Fabric Python Adapter Packages

This directory contains the independently published Python adapter packages
and their shared runtime utilities. The `python` directory is a source-layout
boundary only: published package names, Python import paths, adapter IDs, and
installed descriptor paths do not include it.

Refer to the [adapter catalog](../README.md) for supported harnesses and their
capabilities. Each child package owns its `pyproject.toml`, `uv.lock`, package
README, adapter descriptor when applicable, and a license link to the
repository license. The `common` package provides shared first-party lifecycle
and Relay utilities; it is not an adapter descriptor.

Install Python adapter modules and dependencies into the selected interpreter's environment; editable installs are supported. Runners use isolated mode (`-I`), so working-directory imports, `PYTHONPATH`, and user site-packages are unavailable.

## Build and Test

Run the following commands from the repository root:

```bash
just build-python
just test-python
just wheels
just check-wheel-licenses
```

Source packages live under `adapters/python/<name>`. Adapter wheels continue to
install descriptors under `share/nemo-fabric/adapters/<name>` so discovery is
stable across editable and packaged installations.

The [FreeHand adapter](freehand/README.md) runs a separately installed FreeHand harness through the buffered start, invoke, and stop lifecycle.

The [NOCA adapter](noca/README.md) runs the standalone NOCA CLI and exposes its task IDs, approval requests and task controls.
