<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Freehand Adapter for NVIDIA NeMo Fabric

Run Microsoft Freehand 0.1.2 with the NVIDIA NeMo Fabric start, invoke, and stop lifecycle. A runtime retains one isolated native conversation across ordered invocations and returns standard results and invocation-local usage.

Install the adapter, then install the supported FreeHand release separately in the same environment:

```bash
pip install nemo-fabric-adapters-freehand
pip install 'freehand-ai==0.1.2'
```

Install the SDK and adapter with `pip install 'nemo-fabric[freehand]'`; this does not install FreeHand. Select adapter ID `nvidia.fabric.freehand`. Configure exactly one model with provider `openai-responses`, `openai-chat`, or `anthropic`, its exact model ID, and an API-key environment-variable name, or explicit `models.<name>.settings.auth="none"` for an unauthenticated compatible endpoint. `openai-chat` also requires a base URL. Linux and macOS with POSIX bash are supported.

The adapter has no harness-installing extras. Startup checks for FreeHand 0.1.2 and rejects missing or unsupported installations. System instructions support `replace` and `append` modes through `instructions.system`; omission preserves Freehand's bundled prompt. Set `models.<name>.max_tokens` for a per-request output-token limit; omission preserves native defaults. Chat Completions accepts temperature and top-p. Explicit skill paths, command-based stdio/HTTP MCP, native harness settings, and enable/block policy for bash are supported. OpenShell command-bridge deployment and packaged Harbor examples are available. User-facing cancellation, cold resume, native interfaces, Relay, and streaming remain deferred.

Refer to the [adapter guide](https://github.com/NVIDIA/NeMo-Fabric/tree/main/adapters/python/freehand) for configuration, lifecycle behavior, limits, and examples.
