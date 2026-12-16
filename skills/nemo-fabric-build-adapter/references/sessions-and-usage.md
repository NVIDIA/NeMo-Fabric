<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sessions and Usage

## Support Warm Session Continuation

When later invocations must use earlier conversation state, retain that state
on the adapter runtime created during `start`. Prefer a target-native live
session whose lifetime and retention behavior are suitable for the deployment.
Do not substitute a framework's development-only in-memory checkpointer in a
production adapter. If the target has no suitable facility, retain the
adapter-owned history required to construct its next native request.

Bound adapter-owned retained history with documented overflow behavior.
When the target owns its conversation, preserve its native history management,
editable context, compaction choices, and defaults. Do not add hidden context
caps or mandatory diagnostic exports that make transfer budgets constrain
native conversation state. When consumers need control, publish a typed adapter-wide
`harness.settings` or target-specific `workflow.settings` field with explicit
units, defaults, validation bounds, and overflow behavior. Do not overload
`runtime.max_turns`, which limits one invocation's agent loop.

Keep session state separate from invocation state. Conversation context,
required artifact references, and live workspace state may persist until
`stop`; timeout state, invocation counters, terminal markers, result assembly, usage, and
telemetry scopes reset for each `invoke`. Independent runtime instances must
never share mutable continuation state.

Normalize usage per invocation in `AgentUsage`. If the target reports cumulative session totals, retain a session-local baseline and difference successive observed counters rather than summing cumulative snapshots or using only the last model response. Missing or reset counters remain unknown. Keep the closed `fabric.adapter/v1alpha2` usage fields unchanged. Put cache-write, reasoning, peak request, and per-model detail in `usage.extensions["nemo_fabric.detailed_token_usage.v1"]`, and declare that object with `extension_schemas.usage` in the adapter descriptor. The detailed object repeats the normalized token counters so its inclusion flags are self-contained; `input_tokens_include_cache` covers both cached reads and cache writes there. NeMo Fabric preserves the object as `RunResult.usage.metadata["nemo_fabric.detailed_token_usage.v1"]`. Consumers treat any detailed field for an input or output dimension as selecting the detailed counters for that dimension without falling back to its top-level counters. Report the primary counter, inclusion flag, and every excluded component together so consumers can calculate an inclusive total. Preserve available usage on unsuccessful terminal results. Do not infer missing cost or promote estimates to `cost_usd`.

Test observable continuation rather than merely calling `invoke` twice: make
the second result depend on the first turn without caller-side replay, then
prove another runtime cannot observe that context. Refer to the
[LangGraph custom-agent example](https://github.com/NVIDIA/NeMo-Fabric/tree/main/examples/langgraph_custom_agent)
for an adapter-owned history pattern.
