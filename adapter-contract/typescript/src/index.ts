// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { AdapterDescriptor } from "./generated/adapter-descriptor.js";
import type { AdapterCheckRequest } from "./generated/adapter-check-request.js";
import type { AdapterCheckResult } from "./generated/adapter-check-result.js";
import type { AgentInstructionConfig } from "./generated/agent-config.js";
import type { AgentRunResult } from "./generated/agent-run-result.js";
import type { EnvironmentHandle } from "./generated/runtime-context.js";
import { ADAPTER_CONTRACT_VERSION } from "./version.js";

export type * from "./generated/adapter-descriptor.js";
export type * from "./generated/adapter-target-descriptor.js";
export type * from "./generated/agent-config.js";
export type { GuardVerdict } from "./generated/agent-config.js";
export type * from "./generated/agent-run-request.js";
export type * from "./generated/agent-run-result.js";
export type * from "./generated/runtime-context.js";
export type {
  JsonArray,
  JsonObject,
  JsonPrimitive,
  JsonValue,
} from "./json.js";

/** Version literal accepted by the negotiated adapter descriptor contract. */
export type AdapterContractVersion = typeof ADAPTER_CONTRACT_VERSION;

/** Adapter implementation kind. */
export type AdapterKind = AdapterDescriptor["adapter_kind"];

/** How an instruction value is applied to the selected harness. */
export type InstructionMode = NonNullable<AgentInstructionConfig["mode"]>;

/** How two `skills.directories` entries that provide the same skill name resolve. */
export type { SkillDuplicatePolicy } from "./generated/agent-config.js";

/** Where NeMo Fabric control code runs relative to the environment. */
export type ControlLocation = EnvironmentHandle["control_location"];

/** Whether NeMo Fabric owns the underlying environment resource. */
export type EnvironmentOwnership = EnvironmentHandle["ownership"];

/** Completion status reported by an adapter target. */
export type AgentRunStatus = AgentRunResult["status"];

export { ADAPTER_CONTRACT_VERSION };
export type { AdapterCheckRequest } from "./generated/adapter-check-request.js";
export type { AdapterCheckResult, CheckReason } from "./generated/adapter-check-result.js";
/** Highest requested agent-health level. */
export type CheckLevel = AdapterCheckRequest["level"];
/** Outcome of a single native health observation. */
export type CheckOutcome = AdapterCheckResult["outcome"];
/** Fixed evidence-source identifier. */
export type CheckSource = AdapterCheckResult["source"];
/** Agent activity at observation time. */
export type RuntimeActivity = AdapterCheckResult["activity"];

export type * from "./generated/execution-evidence.js";
