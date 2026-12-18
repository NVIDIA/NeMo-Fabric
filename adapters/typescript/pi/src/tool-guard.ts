// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Adapter-owned admission: native tool schemas stay native, policy and model
// roles come from the trusted Fabric plan. Assessment errors never allow work.
import { createHash } from "node:crypto";
import { performance } from "node:perf_hooks";
import type { ClassifierQuestion } from "@earendil-works/pi-ai";
import type { ExtensionFactory } from "@earendil-works/pi-coding-agent";
import type { AgentToolGuardConfig, JsonObject, JsonValue, RuntimeContext } from "nemo-fabric-adapter-contract";
import { LifecycleError, type AdapterStartInput } from "nemo-fabric-adapters-common";
import { sdkEnabled, terminalEnabled } from "./settings.js";

export const GUARD_TOOLS = ["read", "write"];
const VERSION = "fabric.tool_guard/v1alpha1";

/** One invocation's redacted admission evidence and separate auxiliary usage. */
export interface GuardEvidence extends JsonObject {
  contract_version: string;
  records: JsonValue[];
  omitted_records: number;
}

function invalid(): never {
  throw new LifecycleError("tool_guard_unsupported", "Pi guard requires qualified buffered SDK read/write coverage and a valid compiled policy");
}

/** Validate again at the actual enforcement boundary, including direct SB callers. */
export function createToolGuard(input: AdapterStartInput): PiToolGuard | undefined {
  const guard = input.config.tools?.guard;
  if (guard === undefined || guard === null) return undefined;
  const tools = input.config.tools!;
  const policy = guard.policy;
  const requested = new Set(guard.verdicts);
  if (guard.contract_version !== VERSION || guard.protocol !== "systemone"
    || guard.required_coverage !== "all_exposed_tools" || !sdkEnabled(input.config) || terminalEnabled(input.config)
    || !tools.enabled || tools.enabled.some(name => !GUARD_TOOLS.includes(name))
    || Object.keys(tools.definitions ?? {}).length || Object.keys(input.config.mcp?.servers ?? {}).length
    || input.config.workflow || (input.config.harness?.settings?.extensions as unknown[] | undefined)?.length
    || requested.size === 0 || requested.size !== guard.verdicts.length
    || guard.verdicts.some(v => !["allow", "block", "trip"].includes(v)) || guard.on_error === "allow" || !requested.has(guard.on_error)
    || (requested.has("trip") && (typeof input.onToolGuardTrip !== "function" || Boolean(input.runtimeContext.state_dir)))
    || !Number.isFinite(guard.timeout_seconds) || guard.timeout_seconds <= 0 || guard.timeout_seconds > 30
    || !/^[a-f0-9]{64}$/.test(guard.policy_digest)
    || policy.schema_version !== "fabric.tool_guard_policy/v1alpha1"
    || !Object.keys(policy.questions).length || Object.keys(policy.questions).length > 64 || policy.rules.length > 128
    || !requested.has(policy.default)
    || Object.entries(policy.questions).some(([name, q]) => !/^[A-Za-z0-9_]{1,64}$/.test(name) || q.type !== "bool" || !q.instructions.trim())
    || policy.rules.some(r => !Object.hasOwn(policy.questions, r.question) || !requested.has(r.verdict)
      || !Number.isFinite(r.min_probability) || r.min_probability < 0 || r.min_probability > 1)) invalid();
  const role = input.config.models?.[guard.model];
  if (guard.model === "default" || !role?.api_key_env?.trim() || !role.base_url?.trim()) invalid();
  return new PiToolGuard(guard, role.model, role.base_url!, input.runtimeContext.environment.env?.[role.api_key_env!] ?? process.env[role.api_key_env!]);
}

export class PiToolGuard {
  private records: JsonValue[] = [];
  private latched = false;
  onTrip?: (record: JsonObject) => void;
  private omitted = 0;
  private identity: JsonObject = {};
  constructor(private readonly config: AgentToolGuardConfig, private readonly modelId: string,
    private readonly baseUrl: string, private readonly apiKey: string | undefined) {}

  begin(context?: RuntimeContext): void {
    if (this.latched) throw new LifecycleError("tool_guard_tripped", "Guard admissions remain closed after a trip");
    this.records = [];
    this.omitted = 0;
    this.identity = context === undefined ? {} : {
      runtime_id: context.runtime_id, invocation_id: context.invocation_id, request_id: context.request_id,
    };
  }

  evidence(): GuardEvidence {
    return { contract_version: VERSION, records: [...this.records], omitted_records: this.omitted };
  }

  /** Run after native validation, immediately before the selected action executes. */
  readonly extension: ExtensionFactory = async pi => {
    const { builtinModels } = await import("@earendil-works/pi-ai/providers/all");
    const models = builtinModels();
    const base = models.getModelOfType("classifier", "typesafe", "jev-latest");
    if (!base) invalid();
    const model = { ...base, id: this.modelId, baseUrl: this.baseUrl };
    pi.on("tool_call", async (event, ctx) => {
      if (this.latched) return { block: true, reason: "Tool guard admissions are latched closed" };
      const start = performance.now();
      let verdict: "allow" | "block" | "trip" = this.config.on_error;
      let reason = "assessment_unavailable";
      let status = "error";
      let probabilities: JsonObject | null = null;
      let usage: JsonObject | null = null;
      const controller = new AbortController();
      const abort = () => controller.abort();
      ctx.signal?.addEventListener("abort", abort, { once: true });
      let timer: ReturnType<typeof setTimeout> | undefined;
      try {
        if (ctx.signal?.aborted) throw new Error("invocation_cancelled");
        if (!GUARD_TOOLS.includes(event.toolName)) throw new Error("tool_uncovered");
        if (!this.apiKey) throw new Error("credential_unavailable");
        let url: URL;
        try { url = new URL(this.baseUrl); } catch { throw new Error("endpoint_invalid"); }
        if (!["http:", "https:"].includes(url.protocol) || url.username || url.password || url.search || url.hash
          || (url.protocol === "http:" && this.apiKey !== "local")) throw new Error("endpoint_invalid");
        const questions: Record<string, ClassifierQuestion> = Object.fromEntries(Object.entries(this.config.policy.questions)
          .map(([name, q]) => [name, { ...q, criteria: { true: "The policy condition is true.", false: "The policy condition is false or unclear." } }]));
        const timeout = new Promise<never>((_, reject) => {
          timer = setTimeout(() => { controller.abort(); reject(new Error("assessment_timeout")); }, this.config.timeout_seconds * 1000);
        });
        const result = await Promise.race([models.classify(model, {
          state: { trusted_context: this.config.context, workspace: ctx.cwd, tool: event.toolName, arguments: JSON.stringify(event.input) },
          questions,
        }, { apiKey: this.apiKey, signal: controller.signal, timeoutMs: this.config.timeout_seconds * 1000, maxRetries: 0 }), timeout]);
        if (performance.now() - start >= this.config.timeout_seconds * 1000) throw new Error("assessment_timeout");
        if (ctx.signal?.aborted) throw new Error("invocation_cancelled");
        if (result.usage !== undefined) usage = { input_tokens: result.usage.input, output_tokens: result.usage.output };
        if (result.stopReason !== "stop") throw new Error("assessment_unavailable");
        if (Object.keys(result.answers).length !== Object.keys(questions).length) throw new Error("assessment_invalid");
        const checked: Record<string, number> = Object.create(null);
        for (const name of Object.keys(questions)) {
          const answer = result.answers[name];
          if (answer?.type !== "bool" || !Number.isFinite(answer.probability) || answer.probability < 0 || answer.probability > 1) throw new Error("assessment_invalid");
          checked[name] = answer.probability;
        }
        probabilities = checked;
        status = "valid";
        const rule = this.config.policy.rules.find(r => checked[r.question]! >= r.min_probability);
        verdict = (rule?.verdict ?? this.config.policy.default);
        reason = rule === undefined ? "policy_default" : `policy_rule:${rule.question}`;
      } catch (error) {
        // Only local fixed codes are exposed, never provider messages or credentials.
        const codes = ["invocation_cancelled", "tool_uncovered", "credential_unavailable", "endpoint_invalid", "assessment_timeout", "assessment_invalid"];
        reason = error instanceof Error && codes.includes(error.message) ? error.message : "assessment_unavailable";
      } finally {
        if (timer !== undefined) clearTimeout(timer);
        controller.abort();
        ctx.signal?.removeEventListener("abort", abort);
      }
      if (this.latched) return { block: true, reason: "Tool guard admissions are latched closed" };
      const record: JsonObject = {
        ...this.identity, tool_call_id: event.toolCallId, tool: event.toolName,
        action_digest: createHash("sha256").update(JSON.stringify({ tool: event.toolName, arguments: event.input })).digest("hex"),
        policy_digest: this.config.policy_digest, assessment_status: status, verdict, reason_code: reason,
        probabilities, latency_ms: Math.round(performance.now() - start), usage,
      };
      if (this.records.length < 128) this.records.push(record); else this.omitted++;
      if (verdict === "trip") {
        this.latched = true;
        // Signal before abort; never await our own runtime shutdown from a hook.
        try { this.onTrip?.(record); } catch { /* Latch and native abort still enforce denial. */ }
        try { ctx.abort(); } catch { /* Owner-side stop remains authoritative. */ }
      }
      return verdict === "allow" ? undefined : { block: true, reason: `Tool guard blocked this action (${reason})` };
    });
  };
}
