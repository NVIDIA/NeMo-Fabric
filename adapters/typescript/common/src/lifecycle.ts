// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Shared process-adapter lifecycle host. It validates newline-delimited
// lifecycle requests, owns one adapter runtime, dispatches start, invoke, and
// stop operations, and returns normalized responses while keeping diagnostics
// off the protocol output stream.

import { createRequire } from "node:module";
import { createInterface } from "node:readline";
import type { Readable, Writable } from "node:stream";

import type { ValidateFunction } from "ajv";
import type {
  AgentConfig,
  AgentRunRequest,
  AgentRunResult,
  JsonObject,
  RuntimeContext,
  AdapterCheckResult,
  CheckLevel,
} from "nemo-fabric-adapter-contract";
import { collectSoftware, withSoftwareObservations, mergeSoftwareObservations, wellFormed, type SoftwareSelection } from "./provenance.js";
import type { ExecutionEvidence, SoftwareEntry } from "nemo-fabric-adapter-contract";
import { serveHealth, unobservedHealth } from "./health.js";

export interface AdapterStartInput {
  agentName: string;
  baseDir: string;
  config: AgentConfig;
  runtimeContext: RuntimeContext;
  capabilityPlan?: JsonObject;
  telemetryPlan?: JsonObject;
  /** Internal owned-process control; never accepted from a wire start payload. */
  onToolGuardTrip?: (signal: { runtime_id: string; invocation_id: string; request_id: string; result: AgentRunResult }) => void;
}

/** One recovery warning reported when a retained native session is reopened. */
export interface AdapterRecoveryWarning {
  stage: "start";
  code: string;
  message: string;
  retryable: boolean;
  metadata?: JsonObject;
}

/**
 * Optional startup output for adapters that keep durable native sessions.
 *
 * `session_id` is the confirmed native session identity. Fabric compares it with
 * an explicit selection, or registers it as a new durable reference.
 */
export interface AdapterStartOutput {
  session_id: string;
  recovery_warnings?: AdapterRecoveryWarning[];
}

/** Context for {@link AdapterRuntime.stop}. */
export interface AdapterStopOptions {
  /**
   * True when the host stops the runtime because a start it is handling failed,
   * including failures after `start()` returned. An adapter may then undo
   * durable changes that startup made, since no caller holds a reference to
   * them. The flag can also arrive when `start()` never ran or failed early, so
   * an undo must tolerate having nothing to undo. Failures that NeMo Fabric
   * detects after the host replied successfully end the process without a stop.
   */
  startFailed?: boolean;
}

export interface AdapterRuntime {
  /** Start the runtime; return session output only when it opened a durable native session. */
  start(input: AdapterStartInput): Promise<void | AdapterStartOutput>;
  invoke(request: AgentRunRequest, context: RuntimeContext): Promise<AgentRunResult>;
  stop(options?: AdapterStopOptions): Promise<void>;
  check?(level: CheckLevel): Promise<AdapterCheckResult>;
}

export type AdapterRuntimeFactory = () => AdapterRuntime | Promise<AdapterRuntime>;

export interface LifecycleHostOptions {
  software?: SoftwareSelection;
  input?: Readable;
  output?: Writable;
  diagnostics?: Writable;
}

interface HostState {
  guardTrip?: (signal: { runtime_id: string; invocation_id: string; request_id: string; result: AgentRunResult }) => void;
  passive?: Map<string, SoftwareEntry>;
  execution?: ExecutionEvidence;
  software?: SoftwareSelection;
  runtime?: AdapterRuntime;
  runtimeId?: string;
  failed: boolean;
  generation: number;
  stopping?: boolean;
  health?: { close(): Promise<void> };
}

interface LifecycleRequest {
  operation: string;
  payload: Record<string, unknown>;
}

interface LifecycleFailure {
  stage: string;
  code: string;
  message: string;
  retryable: boolean;
  metadata?: JsonObject;
}

interface LifecycleResponse {
  execution?: ExecutionEvidence;
  operation: string;
  outcome:
    | { status: "succeeded"; output: unknown }
    | { status: "failed"; error: LifecycleFailure };
}

export class LifecycleError extends Error {
  readonly code: string;
  readonly retryable: boolean;
  readonly metadata?: JsonObject;

  constructor(code: string, message: string, options: { retryable?: boolean; metadata?: JsonObject } = {}) {
    super(message);
    this.name = "LifecycleError";
    this.code = code;
    this.retryable = options.retryable ?? false;
    this.metadata = options.metadata;
  }
}

class AdapterCallError extends LifecycleError {}

const require = createRequire(import.meta.url);
const Ajv2020 = (
  require("ajv/dist/2020.js") as { default: typeof import("ajv/dist/2020.js").default }
).default;
const ajv = new Ajv2020({ allErrors: true, strict: false });
ajv.addFormat("uint32", {
  type: "number",
  validate: (value: number) => Number.isInteger(value) && value >= 0 && value <= 0xffff_ffff,
});
ajv.addFormat("uint64", {
  type: "number",
  validate: (value: number) => Number.isSafeInteger(value) && value >= 0,
});
ajv.addFormat("double", {
  type: "number",
  validate: (value: number) => Number.isFinite(value),
});
const validateAgentConfig = compileSchema("agent-config");
const validateAgentRunRequest = compileSchema("agent-run-request");
const validateAgentRunResult = compileSchema("agent-run-result");
const validateRuntimeContext = compileSchema("runtime-context");

function compileSchema(name: string): ValidateFunction {
  const schema = require(`nemo-fabric-adapter-contract/schemas/${name}`) as object;
  return ajv.compile(schema);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function requireRecord(value: unknown, code: string, message: string): Record<string, unknown> {
  if (!isRecord(value)) {
    throw new LifecycleError(code, message);
  }
  return value;
}

function validate<T>(validator: ValidateFunction, value: unknown, code: string, message: string): T {
  if (!validator(value)) {
    throw new LifecycleError(code, message);
  }
  return value as T;
}

function runtimeId(operation: string, payload: Record<string, unknown>): string | undefined {
  const value =
    operation === "stop"
      ? payload.runtime_id
      : isRecord(payload.runtime_context)
        ? payload.runtime_context.runtime_id
        : undefined;
  return typeof value === "string" && value.length > 0 ? value : undefined;
}

function decodeRequest(value: unknown): LifecycleRequest {
  const message = requireRecord(value, "lifecycle_invalid_request", "Lifecycle request must be an object");
  const operation = message.operation;
  if (operation !== "start" && operation !== "invoke" && operation !== "stop") {
    throw new LifecycleError("lifecycle_invalid_operation", "Unknown lifecycle operation");
  }
  return {
    operation,
    payload: requireRecord(message.payload, "lifecycle_invalid_payload", "Lifecycle payload must be an object"),
  };
}

function decodeStart(payload: Record<string, unknown>): AdapterStartInput {
  if (typeof payload.agent_name !== "string" || payload.agent_name.length === 0) {
    throw new LifecycleError("lifecycle_invalid_start", "Start payload is missing an agent name");
  }
  if (typeof payload.base_dir !== "string" || payload.base_dir.length === 0) {
    throw new LifecycleError("lifecycle_invalid_start", "Start payload is missing a base directory");
  }
  const config = validate<AgentConfig>(
    validateAgentConfig,
    payload.config,
    "lifecycle_invalid_config",
    "Adapter config does not match its typed contract",
  );
  const context = validate<RuntimeContext>(
    validateRuntimeContext,
    payload.runtime_context,
    "lifecycle_invalid_context",
    "Runtime context does not match its typed contract",
  );
  const capabilityPlan = payload.capability_plan;
  const telemetryPlan = payload.telemetry_plan;
  if (capabilityPlan !== undefined && !isRecord(capabilityPlan)) {
    throw new LifecycleError("lifecycle_invalid_start", "Capability plan must be an object");
  }
  if (telemetryPlan !== undefined && !isRecord(telemetryPlan)) {
    throw new LifecycleError("lifecycle_invalid_start", "Telemetry plan must be an object");
  }
  return {
    agentName: payload.agent_name,
    baseDir: payload.base_dir,
    config,
    runtimeContext: context,
    capabilityPlan: capabilityPlan as JsonObject | undefined,
    telemetryPlan: telemetryPlan as JsonObject | undefined,
  };
}

function decodeInvocation(payload: Record<string, unknown>): {
  request: AgentRunRequest;
  context: RuntimeContext;
} {
  return {
    request: validate<AgentRunRequest>(
      validateAgentRunRequest,
      payload.request,
      "lifecycle_invalid_request",
      "Invocation request does not match its typed contract",
    ),
    context: validate<RuntimeContext>(
      validateRuntimeContext,
      payload.runtime_context,
      "lifecycle_invalid_context",
      "Runtime context does not match its typed contract",
    ),
  };
}

/** True for a string with content Fabric core does not trim away (Unicode White_Space). */
function hasText(value: unknown): value is string {
  return typeof value === "string" && !/^\p{White_Space}*$/u.test(value);
}

/** True when every string in a JSON value, including object keys, is well formed. */
function wellFormedJson(value: unknown): boolean {
  if (typeof value === "string") return wellFormed(value);
  if (Array.isArray(value)) return value.every(wellFormedJson);
  if (isRecord(value)) return Object.entries(value).every(([key, item]) => wellFormed(key) && wellFormedJson(item));
  return true;
}

/**
 * Fabric core parses each lifecycle line with serde_json, whose recursion limit is
 * 128 levels including the response envelope. Startup output gets a generous
 * budget well inside that limit.
 */
const MAX_START_OUTPUT_DEPTH = 64;

/** Whether a JSON value nests no deeper than `limit` arrays and objects. Stops early. */
function withinDepth(value: unknown, limit: number): boolean {
  if (typeof value !== "object" || value === null) {
    return true;
  }
  if (limit === 0) {
    return false;
  }
  const children = Array.isArray(value) ? value : Object.values(value);
  return children.every((child) => withinDepth(child, limit - 1));
}

function decodeStartOutput(raw: unknown): AdapterStartOutput | null {
  if (raw === undefined || raw === null) {
    return null;
  }
  const invalid = () =>
    new LifecycleError("lifecycle_invalid_response", "Adapter returned invalid session startup output");
  // Validate the value as it will travel, so the Rust core reads what was checked.
  let value: unknown;
  try {
    value = JSON.parse(JSON.stringify(raw));
  } catch {
    throw invalid();
  }
  if (
    !isRecord(value) ||
    !withinDepth(value, MAX_START_OUTPUT_DEPTH) ||
    !wellFormedJson(value) ||
    !hasText(value.session_id)
  ) {
    throw invalid();
  }
  const warnings = value.recovery_warnings;
  if (warnings !== undefined) {
    if (!Array.isArray(warnings)) {
      throw invalid();
    }
    for (const warning of warnings) {
      if (
        !isRecord(warning) ||
        warning.stage !== "start" ||
        !hasText(warning.code) ||
        typeof warning.message !== "string" ||
        typeof warning.retryable !== "boolean" ||
        (warning.metadata !== undefined && !isRecord(warning.metadata))
      ) {
        throw invalid();
      }
    }
  }
  return {
    session_id: value.session_id,
    ...(warnings === undefined ? {} : { recovery_warnings: warnings as AdapterRecoveryWarning[] }),
  };
}

async function callAdapter<T>(operation: string, call: () => T | Promise<T>): Promise<T> {
  try {
    return await call();
  } catch (error) {
    if (error instanceof LifecycleError) {
      throw new AdapterCallError(error.code, error.message, {
        retryable: error.retryable,
        metadata: error.metadata,
      });
    }
    throw new AdapterCallError(
      `lifecycle_adapter_${operation}_failed`,
      `Adapter failed during lifecycle ${operation}`,
    );
  }
}

/**
 * Stop a runtime whose start failed before the caller sees the failure.
 *
 * A failed stop becomes `cleanup_unconfirmed` carrying the start error code, so
 * the caller learns that the adapter could not confirm its startup cleanup.
 */
async function stopFailedStart(runtime: AdapterRuntime, error: unknown, diagnostics: Writable): Promise<void> {
  try {
    await callAdapter("stop", () => runtime.stop({ startFailed: true }));
  } catch (cleanupError) {
    diagnostics.write(
      `Adapter cleanup failed: ${cleanupError instanceof Error ? cleanupError.message : "unknown error"}\n`,
    );
    throw new LifecycleError("cleanup_unconfirmed", "Adapter startup cleanup could not be confirmed", {
      metadata: error instanceof LifecycleError ? { start_error_code: error.code } : {},
    });
  }
}

async function stopQuietly(runtime: AdapterRuntime, diagnostics: Writable): Promise<void> {
  try {
    await callAdapter("stop", () => runtime.stop());
  } catch (error) {
    diagnostics.write(`Adapter cleanup failed: ${error instanceof Error ? error.message : "unknown error"}\n`);
  }
}

function success(operation: string, output: unknown = null): LifecycleResponse {
  return { operation, outcome: { status: "succeeded", output } };
}

function failure(operation: string, error: LifecycleError): LifecycleResponse {
  const stage = operation === "invoke" ? "invoke" : operation;
  const detail: LifecycleFailure = {
    stage,
    code: error.code,
    message: error.message,
    retryable: error.retryable,
  };
  if (error.metadata !== undefined) {
    detail.metadata = error.metadata;
  }
  return { operation, outcome: { status: "failed", error: detail } };
}

async function dispatch(
  state: HostState,
  factory: AdapterRuntimeFactory,
  request: LifecycleRequest,
  diagnostics: Writable,
): Promise<LifecycleResponse> {
  const messageRuntimeId = runtimeId(request.operation, request.payload);
  if (messageRuntimeId === undefined) {
    throw new LifecycleError("lifecycle_invalid_runtime", "Lifecycle payload is missing a runtime ID");
  }

  if (request.operation === "start") {
    const directory = process.env.FABRIC_HOME;
    if (state.runtime !== undefined) {
      throw new LifecycleError("lifecycle_already_started", "Lifecycle host already owns a runtime");
    }
    const provenance = request.payload.provenance;
    const disabled = isRecord(provenance) && provenance.enabled === false;
    state.passive = disabled ? undefined : new Map();
    let candidate: AdapterRuntime | undefined;
    let output: AdapterStartOutput | null;
    try {
      candidate = await callAdapter("start", factory);
      const active = candidate;
      const start = decodeStart(request.payload);
      if (start.config.tools?.guard?.verdicts.includes("trip")) {
        start.onToolGuardTrip = signal => state.guardTrip?.(signal);
      }
      output = decodeStartOutput(
        await withSoftwareObservations(state.passive, () => callAdapter("start", () => active.start(start))),
      );
      if (directory !== undefined && active.check !== undefined) {
        try {
          state.health = await serveHealth(messageRuntimeId, directory, async (level) => {
            const generation = state.generation;
            const runtime = state.runtime;
            if (state.stopping || runtime?.check === undefined) return unobservedHealth("observation_changed");
            if (state.failed && level !== "live") return {
              ...unobservedHealth("endpoint_unavailable"), outcome: "failed",
            };
            const result = await runtime.check(level);
            return state.generation === generation && state.runtime === runtime && !state.stopping
              ? result : unobservedHealth("observation_changed");
          });
        } catch {
          throw new LifecycleError("lifecycle_health_unavailable", "Adapter health channel could not be started");
        }
      }
    } catch (error) {
      if (candidate !== undefined) {
        await stopFailedStart(candidate, error, diagnostics);
      }
      throw error;
    }
    state.runtime = candidate;
    state.runtimeId = messageRuntimeId;
    state.failed = false;
    state.execution = disabled ? undefined : await collectSoftware(state.software);
    return success("start", output);
  }

  if (state.runtime === undefined || state.runtimeId === undefined) {
    throw new LifecycleError("lifecycle_not_started", "Lifecycle host has not started a runtime");
  }
  if (state.runtimeId !== messageRuntimeId) {
    throw new LifecycleError("lifecycle_runtime_mismatch", "Lifecycle payload does not match the active runtime");
  }

  if (request.operation === "stop") {
    state.generation += 1;
    state.stopping = true;
    const active = state.runtime;
    await callAdapter("stop", () => active.stop());
    state.runtime = undefined;
    state.runtimeId = undefined;
    state.failed = false;
    return success("stop");
  }

  if (state.failed) {
    throw new LifecycleError("lifecycle_runtime_failed", "Lifecycle runtime cannot accept another invocation");
  }
  const { request: invocation, context } = decodeInvocation(request.payload);
  try {
    const trip = new Promise<AgentRunResult>(resolve => {
      state.guardTrip = signal => {
        // The private callback and lifecycle pipe belong to this host. Bind the
        // signal to the active invocation, never to a model-supplied message.
        if (state.failed) return;
        state.failed = true;
        const valid = signal.runtime_id === state.runtimeId && signal.invocation_id === context.invocation_id
          && signal.request_id === context.request_id
          && signal.result.status === "failed" && signal.result.error?.code === "tool_guard_trip"
          && signal.result.error.retryable === false && validateAgentRunResult(signal.result);
        resolve(valid ? signal.result : {
          status: "failed", output: null,
          error: { code: "tool_guard_trip", message: "Guard control signal could not be validated", retryable: false,
            extensions: { tool_guard: { runtime_id: context.runtime_id, invocation_id: context.invocation_id,
              request_id: context.request_id, assessment_status: "error", reason_code: "trip_signal_invalid", shutdown_status: "pending" } } },
          // Preserve the adapter's result envelope; the core also validates its descriptor.
          extensions: signal.result.extensions,
        });
      };
    });
    // Promise.race observes a late completion/rejection but emits one response.
    // The owner can stop a runtime even when its native turn never settles.
    const result = await Promise.race([callAdapter("invoke", () => state.runtime!.invoke(invocation, context)), trip]);
    validate<AgentRunResult>(
      validateAgentRunResult,
      result,
      "lifecycle_invalid_response",
      "Adapter returned an invalid AgentRunResult",
    );
    return success("invoke", result);
  } catch (error) {
    if (
      error instanceof AdapterCallError ||
      (error instanceof LifecycleError && error.code === "lifecycle_invalid_response")
    ) {
      state.failed = true;
    }
    throw error;
  } finally {
    state.guardTrip = undefined;
  }
}

function parseLine(line: string): unknown {
  try {
    return JSON.parse(line) as unknown;
  } catch {
    throw new LifecycleError("lifecycle_invalid_request", "Lifecycle request is not valid JSON");
  }
}

/**
 * Serve the persistent, newline-delimited lifecycle protocol for one adapter runtime.
 *
 * The host reads one JSON request per input line, validates normalized contract
 * payloads, and writes exactly one normalized response per output line. A valid
 * start request creates the runtime through `factory`; subsequent invoke and
 * stop requests must carry the same runtime ID. The host validates adapter
 * results, converts adapter failures into stable lifecycle errors, and prevents
 * further invocation after an unexpected adapter or response-encoding failure.
 *
 * When the protocol uses process stdout, other stdout writes are redirected to
 * stderr so logs cannot corrupt the response stream. The active runtime is
 * cleaned up after a stop request, a failed start, or input termination. Tests
 * can provide isolated input, output, and diagnostic streams through `options`.
 *
 * @param factory Creates the adapter-owned runtime for a valid start request.
 * @param options Overrides the process streams, primarily for embedding and tests.
 */
export async function serve(factory: AdapterRuntimeFactory, options: LifecycleHostOptions = {}): Promise<void> {
  const input = options.input ?? process.stdin;
  const output = options.output ?? process.stdout;
  const diagnostics = options.diagnostics ?? process.stderr;
  const protocolWrite = output.write.bind(output);
  const originalStdoutWrite = process.stdout.write;
  const redirectsStdout = output === process.stdout;
  if (redirectsStdout) {
    process.stdout.write = process.stderr.write.bind(process.stderr) as typeof process.stdout.write;
  }
  const lines = createInterface({ input, crlfDelay: Infinity });
  const state: HostState = { failed: false, generation: 0, software: options.software };

  try {
    for await (const line of lines) {
      let operation = "start";
      let shouldStop = false;
      let response: LifecycleResponse;
      try {
        const parsed = parseLine(line);
        if (isRecord(parsed) && typeof parsed.operation === "string") {
          operation = parsed.operation;
        }
        const request = decodeRequest(parsed);
        operation = request.operation;
        response = await withSoftwareObservations(state.passive, () => dispatch(state, factory, request, diagnostics));
        if (state.execution !== undefined && operation !== "stop") response.execution = mergeSoftwareObservations(state.execution, state.passive);
        shouldStop = operation === "stop";
      } catch (error) {
        const lifecycleError =
          error instanceof LifecycleError
            ? error
            : new LifecycleError("lifecycle_invalid_request", "Invalid lifecycle request");
        response = failure(operation, lifecycleError);
        shouldStop = operation === "start" || operation === "stop";
      }

      let encoded: string;
      try {
        encoded = JSON.stringify(response);
      } catch {
        if (operation === "invoke") {
          state.failed = true;
        }
        let encodingFailure = new LifecycleError(
          "lifecycle_invalid_response",
          "Adapter response could not be encoded as lifecycle JSON",
        );
        const started = operation === "start" ? state.runtime : undefined;
        if (operation === "start") {
          // A start the caller sees as failed must not leave a retained runtime running.
          shouldStop = true;
        }
        if (started !== undefined) {
          state.runtime = undefined;
          state.generation += 1;
          state.stopping = true;
          await state.health?.close();
          state.health = undefined;
          try {
            await stopFailedStart(started, encodingFailure, diagnostics);
          } catch (cleanupError) {
            encodingFailure = cleanupError as LifecycleError;
          }
        }
        response = failure(operation, encodingFailure);
        encoded = JSON.stringify(response);
      }
      protocolWrite(`${encoded}\n`);
      if (shouldStop) {
        break;
      }
    }
  } finally {
    lines.close();
    state.generation += 1;
    state.stopping = true;
    await state.health?.close();
    if (state.runtime !== undefined) {
      await stopQuietly(state.runtime, diagnostics);
    }
    if (redirectsStdout) {
      process.stdout.write = originalStdoutWrite;
    }
  }
}
