// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Pi lifecycle state machine. It maps NeMo Fabric start, invoke, and stop calls
// to a PiSessionHandle and normalized results while keeping SDK construction
// behind a factory for focused lifecycle testing. With a durable native session
// it reports the confirmed identity at start, records each turn, and blocks new
// work after an uncertain turn until the caller acknowledges recovery.

import type { AdapterCheckResult, CheckLevel, AgentRunRequest, AgentRunResult, AgentUsage, JsonObject, RuntimeContext } from "nemo-fabric-adapter-contract";
import {
  LifecycleError,
  unobservedHealth,
  type AdapterRecoveryWarning,
  type AdapterRuntime,
  type AdapterStartInput,
  type AdapterStartOutput,
  type AdapterStopOptions,
} from "nemo-fabric-adapters-common";

import type { PiNativeConfiguration } from "./native-configuration.js";
import { collectRelayArtifacts, type RelayArtifact } from "./relay-config.js";
import type { PiRelayRuntime } from "./relay.js";
import { executionPaths } from "./settings.js";

export type PiStopReason = "stop" | "length" | "toolUse" | "error" | "aborted" | string;

export interface PiPromptOutcome {
  guard?: import("./tool-guard.js").GuardEvidence;
  usage?: AgentUsage;
  accepted: boolean;
  turnStarted: boolean;
  turnCount: number;
  text?: string;
  stopReason?: PiStopReason;
  errorMessage?: string;
  shutdownRequested?: boolean;
}

/** Durable native-session controls, present only with a retained Fabric state folder. */
export interface PiDurableSession {
  readonly sessionId: string;
  readonly recoveryWarnings: AdapterRecoveryWarning[];
  /** Throw `session_identity_changed` unless Pi still writes the selected session. */
  confirmIdentity(): void;
  /** Record a turn before native work; false while an uncertain turn awaits acknowledgment. */
  beginTurn(identity: { requestId?: string; invocationId?: string }, acknowledgeRecovery: boolean): Promise<boolean>;
  /** Keep the recovery gate closed after Pi failed without confirmed completion. */
  markUncertain(): void;
  /** Persist confirmed completion; false leaves the recovery gate closed. */
  finishTurn(): Promise<boolean>;
}

export interface PiSessionHandle {
  readonly relay?: PiRelayRuntime;
  readonly turnCount?: number;
  /** What the session resolved from FabricConfig, for native interfaces that share it. */
  readonly configuration?: PiNativeConfiguration;
  readonly durable?: PiDurableSession;
  prompt(text: string, context?: RuntimeContext): Promise<PiPromptOutcome>;
  /** With `startFailed`, also undo durable changes the failed start made. */
  stop(options?: AdapterStopOptions): Promise<void>;
  check(level: CheckLevel): Promise<AdapterCheckResult>;
}

export interface PiSessionFactory {
  create(input: AdapterStartInput): Promise<PiSessionHandle>;
}

function failed(code: string, message: string): AgentRunResult {
  return {
    status: "failed",
    output: null,
    error: { code, message, retryable: false },
  };
}

async function withRelayOutput(
  result: AgentRunResult,
  relay: PiRelayRuntime | undefined,
  turnStarted: boolean,
  turnCount: number,
): Promise<AgentRunResult> {
  const annotated = {
    ...result,
    extensions: { ...result.extensions, pi_turn_count: turnCount, pi_turn_started: turnStarted },
  };
  if (relay === undefined) {
    return annotated;
  }
  const current: JsonObject =
    typeof result.output === "object" && result.output !== null && !Array.isArray(result.output)
      ? (result.output as JsonObject)
      : {};
  return {
    ...annotated,
    output: { ...current, ...(await relay.output(await collectNonAtifArtifacts(relay))) },
  };
}

async function collectNonAtifArtifacts(relay: PiRelayRuntime): Promise<RelayArtifact[]> {
  return collectRelayArtifacts(relay.pluginConfig, []);
}

export class PiAdapterRuntime implements AdapterRuntime {
  private readonly factory: PiSessionFactory;
  private session?: PiSessionHandle;
  private turnCount = 0;
  private unusable = false;
  private stopping = false;
  private generation = 0;
  private sdk = true;

  constructor(factory: PiSessionFactory) {
    this.factory = factory;
  }

  async start(input: AdapterStartInput): Promise<AdapterStartOutput | void> {
    if (this.session !== undefined) {
      throw new LifecycleError("pi_already_started", "Pi adapter runtime is already started");
    }
    // Refuses malformed settings and a runtime with no execution path before anything starts.
    const { sdk } = executionPaths(input.config);
    if (!sdk && input.runtimeContext.session_ref != null) {
      // Cold resume selects an SDK conversation; terminal UIs choose conversations themselves.
      throw new LifecycleError(
        "session_resume_unsupported",
        "A Pi runtime without the embedded SDK session cannot resume a selected conversation",
      );
    }
    this.session = await this.factory.create(input);
    this.sdk = sdk;
    this.generation += 1;
    this.stopping = false;
    this.turnCount = 0;
    this.unusable = false;
    const durable = this.session.durable;
    if (durable === undefined) {
      return undefined;
    }
    return {
      session_id: durable.sessionId,
      recovery_warnings: durable.recoveryWarnings.map((warning) => ({ ...warning })),
    };
  }

  async invoke(request: AgentRunRequest, context: RuntimeContext): Promise<AgentRunResult> {
    const result = await this.invokeSession(request, context);
    const durable = this.session?.durable;
    // Fabric rejects a result that does not confirm the bound native session.
    return durable === undefined ? result : { ...result, session_id: durable.sessionId };
  }

  private async invokeSession(request: AgentRunRequest, context: RuntimeContext): Promise<AgentRunResult> {
    if (this.session === undefined) {
      throw new LifecycleError("pi_not_started", "Pi adapter runtime is not started");
    }
    if (this.unusable) {
      throw new LifecycleError("pi_runtime_unusable", "Pi adapter runtime cannot accept another invocation");
    }
    if (!this.sdk) {
      // Native-only runtime: management and health stay available; invocation fails explicitly.
      return withRelayOutput(
        failed("pi_sdk_disabled", "Embedded Pi SDK execution is disabled; use the terminal interface"),
        undefined,
        false,
        0,
      );
    }
    const durable = this.session.durable;
    if (durable !== undefined) {
      try {
        durable.confirmIdentity();
      } catch (error) {
        this.unusable = true;
        throw error;
      }
    }
    if (typeof request.input !== "string") {
      const observedTurnCount = this.session.turnCount;
      if (observedTurnCount !== undefined) {
        if (!Number.isInteger(observedTurnCount) || observedTurnCount < this.turnCount) {
          throw new LifecycleError("pi_invalid_turn_count", "Pi returned an invalid cumulative turn count");
        }
        this.turnCount = observedTurnCount;
      }
      return withRelayOutput(
        failed("pi_unsupported_input", "The Pi adapter accepts only plain-text input"),
        this.session.relay,
        false,
        this.turnCount,
      );
    }

    const relay = this.session.relay;
    if (
      durable !== undefined &&
      !(await durable.beginTurn(
        { requestId: context.request_id, invocationId: context.invocation_id },
        request.acknowledge_recovery === true,
      ))
    ) {
      // Denied before any model call; the runtime stays usable for an
      // acknowledged request. Acknowledgment never replays the earlier request.
      return withRelayOutput(
        failed(
          "session_recovery_required",
          "Earlier turn completion is uncertain. Inspect native and external state, then set acknowledge_recovery to continue.",
        ),
        relay,
        false,
        this.turnCount,
      );
    }
    let outcome: PiPromptOutcome;
    try {
      outcome = await this.session.prompt(request.input, context);
    } catch (error) {
      durable?.markUncertain();
      throw error;
    }
    const annotate = (result: AgentRunResult) => withRelayOutput(
      { ...result, ...(outcome.usage === undefined ? {} : { usage: outcome.usage }),
        ...(outcome.guard === undefined ? {} : { extensions: { ...result.extensions, tool_guard: outcome.guard } }) },
      relay, outcome.turnStarted, outcome.turnCount,
    );
    if (
      !Number.isInteger(outcome.turnCount) ||
      outcome.turnCount < this.turnCount ||
      (outcome.turnStarted ? outcome.turnCount === this.turnCount : outcome.turnCount !== this.turnCount)
    ) {
      durable?.markUncertain();
      throw new LifecycleError("pi_invalid_turn_count", "Pi returned an invalid cumulative turn count");
    }
    this.turnCount = outcome.turnCount;
    if (durable !== undefined) {
      try {
        durable.confirmIdentity();
      } catch (error) {
        this.unusable = true;
        throw error;
      }
      if (!(await durable.finishTurn())) {
        if (outcome.accepted && outcome.shutdownRequested) {
          this.unusable = true;
        }
        return annotate({
          ...failed(
            "session_recovery_required",
            "Native turn completion could not be confirmed. Inspect native and external state before explicitly continuing.",
          ),
          ...(outcome.text === undefined || outcome.text.length === 0 ? {} : { output: { response: outcome.text } }),
        });
      }
    }
    const trip = outcome.guard?.records.find(record => record !== null && typeof record === "object" && !Array.isArray(record) && record.verdict === "trip");
    if (trip !== undefined) {
      this.unusable = true;
      return annotate({ status: "failed", output: null,
        error: { code: "tool_guard_trip", message: "Tool guard tripped; runtime shutdown requested", retryable: false,
          extensions: { tool_guard: { ...(trip as JsonObject), shutdown_status: "pending" } } } });
    }
    if (!outcome.accepted) {
      return annotate(
        failed("pi_prompt_rejected", "Pi rejected the prompt before starting an agent run"),
      );
    }
    if (outcome.shutdownRequested || outcome.stopReason === "aborted") {
      if (outcome.shutdownRequested) {
        this.unusable = true;
      }
      return annotate(
        {
          status: "cancelled",
          output: null,
          error: {
            code: outcome.shutdownRequested ? "pi_extension_shutdown" : "pi_aborted",
            message: outcome.shutdownRequested
              ? "A Pi extension requested adapter shutdown"
              : "The Pi invocation was aborted",
            retryable: false,
          },
        },
      );
    }
    if (outcome.stopReason === "error") {
      return annotate(
        failed("pi_model_error", outcome.errorMessage || "The Pi model invocation failed"),
      );
    }
    if (outcome.text === undefined || outcome.text.length === 0) {
      return annotate(
        failed("pi_no_assistant_response", "Pi completed without a final assistant text response"),
      );
    }
    return annotate(
      { status: "succeeded", output: { response: outcome.text } },
    );
  }

  async check(level: CheckLevel): Promise<AdapterCheckResult> {
    const session = this.session;
    const generation = this.generation;
    if (session === undefined) return {
      ...unobservedHealth("session_closed"), outcome: "failed", activity: "stopped",
    };
    if (this.stopping) return unobservedHealth("observation_changed");
    if (this.unusable && level !== "live") return {
      ...unobservedHealth("endpoint_unavailable"), outcome: "failed",
    };
    const result = await session.check(level);
    return this.session === session && this.generation === generation && !this.stopping
      ? result : unobservedHealth("observation_changed");
  }

  async stop(options?: AdapterStopOptions): Promise<void> {
    const session = this.session;
    if (session !== undefined) {
      this.stopping = true;
      this.generation += 1;
      let failure: unknown;
      try {
        await session.stop(options);
      } catch (error) {
        failure = error;
      }
      try {
        await session.relay?.stop();
      } catch (error) {
        if (failure === undefined) {
          failure = error;
        } else if (error instanceof LifecycleError) {
          failure = new LifecycleError(error.code, "Pi session and NeMo Relay cleanup failed", {
            retryable: error.retryable,
            metadata: {
              ...error.metadata,
              session_error: failure instanceof Error ? failure.message : String(failure),
            },
          });
        } else {
          failure = new AggregateError([failure, error], "Pi session and NeMo Relay cleanup failed");
        }
      }
      if (failure !== undefined) {
        this.unusable = true;
        // Retain the handle so a host retry can reach Relay cleanup that failed,
        // but prevent another invocation from reaching a disposed Pi session.
        throw failure;
      }
      this.session = undefined;
      this.unusable = false;
    }
  }
}
