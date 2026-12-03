// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A runtime with sdk.enabled false. It writes the runtime's Pi configuration for
// the native interfaces and runs no embedded session, so it never takes a
// prompt. With Relay enabled it still runs the gateway for the interfaces' turns.
// Configured settings that only the SDK path honors have no effect here, so
// startup logs a warning for each one it finds, rather than refusing the
// config: switching between the SDK and the terminal TUI needs no config change.

import type { AdapterCheckResult, CheckLevel, CheckSource } from "nemo-fabric-adapter-contract";
import { LifecycleError, unobservedHealth, type AdapterStartInput } from "nemo-fabric-adapters-common";

import {
  loadAgentDirectoryModels,
  preparePiConfiguration,
  type PiNativeConfiguration,
  type PiSdkModules,
} from "./native-configuration.js";
import { atofStreamSinkNames } from "./relay-config.js";
import { PiRelayFactory, type PiRelayControllerFactory, type PiRelayRuntime } from "./relay.js";
import type { PiPromptOutcome, PiSessionFactory, PiSessionHandle } from "./runtime.js";

class PiNativeOnlyHandle implements PiSessionHandle {
  readonly configuration: PiNativeConfiguration;
  readonly turnCount = 0;
  readonly relay?: PiRelayRuntime;
  private readonly pi: PiSdkModules;
  private readonly expectedModel: { id: string; provider: string };
  private stopped = false;

  constructor(configuration: PiNativeConfiguration, pi: PiSdkModules,
    expectedModel: { id: string; provider: string }, relay?: PiRelayRuntime) {
    this.configuration = configuration;
    this.relay = relay;
    this.pi = pi;
    this.expectedModel = expectedModel;
  }

  async prompt(): Promise<PiPromptOutcome> {
    // PiAdapterRuntime answers pi_sdk_disabled before it reaches the handle.
    throw new LifecycleError("pi_sdk_disabled", "Embedded Pi SDK execution is disabled");
  }

  async check(level: CheckLevel): Promise<AdapterCheckResult> {
    if (this.stopped) return { ...unobservedHealth("session_closed"), outcome: "failed", activity: "stopped" };
    const source: CheckSource = level === "live" ? "fabric.adapter.liveness"
      : level === "active" ? "fabric.adapter.interface" : "fabric.adapter.readiness";
    const observed_at = new Date().toISOString();
    if (level === "ready" && !(await this.modelResolves())) {
      return { outcome: "failed", reason_code: "health_failed", activity: "unknown", source, observed_at };
    }
    return { outcome: "passed", reason_code: null, activity: "unknown", source, observed_at };
  }

  /** Whether the selected model resolves from models.json as it is now, as a new terminal UI reads it. */
  private async modelResolves(): Promise<boolean> {
    try {
      const models = await loadAgentDirectoryModels(this.pi, this.configuration.agentDir);
      return models.getError() === undefined
        && models.getModel(this.expectedModel.provider, this.expectedModel.id) !== undefined;
    } catch {
      return false;
    }
  }

  async stop(): Promise<void> {
    this.stopped = true;
  }
}

/** The Relay ATOF sink that the Python SDK adds for `start_runtime(..., streaming=True)`. */
export const FABRIC_STREAM_SINK = "nemo-fabric-stream";

/**
 * Configured settings that only the embedded SDK session honors, each as the warning a
 * native-only runtime logs. Everything else in FabricConfig reaches the terminal TUI
 * through the agent directory and the launcher.
 */
export function sdkOnlySettings(relay: PiRelayRuntime | undefined): string[] {
  const warnings: string[] = [];
  if (relay?.pluginConfig !== undefined && atofStreamSinkNames(relay.pluginConfig).includes(FABRIC_STREAM_SINK)) {
    // The collector correlates records with invocations; terminal TUI turns aren't invocations.
    warnings.push(
      `the Relay ATOF sink ${FABRIC_STREAM_SINK} (start_runtime(..., streaming=True)) can receive terminal TUI ` +
      "records, but sdk.enabled is false, so no invocation delivers them through invoke_stream()",
    );
  }
  return warnings;
}

export class PiNativeOnlySessionFactory implements PiSessionFactory {
  private readonly relayFactory: PiRelayControllerFactory;

  constructor(relayFactory: PiRelayControllerFactory = new PiRelayFactory()) {
    this.relayFactory = relayFactory;
  }

  async create(input: AdapterStartInput): Promise<PiSessionHandle> {
    const { pi, configuration, model } = await preparePiConfiguration(input);
    const relay = await this.relayFactory.start(input, { api: model.api, baseUrl: model.baseUrl });
    for (const warning of sdkOnlySettings(relay)) {
      process.stderr.write(`Pi warning: ${warning}\n`);
    }
    return new PiNativeOnlyHandle(configuration, pi, { id: model.id, provider: model.provider }, relay);
  }
}
