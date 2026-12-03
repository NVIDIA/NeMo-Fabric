// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ChildProcess } from "node:child_process";
import { realpath, stat } from "node:fs/promises";
import { dirname, isAbsolute, join, resolve } from "node:path";

import { LifecycleError, type AdapterStartInput } from "nemo-fabric-adapters-common";
import type { JsonObject } from "nemo-fabric-adapter-contract";

import {
  collectRelayArtifacts,
  hasRelayAtifOverrides,
  readRelayPluginConfig,
  normalizeRelayOutputDirs,
  prepareRelayAtifMatchers,
  type RelayArtifact,
  type RelayAtifMatcher,
  type RelayPluginConfig,
  writeRelayConfigs,
} from "./relay-config.js";
import {
  findAvailableTcpPort,
  relayCliContract,
  resolveRelayCommand,
  startRelayGateway,
  stopRelayGateway,
  type RelayGatewayLaunch,
  type RelayCliContract,
} from "./relay-gateway.js";
import { relayHttpModelConfig, validateRelayModelEndpoint } from "./relay-http.js";

const RELAY_INSTALL_COMMAND =
  'Install "nemo-relay-cli-bin>=0.9.0,<0.12.0" and ensure nemo-relay is on PATH';
const RELAY_EXTENSION_REMEDIATION =
  "set harness.settings.relay_extension_path to the Pi extension file or package directory from the installed NeMo Relay CLI release";
/** The variables the Relay Pi extension reads; a process that loads it sets or clears each one. */
export const RELAY_ENV_NAMES = [
  "NEMO_RELAY_PI_COMMAND",
  "NEMO_RELAY_PI_GATEWAY_URL",
  "NEMO_RELAY_PI_OPENAI_UPSTREAM",
  "NEMO_RELAY_PI_ANTHROPIC_UPSTREAM",
] as const;
let relayEnvironmentActive = false;

export interface PiRelayModel {
  api: string;
  baseUrl: string;
}

export interface PiRelayControllerFactory {
  start(input: AdapterStartInput, model: PiRelayModel): Promise<PiRelayRuntime | undefined>;
}

export interface PiRelayDependencies {
  resolveCommand: typeof resolveRelayCommand;
  checkContract: typeof relayCliContract;
  loadPluginConfig: typeof readRelayPluginConfig;
  writeConfigs: typeof writeRelayConfigs;
  findPort: typeof findAvailableTcpPort;
  startGateway: typeof startRelayGateway;
  stopGateway: typeof stopRelayGateway;
}

function relayEnabled(input: AdapterStartInput): boolean {
  return input.runtimeContext.telemetry?.relay_enabled === true;
}

function relayExtensionSetting(input: AdapterStartInput): string | undefined {
  const value = input.config.harness?.settings?.relay_extension_path;
  return typeof value === "string" && value.length > 0 ? value : undefined;
}

function relayErrorMetadata(error: unknown, metadata: JsonObject = {}): JsonObject {
  return {
    ...metadata,
    relay_error: error instanceof Error ? error.message : String(error),
  };
}

export async function resolveRelayExtensionPath(input: AdapterStartInput): Promise<string> {
  const configured = relayExtensionSetting(input);
  if (configured === undefined) {
    throw new LifecycleError(
      "pi_relay_extension_not_found",
      `The NeMo Relay Pi extension path is required; ${RELAY_EXTENSION_REMEDIATION}`,
    );
  }
  try {
    const workspace = resolve(input.runtimeContext.environment.workspace ?? input.baseDir);
    const candidate = await realpath(isAbsolute(configured) ? configured : resolve(workspace, configured));
    const info = await stat(candidate);
    if (!info.isFile() && !info.isDirectory()) {
      throw new Error("not a file or directory");
    }
    return candidate;
  } catch (error) {
    throw new LifecycleError(
      "pi_relay_extension_not_found",
      `The configured NeMo Relay Pi extension could not be read; ${RELAY_EXTENSION_REMEDIATION}`,
      { metadata: relayErrorMetadata(error, { configured_path: configured }) },
    );
  }
}

function relayWorkingDirectory(input: AdapterStartInput): string {
  return resolve(input.runtimeContext.environment.workspace ?? input.baseDir);
}

function reserveRelayEnvironment(): () => void {
  if (relayEnvironmentActive) {
    throw new LifecycleError(
      "pi_relay_runtime_conflict",
      "Only one Relay-enabled Pi runtime can run in an adapter process",
    );
  }
  relayEnvironmentActive = true;
  let released = false;
  return () => {
    if (!released) {
      released = true;
      relayEnvironmentActive = false;
    }
  };
}

/** The variables the Relay Pi extension reads: the gateway, its command, and the model's upstream. */
function relayExtensionEnvironment(gatewayUrl: string, executable: string, model: PiRelayModel): Record<string, string> {
  const environment: Record<string, string> = {
    NEMO_RELAY_PI_COMMAND: executable,
    NEMO_RELAY_PI_GATEWAY_URL: gatewayUrl,
  };
  if (model.api === "openai-completions" || model.api === "openai-responses") {
    environment.NEMO_RELAY_PI_OPENAI_UPSTREAM = model.baseUrl;
  } else if (model.api === "anthropic-messages") {
    environment.NEMO_RELAY_PI_ANTHROPIC_UPSTREAM = model.baseUrl;
  }
  return environment;
}

function setRelayEnvironment(
  environment: Record<string, string>,
  releaseReservation: () => void,
): () => void {
  const previous = new Map<string, string | undefined>();
  for (const name of RELAY_ENV_NAMES) {
    previous.set(name, process.env[name]);
    delete process.env[name];
  }
  Object.assign(process.env, environment);
  let restored = false;
  return () => {
    if (restored) {
      return;
    }
    restored = true;
    try {
      for (const [name, value] of previous) {
        if (value === undefined) {
          delete process.env[name];
        } else {
          process.env[name] = value;
        }
      }
    } finally {
      releaseReservation();
    }
  };
}

export class PiRelayRuntime {
  readonly extensionPath: string;
  /** What the Relay Pi extension needs in another Pi process, such as the terminal TUI; no secrets. */
  readonly extensionEnvironment: Readonly<Record<string, string>>;
  readonly pluginConfig: RelayPluginConfig;
  readonly atifMatchers: RelayAtifMatcher[];
  private readonly child: ChildProcess;
  private readonly launch: RelayGatewayLaunch;
  private readonly pluginConfigPath: string;
  private readonly restoreEnvironment: () => void;
  private readonly stopGateway: typeof stopRelayGateway;
  private stopped = false;

  constructor(options: {
    extensionPath: string;
    extensionEnvironment?: Record<string, string>;
    pluginConfig: RelayPluginConfig;
    atifMatchers: RelayAtifMatcher[];
    child: ChildProcess;
    launch: RelayGatewayLaunch;
    pluginConfigPath: string;
    restoreEnvironment: () => void;
    stopGateway?: typeof stopRelayGateway;
  }) {
    this.extensionPath = options.extensionPath;
    this.extensionEnvironment = { ...(options.extensionEnvironment ?? {}) };
    this.pluginConfig = options.pluginConfig;
    this.atifMatchers = options.atifMatchers;
    this.child = options.child;
    this.launch = options.launch;
    this.pluginConfigPath = options.pluginConfigPath;
    this.restoreEnvironment = options.restoreEnvironment;
    this.stopGateway = options.stopGateway ?? stopRelayGateway;
  }

  async output(artifacts?: RelayArtifact[]): Promise<JsonObject> {
    return {
      relay_runtime: {
        enabled: true,
        emitter: "pi/nemo-relay",
        config_path: process.env.FABRIC_RELAY_CONFIG_PATH ?? null,
        gateway_config_path: this.launch.configPath,
        plugin_config_path: this.pluginConfigPath,
        gateway_url: this.launch.url,
        gateway_log_path: this.launch.logPath,
      },
      relay_artifacts: artifacts ?? (await collectRelayArtifacts(this.pluginConfig, this.atifMatchers)),
    };
  }

  async stop(): Promise<void> {
    if (this.stopped) {
      return;
    }
    try {
      await this.stopGateway(this.child);
      this.stopped = true;
      this.restoreEnvironment();
    } catch (error) {
      throw new LifecycleError("pi_relay_stop_failed", "NeMo Relay gateway failed to stop", {
        metadata: relayErrorMetadata(error, { gateway_log_path: this.launch.logPath }),
      });
    }
  }
}

export class PiRelayFactory implements PiRelayControllerFactory {
  private readonly dependencies: PiRelayDependencies;

  constructor(dependencies: Partial<PiRelayDependencies> = {}) {
    this.dependencies = {
      resolveCommand: resolveRelayCommand,
      checkContract: relayCliContract,
      loadPluginConfig: readRelayPluginConfig,
      writeConfigs: writeRelayConfigs,
      findPort: findAvailableTcpPort,
      startGateway: startRelayGateway,
      stopGateway: stopRelayGateway,
      ...dependencies,
    };
  }

  async start(input: AdapterStartInput, model: PiRelayModel): Promise<PiRelayRuntime | undefined> {
    if (!relayEnabled(input)) {
      return undefined;
    }

    validateRelayModelEndpoint(model);
    const releaseEnvironment = reserveRelayEnvironment();
    let restoreEnvironment: (() => void) | undefined;
    let started = false;
    try {
      const extensionPath = await resolveRelayExtensionPath(input);
      let executable: string;
      try {
        executable = await this.dependencies.resolveCommand(
          input.baseDir,
          process.env.FABRIC_NEMO_RELAY_COMMAND ??
            process.env.FABRIC_TEST_NEMO_RELAY_COMMAND ??
            "nemo-relay",
        );
      } catch (error) {
        throw new LifecycleError(
          "pi_relay_unavailable",
          `NeMo Relay CLI executable was not found. ${RELAY_INSTALL_COMMAND}`,
          { metadata: relayErrorMetadata(error) },
        );
      }
      let contract: RelayCliContract;
      try {
        contract = await this.dependencies.checkContract(executable);
      } catch (error) {
        throw new LifecycleError(
          "pi_relay_incompatible",
          `The installed NeMo Relay CLI is incompatible. ${RELAY_INSTALL_COMMAND}`,
          { metadata: relayErrorMetadata(error) },
        );
      }

      const gatewayConfig = relayHttpModelConfig(input.config.harness?.settings ?? {}, contract);
      let pluginConfig: RelayPluginConfig;
      let atifMatchers: RelayAtifMatcher[];
      let configPath: string;
      let pluginConfigPath: string;
      try {
        pluginConfig = await this.dependencies.loadPluginConfig();
        if (contract.version[0] === 0 && contract.version[1] < 11 && hasRelayAtifOverrides(pluginConfig)) {
          throw new LifecycleError(
            "pi_relay_atif_options_unsupported",
            `ATIF include_observed_events and include_llm_requests require NeMo Relay CLI >=0.11.0; the selected CLI is ${contract.version.join(".")}`,
          );
        }
        await normalizeRelayOutputDirs(pluginConfig, input);
        ({ configPath, pluginConfigPath } = await this.dependencies.writeConfigs(
          pluginConfig,
          gatewayConfig,
        ));
        atifMatchers = await prepareRelayAtifMatchers(pluginConfig);
      } catch (error) {
        if (error instanceof LifecycleError && error.code === "pi_relay_atif_options_unsupported") {
          throw error;
        }
        throw new LifecycleError(
          "pi_relay_configuration_failed",
          "NeMo Relay runtime configuration could not be prepared",
          { metadata: relayErrorMetadata(error) },
        );
      }

      const logPath = join(dirname(configPath), "gateway.log");
      let port: number;
      try {
        port = await this.dependencies.findPort();
      } catch (error) {
        throw new LifecycleError("pi_relay_start_failed", "NeMo Relay gateway failed to start", {
          metadata: relayErrorMetadata(error, { gateway_log_path: logPath }),
        });
      }
      const bind = `127.0.0.1:${port}`;
      const launch: RelayGatewayLaunch = {
        executable,
        configPath,
        bind,
        url: `http://${bind}`,
        logPath,
        ...(model.api === "openai-completions" || model.api === "openai-responses"
          ? { openaiBaseUrl: model.baseUrl }
          : {}),
        ...(model.api === "anthropic-messages" ? { anthropicBaseUrl: model.baseUrl } : {}),
      };
      let child: ChildProcess;
      try {
        child = await this.dependencies.startGateway(launch, relayWorkingDirectory(input));
      } catch (error) {
        throw new LifecycleError("pi_relay_start_failed", "NeMo Relay gateway failed to start", {
          metadata: relayErrorMetadata(error, { gateway_log_path: launch.logPath }),
        });
      }
      const extensionEnvironment = relayExtensionEnvironment(launch.url, executable, model);
      restoreEnvironment = setRelayEnvironment(extensionEnvironment, releaseEnvironment);
      const runtime = new PiRelayRuntime({
        extensionPath,
        extensionEnvironment,
        pluginConfig,
        atifMatchers,
        child,
        launch,
        pluginConfigPath,
        restoreEnvironment,
        stopGateway: this.dependencies.stopGateway,
      });
      started = true;
      return runtime;
    } finally {
      if (!started) {
        (restoreEnvironment ?? releaseEnvironment)();
      }
    }
  }
}
