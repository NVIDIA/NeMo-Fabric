// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The runtime's Pi agent directory: Pi's own configuration files, written from
// what the adapter resolved from FabricConfig. The embedded SDK session loads its
// settings, model catalog, MCP servers and system prompt from these files, and
// Pi's terminal UI reads the same files, so both run on one configuration.
// models.json names the model key's environment variable, and the SDK session
// supplies the key in memory. mcp.json holds the configured MCP servers as
// FabricConfig gives them, including any literal stdio env values, so every file
// is owner-only. Without the terminal interface or runtime.keep_state the
// directory is temporary and stop removes it.
// With runtime.keep_state, every runtime of the agent uses the same directory, so
// each start rewrites these files from FabricConfig and removes the ones it no
// longer configures; files Pi writes itself stay, except a login auth.json holds
// for the configured provider, which the runtime's key replaces.

import { chmod, mkdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";

import type { JsonObject } from "nemo-fabric-adapter-contract";
import type { AdapterStartInput } from "nemo-fabric-adapters-common";

import type { PiNativeConfiguration } from "./native-configuration.js";

/**
 * The agent's state folder (`RuntimeContext.state_dir`) with runtime.keep_state, as the
 * Hermes adapter uses it for its home; otherwise `<artifact root>/.fabric/pi/runtimes/<runtime-id>`,
 * as the other adapters' native state uses.
 */
export function runtimeDirectory(input: AdapterStartInput): string {
  const stateDir = input.runtimeContext.state_dir;
  if (typeof stateDir === "string" && stateDir.length > 0) return resolve(stateDir);
  const root = input.runtimeContext.artifacts.root;
  const artifactRoot =
    // An unset or empty root is <base_dir>/artifacts, as the Hermes adapter resolves it.
    root === undefined || root === null || String(root).length === 0
      ? resolve(input.baseDir, "artifacts")
      : resolve(input.baseDir, String(root));
  return join(artifactRoot, ".fabric", "pi", "runtimes", input.runtimeContext.runtime_id);
}

/** Whether the runtime keeps its Pi directory across runtimes of the agent (runtime.keep_state). */
export function keepsState(input: AdapterStartInput): boolean {
  const stateDir = input.runtimeContext.state_dir;
  return typeof stateDir === "string" && stateDir.length > 0;
}

/** The Pi agent directory (PI_CODING_AGENT_DIR) inside a runtime directory. */
export function agentDirectory(runtimeDir: string): string {
  return join(runtimeDir, "pi-agent");
}

/** Pi's session directory (PI_CODING_AGENT_SESSION_DIR) inside a runtime directory. */
export function sessionDirectory(runtimeDir: string): string {
  return join(runtimeDir, "pi-sessions");
}

export function piSettings(configuration: PiNativeConfiguration): JsonObject {
  return {
    defaultProvider: configuration.provider,
    defaultModel: String(configuration.model.id),
    // Only agent-directory settings can set this; project files stay untrusted.
    defaultProjectTrust: "never",
    // Cache warming can finish outside a prompt and omit aborted refresh usage.
    cacheWarming: "off",
    compaction: { reserveTokens: configuration.compactionReserveTokens },
    enableInstallTelemetry: false,
    packages: [],
  };
}

export function piModels(configuration: PiNativeConfiguration): JsonObject {
  return {
    providers: {
      [configuration.provider]: {
        // Keep the endpoint at provider scope so Relay can redirect it without a
        // per-model baseUrl taking precedence over the extension's provider override.
        ...(configuration.baseUrl === undefined ? {} : { baseUrl: configuration.baseUrl }),
        // Pi resolves the reference when a process starts; the file holds no secret.
        apiKey: `\${${configuration.apiKeyEnv}}`,
        models: [configuration.model as JsonObject],
      },
    },
  };
}

/** Create an owner-only directory if it is missing, and return its path. */
export async function privateDirectory(path: string): Promise<string> {
  await mkdir(path, { recursive: true, mode: 0o700 });
  return path;
}

async function writePrivate(path: string, contents: string): Promise<void> {
  await writeFile(path, contents, { mode: 0o600 });
  // writeFile applies the mode only to a new file; Pi may have recreated one in a kept directory.
  await chmod(path, 0o600);
}

/**
 * Remove the login that Pi's auth.json saved for the configured provider, such as one a
 * terminal UI's /login stored in a kept directory. Pi's terminal UI prefers a saved login to
 * the key models.json names, so it would otherwise use another key than the SDK session,
 * which never reads auth.json. Logins for other providers stay; a file Pi can't parse is
 * left as it is, because Pi ignores it too.
 */
async function removeSavedLogin(directory: string, provider: string): Promise<void> {
  const path = join(directory, "auth.json");
  let saved: unknown;
  try {
    saved = JSON.parse((await readFile(path, "utf8")).replace(/^﻿/, ""));
  } catch (error) {
    if (error instanceof SyntaxError || (error as NodeJS.ErrnoException).code === "ENOENT") return;
    throw error;
  }
  if (saved === null || typeof saved !== "object" || Array.isArray(saved) || !Object.hasOwn(saved, provider)) return;
  const { [provider]: _removed, ...logins } = saved as Record<string, unknown>;
  // Replace the file in one step, so a reader never sees it half-written.
  const staging = `${path}.fabric-${process.pid}`;
  await writePrivate(staging, `${JSON.stringify(logins, null, 2)}\n`);
  await rename(staging, path);
}

/** Write Pi's configuration files for the runtime. */
export async function writeAgentDirectory(configuration: PiNativeConfiguration): Promise<void> {
  const directory = configuration.agentDir;
  await mkdir(directory, { recursive: true, mode: 0o700 });
  await removeSavedLogin(directory, configuration.provider);
  await writePrivate(join(directory, "settings.json"), `${JSON.stringify(piSettings(configuration), null, 2)}\n`);
  await writePrivate(join(directory, "models.json"), `${JSON.stringify(piModels(configuration), null, 2)}\n`);
  // A kept directory can hold an earlier runtime's optional files; this runtime doesn't inherit them.
  // Only Pi's terminal UI reads mcp.json; the SDK session gets its MCP servers in memory.
  if (configuration.terminal && Object.keys(configuration.mcpServers).length > 0) {
    await writePrivate(
      join(directory, "mcp.json"),
      `${JSON.stringify({ mcpServers: configuration.mcpServers }, null, 2)}\n`,
    );
  } else {
    await rm(join(directory, "mcp.json"), { force: true });
  }
  // Pi appends <agent dir>/APPEND_SYSTEM.md to the system prompt. FabricConfig never writes
  // one, so a copy left in a kept directory doesn't reach later runtimes.
  await rm(join(directory, "APPEND_SYSTEM.md"), { force: true });
  if (configuration.systemPrompt !== undefined) {
    // Pi replaces its default system prompt with <agent dir>/SYSTEM.md.
    await writePrivate(join(directory, "SYSTEM.md"), configuration.systemPrompt);
  } else {
    await rm(join(directory, "SYSTEM.md"), { force: true });
  }
}
