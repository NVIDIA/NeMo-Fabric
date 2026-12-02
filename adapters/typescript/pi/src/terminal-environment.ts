// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The runtime's environment for Pi's terminal UI. A terminal UI runs Pi itself, in a
// process a person starts, so it doesn't inherit the runtime's environment.env or the
// model key the way the Hermes and OpenClaw backends do. While the runtime runs, this
// server hands both to the terminal UI's launch helper over an owner-only Unix socket,
// so they reach the terminal UI from memory and are never written to disk; the
// launcher stays free of secrets. Stop closes the socket before it closes terminal UIs.

import { chmod, mkdtemp, rm } from "node:fs/promises";
import { createServer, type Server } from "node:net";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";

import { LifecycleError, type AdapterStartInput } from "nemo-fabric-adapters-common";

import { RELAY_ENV_NAMES } from "./relay.js";

/** Variables the launcher sets for its own Pi process; the runtime's environment never overrides them. */
export const LAUNCHER_ENV_NAMES: ReadonlySet<string> = new Set([
  "PI_CODING_AGENT_DIR",
  "PI_CODING_AGENT_SESSION_DIR",
  "PI_OFFLINE",
  "PI_SKIP_VERSION_CHECK",
  "PI_TELEMETRY",
  ...RELAY_ENV_NAMES,
]);

/** The private directory that holds a runtime's environment socket. */
const SOCKET_DIRECTORY_PREFIX = "nemo-fabric-pi-tui-";
const SOCKET_NAME = "env.sock";

/**
 * What a terminal UI gets from the runtime: its environment.env and the model key under
 * its api_key_env name, as the embedded SDK session resolves them, without the variables
 * the launcher controls.
 */
export function terminalEnvironment(input: AdapterStartInput, apiKeyEnv: string): Record<string, string> {
  const runtime = input.runtimeContext.environment.env ?? {};
  const environment: Record<string, string> = {};
  for (const [name, value] of Object.entries(runtime)) {
    if (!LAUNCHER_ENV_NAMES.has(name)) environment[name] = value;
  }
  const key = runtime[apiKeyEnv] ?? process.env[apiKeyEnv];
  if (key !== undefined && key.length > 0 && !LAUNCHER_ENV_NAMES.has(apiKeyEnv)) environment[apiKeyEnv] = key;
  return environment;
}

/**
 * Serves one runtime's terminal environment. Each connection receives
 * `{"version":1,"env":{...}}` followed by a newline, and the server closes it.
 * The socket lives in a private temporary directory: Unix socket paths are short,
 * and the runtime directory under the artifact root can be long.
 */
export class PiTerminalEnvironmentServer {
  readonly socketPath: string;
  private readonly server: Server;
  private closed = false;

  private constructor(socketPath: string, server: Server) {
    this.socketPath = socketPath;
    this.server = server;
  }

  static async start(environment: Readonly<Record<string, string>>): Promise<PiTerminalEnvironmentServer> {
    const payload = `${JSON.stringify({ version: 1, env: environment })}\n`;
    let directory: string | undefined;
    try {
      // mkdtemp creates the directory owner-only (0700); the socket is 0600 inside it.
      directory = await mkdtemp(join(tmpdir(), SOCKET_DIRECTORY_PREFIX));
      const socketPath = join(directory, SOCKET_NAME);
      const server = createServer((socket) => {
        socket.on("error", () => undefined);
        socket.end(payload);
      });
      await new Promise<void>((resolve, reject) => {
        server.once("error", reject);
        server.listen(socketPath, () => {
          server.off("error", reject);
          resolve();
        });
      });
      server.unref();
      await chmod(socketPath, 0o600);
      return new PiTerminalEnvironmentServer(socketPath, server);
    } catch (error) {
      if (directory !== undefined) await rm(directory, { recursive: true, force: true }).catch(() => undefined);
      throw new LifecycleError("pi_terminal_unavailable", "Pi's terminal environment socket could not be opened", {
        metadata: { cause: error instanceof Error ? error.message : String(error) },
      });
    }
  }

  /** Stop answering, then remove the socket and its directory. */
  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    await new Promise<void>((resolve) => this.server.close(() => resolve()));
    await removeSocketDirectory(this.socketPath);
  }
}

/**
 * Remove a terminal environment socket's private directory, as a runtime that ended
 * without stop can leave it. Only a path this module created is removed.
 */
export async function removeSocketDirectory(socketPath: unknown): Promise<void> {
  if (typeof socketPath !== "string" || basename(socketPath) !== SOCKET_NAME) return;
  const directory = dirname(socketPath);
  if (!basename(directory).startsWith(SOCKET_DIRECTORY_PREFIX)) return;
  await rm(directory, { recursive: true, force: true });
}
