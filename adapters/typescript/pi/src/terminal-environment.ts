// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The runtime's environment for Pi's terminal UI. A terminal UI runs Pi itself, in a
// process a person starts, so it doesn't inherit the runtime's environment.env or the
// model key the way the Hermes and OpenClaw backends do. While the runtime runs, this
// server hands both to the terminal UI's launch helper over an owner-only Unix socket,
// so they reach the terminal UI from memory and are never written to disk; the
// launcher stays free of secrets. Stop closes the socket before it closes terminal UIs.

import { chmod, lstat, mkdtemp, readdir, rm } from "node:fs/promises";
import { createServer, type Server, type Socket } from "node:net";
import { tmpdir } from "node:os";
import { basename, dirname, isAbsolute, join } from "node:path";

import type { AgentConfig } from "nemo-fabric-adapter-contract";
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

/** Variables that describe the person's terminal; the person's shell keeps them. */
export const TERMINAL_ENV_NAMES: ReadonlySet<string> = new Set([
  "TERM",
  "COLORTERM",
  "COLUMNS",
  "LINES",
  "TERM_PROGRAM",
  "TERM_PROGRAM_VERSION",
]);

/** The private directory that holds a runtime's environment socket. */
const SOCKET_DIRECTORY_PREFIX = "nemo-fabric-pi-tui-";
const SOCKET_NAME = "env.sock";
/** Linux limits a Unix socket path to 107 bytes; keep well inside it. */
const SOCKET_PATH_MAX_BYTES = 100;
/** How long a client may hold a connection before the server drops it. */
const CONNECTION_TIMEOUT_MS = 5_000;

const ENV_REFERENCE = /\$\{([A-Za-z_][A-Za-z0-9_]*)\}/gu;

/** The variables MCP HTTP headers reference, which the SDK session resolves from the runtime's environment. */
export function mcpHeaderVariables(config: AgentConfig): string[] {
  const names = new Set<string>();
  for (const server of Object.values(config.mcp?.servers ?? {})) {
    for (const value of Object.values(server.custom_headers ?? {})) {
      for (const match of String(value).matchAll(ENV_REFERENCE)) names.add(match[1]!);
    }
  }
  return [...names];
}

/**
 * What a terminal UI gets from the runtime: its environment.env, plus the model key and
 * the variables MCP headers reference, which the SDK session also looks up in the
 * adapter's own environment. The variables the launcher controls, and those that
 * describe the person's terminal, are left out.
 */
export function terminalEnvironment(input: AdapterStartInput, apiKeyEnv: string): Record<string, string> {
  const runtime = input.runtimeContext.environment.env ?? {};
  // A null-prototype map keeps every name, including "__proto__", as an own key.
  const environment: Record<string, string> = Object.assign(Object.create(null) as Record<string, string>, runtime);
  const key = runtime[apiKeyEnv] ?? process.env[apiKeyEnv];
  if (key !== undefined && key.length > 0) environment[apiKeyEnv] = key;
  for (const name of mcpHeaderVariables(input.config)) {
    // As the SDK session expands them: the runtime's value, else the adapter's, empty included.
    const value = Object.hasOwn(runtime, name) ? runtime[name] : process.env[name];
    if (value !== undefined) environment[name] = value;
  }
  for (const name of Object.keys(environment)) {
    if (LAUNCHER_ENV_NAMES.has(name) || TERMINAL_ENV_NAMES.has(name)) delete environment[name];
  }
  return environment;
}

/** A private directory for the socket, short enough for a Unix socket path. */
async function socketDirectory(): Promise<string> {
  const directory = await mkdtemp(join(tmpdir(), SOCKET_DIRECTORY_PREFIX));
  if (Buffer.byteLength(join(directory, SOCKET_NAME)) <= SOCKET_PATH_MAX_BYTES) return directory;
  // A long TMPDIR: fall back to /tmp.
  await rm(directory, { recursive: true, force: true });
  return mkdtemp(join("/tmp", SOCKET_DIRECTORY_PREFIX));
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
  private readonly connections: Set<Socket>;
  private closing: Promise<void> | undefined;
  private removed = false;

  private constructor(socketPath: string, server: Server, connections: Set<Socket>) {
    this.socketPath = socketPath;
    this.server = server;
    this.connections = connections;
  }

  static async start(environment: Readonly<Record<string, string>>): Promise<PiTerminalEnvironmentServer> {
    const payload = `${JSON.stringify({ version: 1, env: environment })}\n`;
    const connections = new Set<Socket>();
    let directory: string | undefined;
    let server: Server | undefined;
    try {
      // mkdtemp creates the directory owner-only (0700); the socket is 0600 inside it.
      directory = await socketDirectory();
      const socketPath = join(directory, SOCKET_NAME);
      server = createServer((socket) => {
        connections.add(socket);
        socket.on("close", () => connections.delete(socket));
        socket.on("error", () => undefined);
        // A client that never reads or closes can't hold the connection, or stop, open.
        socket.setTimeout(CONNECTION_TIMEOUT_MS, () => socket.destroy());
        socket.end(payload);
      });
      const listening = server;
      await new Promise<void>((resolve, reject) => {
        listening.once("error", reject);
        listening.listen(socketPath, () => {
          listening.off("error", reject);
          resolve();
        });
      });
      listening.on("error", (error) => {
        process.stderr.write(`Pi terminal environment socket error: ${error.message}\n`);
      });
      listening.unref();
      await chmod(socketPath, 0o600);
      return new PiTerminalEnvironmentServer(socketPath, listening, connections);
    } catch (error) {
      for (const socket of connections) socket.destroy();
      if (server?.listening === true) server.close();
      if (directory !== undefined) await rm(directory, { recursive: true, force: true }).catch(() => undefined);
      throw new LifecycleError("pi_terminal_unavailable", "Pi's terminal environment socket could not be opened", {
        metadata: { cause: error instanceof Error ? error.message : String(error) },
      });
    }
  }

  /** Stop answering, drop open connections, then remove the socket and its directory. */
  async close(): Promise<void> {
    if (this.closing === undefined) {
      // close() refuses new connections at once; its callback waits for open ones, so drop them.
      this.closing = new Promise<void>((resolve) => this.server.close(() => resolve()));
      for (const socket of this.connections) socket.destroy();
    }
    await this.closing;
    if (!this.removed) {
      await removeSocketDirectory(this.socketPath);
      this.removed = true;
    }
  }
}

/**
 * Remove a terminal environment socket's private directory, as a runtime that ended
 * without stop can leave it. It removes only an absolute path this module created: a
 * directory named for it, owned by this user, holding nothing but the socket. Removal
 * is best effort: a failure is reported, never thrown, so it can't block a start.
 */
export async function removeSocketDirectory(socketPath: unknown): Promise<void> {
  if (typeof socketPath !== "string" || !isAbsolute(socketPath) || basename(socketPath) !== SOCKET_NAME) return;
  const directory = dirname(socketPath);
  if (!basename(directory).startsWith(SOCKET_DIRECTORY_PREFIX)) return;
  try {
    const info = await lstat(directory);
    if (!info.isDirectory() || (process.getuid !== undefined && info.uid !== process.getuid())) return;
    const entries = await readdir(directory);
    if (entries.some((entry) => entry !== SOCKET_NAME)) return;
    await rm(directory, { recursive: true, force: true });
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return;
    process.stderr.write(
      `Pi warning: the terminal environment socket directory ${directory} could not be removed: ` +
      `${(error as NodeJS.ErrnoException).code ?? "error"}\n`,
    );
  }
}
