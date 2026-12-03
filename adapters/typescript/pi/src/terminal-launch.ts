// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The launch helper the terminal launcher execs: `node terminal-launch.js <tui.json>
// <runtime id> <pi cli> [pi arguments...]`. It registers this process with the runtime,
// reads the runtime's attachment file and checks it belongs to that runtime, fetches the
// runtime's environment (environment.env and the model key) over the runtime's
// owner-only socket, and replaces itself with `node <pi cli> [pi arguments...]` under
// that environment. execve keeps the PID and
// the process identity, so the terminal UI's supervisor keeps the same registration,
// and Node reads startup variables such as NODE_OPTIONS and NODE_EXTRA_CA_CERTS as it
// would for the SDK session's process. No secret is written to disk.

import { mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { pathToFileURL } from "node:url";

import { fetchTerminalEnvironment, isRecord, ownProcessIdentity } from "./terminal-client.js";

const [descriptorPath, runtimeId, cli, ...args] = process.argv.slice(2);
let registration: string | undefined;

function unavailable(reason: string): never {
  if (registration !== undefined) {
    try {
      rmSync(registration, { force: true });
    } catch {
      // Stop drops a registration whose process is gone.
    }
  }
  // Only a reason code: an error message could quote part of a response.
  process.stderr.write(
    `This NeMo Fabric runtime is not running, or its terminal environment is unavailable (${reason}).\n`,
  );
  process.exit(1);
}

function reasonOf(error: unknown): string {
  const code = (error as NodeJS.ErrnoException | undefined)?.code;
  if (typeof code === "string") return code;
  return error instanceof SyntaxError ? "invalid response" : "error";
}

if (descriptorPath === undefined || runtimeId === undefined || cli === undefined) unavailable("usage");

// Register before fetching the environment. Stop closes the environment socket before it
// scans registrations, so any process that obtained the runtime's environment is
// registered by then, however long it pauses before Pi starts; one that fetches later
// finds the socket closed and never starts Pi.
const identity = ownProcessIdentity();
if (identity.length === 0) unavailable("no process identity");
try {
  const clients = join(dirname(descriptorPath), "tui.clients");
  mkdirSync(clients, { recursive: true, mode: 0o700 });
  registration = join(clients, String(process.pid));
  // Written whole, then renamed into place: a registration never holds a partial identity.
  const staging = `${registration}.tmp`;
  writeFileSync(staging, identity, { mode: 0o600 });
  renameSync(staging, registration);
} catch (error) {
  unavailable(`registration ${reasonOf(error)}`);
}

let socketPath: string;
try {
  const descriptor: unknown = JSON.parse(readFileSync(descriptorPath, "utf8"));
  if (!isRecord(descriptor) || typeof descriptor.env_socket !== "string") unavailable("no env_socket");
  // With runtime.keep_state, a later runtime of the agent publishes tui.json at the same
  // path; this launcher's arguments belong to the runtime that wrote it.
  if (descriptor.runtime_id !== runtimeId) unavailable("another runtime");
  socketPath = descriptor.env_socket;
} catch (error) {
  unavailable(error instanceof SyntaxError ? "invalid tui.json" : reasonOf(error));
}

let environment: Record<string, string>;
try {
  environment = await fetchTerminalEnvironment(socketPath);
} catch (error) {
  unavailable(reasonOf(error));
}

// The runtime's values win for its names, so the terminal UI runs with the configuration
// the SDK session uses; everything else comes from the person's shell.
// A null-prototype map keeps every name, including "__proto__", as an own key.
const merged = Object.create(null) as Record<string, string>;
for (const [name, value] of Object.entries(process.env)) {
  if (value !== undefined) merged[name] = value;
}
for (const [name, value] of Object.entries(environment)) merged[name] = value;

if (typeof process.execve === "function") {
  // As the launcher's exec did: a fresh Node, same PID, with the merged environment.
  process.execve(process.execPath, [process.execPath, cli, ...args], merged);
} else {
  // Without execve, run the CLI in this process; startup-only Node variables don't apply.
  Object.assign(process.env, environment);
  // The pi CLI runs main(process.argv.slice(2)) when it loads.
  process.argv = [process.argv[0]!, cli, ...args];
  await import(pathToFileURL(cli).href);
}
