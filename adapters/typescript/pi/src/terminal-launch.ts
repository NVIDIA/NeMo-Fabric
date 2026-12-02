// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The launch helper the terminal launcher execs: `node terminal-launch.js <tui.json>
// <pi cli> [pi arguments...]`. It reads the runtime's attachment file, fetches the
// runtime's environment (environment.env and the model key) over the runtime's
// owner-only socket, adds it to its own environment in memory, and then runs the `pi`
// CLI in this same process, so the terminal UI keeps this process's PID. It holds
// nothing on disk.

import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

import { fetchTerminalEnvironment, isRecord } from "./terminal-client.js";

function unavailable(): never {
  process.stderr.write(
    "This NeMo Fabric runtime is not running, or its terminal environment is unavailable.\n",
  );
  process.exit(1);
}

const [descriptorPath, cli, ...args] = process.argv.slice(2);
if (descriptorPath === undefined || cli === undefined) unavailable();

let environment: Record<string, string>;
try {
  const descriptor: unknown = JSON.parse(readFileSync(descriptorPath, "utf8"));
  if (!isRecord(descriptor) || typeof descriptor.env_socket !== "string") unavailable();
  environment = await fetchTerminalEnvironment(descriptor.env_socket);
} catch {
  unavailable();
}

// The runtime's values win for its names, so the terminal UI runs with the configuration
// the SDK session uses; everything else comes from the person's shell.
Object.assign(process.env, environment);
// The pi CLI runs main(process.argv.slice(2)) when it loads.
process.argv = [process.argv[0]!, cli, ...args];
await import(pathToFileURL(cli).href);
