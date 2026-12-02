// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The terminal launch helper's side of the runtime's environment socket. It uses only
// Node built-ins, so the helper loads nothing else before it starts Pi.

import { connect } from "node:net";

const FETCH_TIMEOUT_MS = 5_000;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Read `{"version":1,"env":{...}}` from the runtime's environment socket. */
export function fetchTerminalEnvironment(socketPath: string, timeoutMs = FETCH_TIMEOUT_MS): Promise<Record<string, string>> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    const socket = connect(socketPath);
    const timer = setTimeout(() => {
      socket.destroy();
      reject(new Error("timed out"));
    }, timeoutMs);
    socket.on("data", (chunk: Buffer) => chunks.push(chunk));
    socket.on("error", (error) => {
      clearTimeout(timer);
      reject(error);
    });
    socket.on("end", () => {
      clearTimeout(timer);
      try {
        const message: unknown = JSON.parse(Buffer.concat(chunks).toString("utf8"));
        if (!isRecord(message) || message.version !== 1 || !isRecord(message.env)) {
          throw new Error("unexpected response");
        }
        // A null-prototype map keeps every name, including "__proto__", as an own key.
        const environment = Object.create(null) as Record<string, string>;
        for (const [name, value] of Object.entries(message.env)) {
          if (typeof value !== "string") throw new Error("unexpected response");
          environment[name] = value;
        }
        resolve(environment);
      } catch (error) {
        reject(error);
      }
    });
  });
}

export { isRecord };
