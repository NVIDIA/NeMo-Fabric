// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { execFile, spawn } from "node:child_process";
import { mkdtemp, mkdir, readFile, readdir, realpath, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { promisify } from "node:util";

import { PiSdkSessionFactory } from "../dist/pi-sdk.js";
import { PiAdapterRuntime } from "../dist/runtime.js";
import { withTerminalInterface } from "../dist/terminal.js";

const execFileAsync = promisify(execFile);
const relayCommand = process.env.FABRIC_TEST_NEMO_RELAY_COMMAND;
const remoteHost = process.env.FABRIC_TEST_HTTP_MODEL_HOST;

function openAiStream(content) {
  const chunk = (delta, finishReason = null) =>
    `data: ${JSON.stringify({
      id: "chatcmpl-fabric-relay-smoke",
      object: "chat.completion.chunk",
      created: 0,
      model: "openai/gpt-oss-20b",
      choices: [{ index: 0, delta, finish_reason: finishReason }],
    })}\n\n`;
  return `${chunk({ role: "assistant" })}${chunk({ content })}${chunk({}, "stop")}data: [DONE]\n\n`;
}

async function listen(server, host = "127.0.0.1") {
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, host, resolve);
  });
  const address = server.address();
  assert.notEqual(typeof address, "string");
  return `http://${host}:${address.port}`;
}

async function waitForRecord(records, predicate, timeoutMillis = 1_000) {
  const deadline = Date.now() + timeoutMillis;
  while (Date.now() < deadline) {
    const match = records.find(({ record }) => predicate(record));
    if (match !== undefined) {
      return match;
    }
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
  assert.fail(`Relay did not deliver the expected ATOF record within ${timeoutMillis} ms`);
}

test(
  `runs Relay and the shipped Pi extension over ${remoteHost ? "trusted remote HTTP" : "loopback"}`,
  { skip: relayCommand === undefined ? "set FABRIC_TEST_NEMO_RELAY_COMMAND to the released CLI" : false },
  async () => {
    const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-relay-smoke-")));
    const workspace = join(root, "workspace");
    const piAgentDir = join(root, "pi-agent");
    const runtimeConfigPath = join(root, "relay-runtime.json");
    const providerRequests = [];
    const providerHeaders = [];
    const atofRecords = [];
    const upstream = createServer(async (request, response) => {
      if (request.method !== "POST" || request.url !== "/v1/chat/completions") {
        response.writeHead(404).end();
        return;
      }
      const chunks = [];
      for await (const chunk of request) {
        chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
      }
      const payload = JSON.parse(Buffer.concat(chunks).toString("utf8"));
      providerRequests.push(payload);
      providerHeaders.push(request.headers);
      response.writeHead(200, { "content-type": "text/event-stream" });
      response.end(openAiStream("relay smoke ok"));
    });
    const upstreamUrl = await listen(upstream, remoteHost);
    const collector = createServer(async (request, response) => {
      if (request.method !== "POST" || request.url !== "/v1/atof") {
        response.writeHead(404).end();
        return;
      }
      let buffer = "";
      for await (const chunk of request) {
        buffer += (Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)).toString("utf8");
        let newline = buffer.indexOf("\n");
        while (newline >= 0) {
          const line = buffer.slice(0, newline);
          buffer = buffer.slice(newline + 1);
          atofRecords.push({ receivedAt: Date.now(), record: JSON.parse(line) });
          newline = buffer.indexOf("\n");
        }
      }
      if (buffer.trim().length > 0) {
        atofRecords.push({ receivedAt: Date.now(), record: JSON.parse(buffer) });
      }
      response.writeHead(200).end();
    });
    const collectorUrl = await listen(collector);
    const previousConfigPath = process.env.FABRIC_RELAY_CONFIG_PATH;
    const previousRelayCommand = process.env.NEMO_RELAY_PI_COMMAND;
    const ambientRelayCommand = join(root, "unused-relay-command");
    let runtime;
    try {
      await mkdir(workspace);
      await execFileAsync(relayCommand, ["install", "pi", "--skip-doctor"], {
        env: { ...process.env, PI_CODING_AGENT_DIR: piAgentDir },
        timeout: 10_000,
      });
      const extensionPath = join(piAgentDir, "extensions", "nemo-relay");
      await writeFile(
        runtimeConfigPath,
        JSON.stringify({
          relay: {
            config: {
              version: 1,
              components: [
                {
                  kind: "observability",
                  enabled: true,
                  config: {
                    version: 4,
                    atof: {
                      enabled: true,
                      sinks: [
                        {
                          type: "file",
                          output_directory: join(root, "atof"),
                          filename: "events.atof.jsonl",
                        },
                        {
                          type: "stream",
                          url: `${collectorUrl}/v1/atof`,
                          transport: "ndjson",
                        },
                      ],
                    },
                    atif: {
                      enabled: true,
                      output_directory: join(root, "atif"),
                    },
                  },
                },
              ],
            },
          },
        }),
        "utf8",
      );
      process.env.FABRIC_RELAY_CONFIG_PATH = runtimeConfigPath;
      process.env.NEMO_RELAY_PI_COMMAND = ambientRelayCommand;
      const runtimeContext = {
        artifacts: {},
        environment: {
          control_location: "external_control",
          env: { TEST_API_KEY: "credential-free-smoke" },
          environment_id: "environment-1",
          ownership: "caller_owned",
          provider: "local",
          workspace,
        },
        invocation_id: "start",
        request_id: "request-start",
        runtime_id: "relay-smoke",
        telemetry: { relay_enabled: true },
      };
      runtime = new PiAdapterRuntime(new PiSdkSessionFactory());
      await runtime.start({
        agentName: "pi-relay-smoke",
        baseDir: root,
        config: {
          harness: {
            settings: {
              relay_extension_path: extensionPath,
              ...(remoteHost ? { insecure_http_model_hosts: [remoteHost] } : {}),
            },
          },
          models: {
            default: {
              api_key_env: "TEST_API_KEY",
              base_url: `${upstreamUrl}/v1`,
              model: "openai/gpt-oss-20b",
              provider: "nvidia",
            },
          },
          tools: { enabled: [] },
        },
        runtimeContext,
      });
      const first = await runtime.invoke({ input: "Reply with relay smoke ok." }, runtimeContext);
      const firstCompletedAt = Date.now();
      const firstSettled = await waitForRecord(
        atofRecords,
        (record) =>
          record.metadata?.hook_event_name === "agent_settled" &&
          record.metadata?.turn_seq === 0,
      );
      const second = await runtime.invoke({ input: "Reply with relay smoke ok again." }, runtimeContext);
      const secondCompletedAt = Date.now();
      const secondSettled = await waitForRecord(
        atofRecords,
        (record) =>
          record.metadata?.hook_event_name === "agent_settled" &&
          record.metadata?.turn_seq === 1,
      );

      assert.equal(first.status, "succeeded");
      assert.equal(first.output.response, "relay smoke ok");
      assert.deepEqual(first.extensions, { pi_turn_count: 1, pi_turn_started: true });
      assert.equal(second.status, "succeeded");
      assert.equal(second.output.response, "relay smoke ok");
      assert.deepEqual(second.extensions, { pi_turn_count: 2, pi_turn_started: true });
      assert.ok(firstSettled.receivedAt - firstCompletedAt < 1_000);
      assert.ok(secondSettled.receivedAt - secondCompletedAt < 1_000);
      assert.equal(providerRequests.length, 2);
      assert.equal(
        atofRecords.filter(
          ({ record }) => record.kind === "scope" && record.category === "llm" && record.scope_category === "start",
        ).length,
        2,
      );
      for (const headers of providerHeaders) {
        if (remoteHost) {
          assert.equal(headers.authorization, undefined);
          assert.equal(headers["x-api-key"], undefined);
          assert.equal(headers.cookie, undefined);
        } else {
          assert.equal(headers.authorization, "Bearer credential-free-smoke");
        }
      }
      assert.equal(providerRequests[0].model, "openai/gpt-oss-20b");
      assert.equal(first.output.relay_artifacts.some((artifact) => artifact.kind === "atif"), false);
      assert.equal(second.output.relay_artifacts.some((artifact) => artifact.kind === "atif"), false);

      await runtime.stop();
      runtime = undefined;
      assert.equal(process.env.NEMO_RELAY_PI_COMMAND, ambientRelayCommand);

      const atifDirectory = join(root, "atif", "relay-smoke");
      const atifFiles = await readdir(atifDirectory);
      assert.equal(atifFiles.length, 1);
      const atif = JSON.parse(await readFile(join(atifDirectory, atifFiles[0]), "utf8"));
      assert.equal(atif.agent.model_name, "openai/gpt-oss-20b");
      assert.equal(
        atif.extra.observed_events.some((event) => event.metadata?.hook_event_name === "turn_end"),
        true,
      );
      const atof = await readFile(join(root, "atof", "relay-smoke", "events.atof.jsonl"), "utf8");
      assert.match(atof, /session_start/u);
      assert.match(atof, /session_shutdown/u);
    } finally {
      await runtime?.stop().catch(() => undefined);
      if (previousRelayCommand === undefined) {
        delete process.env.NEMO_RELAY_PI_COMMAND;
      } else {
        process.env.NEMO_RELAY_PI_COMMAND = previousRelayCommand;
      }
      if (previousConfigPath === undefined) {
        delete process.env.FABRIC_RELAY_CONFIG_PATH;
      } else {
        process.env.FABRIC_RELAY_CONFIG_PATH = previousConfigPath;
      }
      await new Promise((resolve) => upstream.close(resolve));
      await new Promise((resolve) => collector.close(resolve));
      await rm(root, { recursive: true, force: true });
    }
  },
);

for (const sdk of [true, false]) {
  test(
    `captures terminal TUI turns through the runtime's Relay gateway${sdk ? "" : " without the SDK"}`,
    { skip: relayCommand === undefined ? "set FABRIC_TEST_NEMO_RELAY_COMMAND to the released CLI" : false, timeout: 90_000 },
    async () => {
      const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-relay-terminal-")));
      const workspace = join(root, "workspace");
      const home = join(root, "home");
      const piAgentDir = join(root, "relay-install");
      const runtimeConfigPath = join(root, "relay-runtime.json");
      const upstream = createServer(async (request, response) => {
        for await (const _chunk of request) {
          // Drain the request.
        }
        response.writeHead(200, { "content-type": "text/event-stream" });
        response.end(openAiStream("relay terminal ok"));
      });
      const upstreamUrl = await listen(upstream);
      const previousConfigPath = process.env.FABRIC_RELAY_CONFIG_PATH;
      let runtime;
      try {
        await mkdir(workspace);
        await mkdir(home);
        await execFileAsync(relayCommand, ["install", "pi", "--skip-doctor"], {
          env: { ...process.env, PI_CODING_AGENT_DIR: piAgentDir },
          timeout: 10_000,
        });
        const extensionPath = join(piAgentDir, "extensions", "nemo-relay");
        await writeFile(runtimeConfigPath, JSON.stringify({ relay: { config: { version: 1, components: [{
          kind: "observability",
          enabled: true,
          config: {
            version: 4,
            atof: { enabled: true, sinks: [{ type: "file", output_directory: join(root, "atof"), filename: "events.atof.jsonl" }] },
            atif: { enabled: true, output_directory: join(root, "atif") },
          },
        }] } } }));
        process.env.FABRIC_RELAY_CONFIG_PATH = runtimeConfigPath;
        const runtimeContext = {
          artifacts: {},
          environment: {
            control_location: "external_control",
            env: { TEST_API_KEY: "credential-free-smoke" },
            environment_id: "environment-1",
            ownership: "caller_owned",
            provider: "local",
            workspace,
          },
          invocation_id: "start",
          request_id: "request-start",
          runtime_id: "relay-terminal",
          telemetry: { relay_enabled: true },
        };
        runtime = new PiAdapterRuntime(withTerminalInterface(new PiSdkSessionFactory()));
        await runtime.start({
          agentName: "pi-relay-terminal",
          baseDir: root,
          config: {
            harness: {
              settings: {
                relay_extension_path: extensionPath,
                interfaces: { terminal: {} },
                ...(sdk ? {} : { sdk: { enabled: false } }),
              },
            },
            models: {
              default: { api_key_env: "TEST_API_KEY", base_url: `${upstreamUrl}/v1`, model: "openai/gpt-oss-20b", provider: "nvidia" },
            },
            tools: { enabled: [] },
          },
          runtimeContext,
        });
        if (sdk) {
          assert.equal((await runtime.invoke({ input: "Reply from the SDK." }, runtimeContext)).status, "succeeded");
        }
        // The launcher carries the Relay extension and its gateway; the person's environment has only the key.
        const launcher = join(root, "artifacts", ".fabric", "pi", "runtimes", "relay-terminal", "interfaces", "terminal");
        const child = spawn("/bin/sh", [launcher, "--print", "Reply from the terminal UI."], {
          cwd: home,
          env: { PATH: process.env.PATH, HOME: home, TEST_API_KEY: "credential-free-smoke" },
          stdio: ["ignore", "pipe", "pipe"],
        });
        let output = "";
        child.stdout.on("data", (chunk) => { output += chunk; });
        child.stderr.on("data", (chunk) => { output += chunk; });
        // close, not exit: both pipes are drained before the output assertions.
        const code = await new Promise((resolve) => child.once("close", resolve));
        assert.equal(code, 0, output);
        assert.match(output, /relay terminal ok/u);

        await runtime.stop();
        runtime = undefined;
        const atof = (await readFile(join(root, "atof", "relay-terminal", "events.atof.jsonl"), "utf8"))
          .trim().split("\n").map((line) => JSON.parse(line));
        const llmStarts = atof.filter((record) =>
          record.kind === "scope" && record.category === "llm" && record.scope_category === "start");
        assert.equal(llmStarts.length, sdk ? 2 : 1);
        // Each Pi process is its own Relay session with its own trajectory.
        const atifFiles = await readdir(join(root, "atif", "relay-terminal"));
        assert.equal(atifFiles.length, sdk ? 2 : 1);
      } finally {
        await runtime?.stop().catch(() => undefined);
        if (previousConfigPath === undefined) {
          delete process.env.FABRIC_RELAY_CONFIG_PATH;
        } else {
          process.env.FABRIC_RELAY_CONFIG_PATH = previousConfigPath;
        }
        upstream.closeAllConnections();
        await new Promise((resolve) => upstream.close(resolve));
        await rm(root, { recursive: true, force: true });
      }
    },
  );
}
