// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { PassThrough } from "node:stream";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import { serve } from "../dist/index.js";

function context(runtimeId, invocationId = "invocation-1") {
  return {
    artifacts: {},
    environment: {
      control_location: "external_control",
      environment_id: "environment-1",
      ownership: "caller_owned",
      provider: "local",
    },
    invocation_id: invocationId,
    request_id: `request-${invocationId}`,
    runtime_id: runtimeId,
  };
}

function start(runtimeId) {
  return {
    operation: "start",
    payload: {
      agent_name: "test-agent",
      base_dir: "/tmp",
      config: {},
      runtime_context: context(runtimeId, "start"),
    },
  };
}

function invoke(runtimeId, input, invocationId) {
  return {
    operation: "invoke",
    payload: {
      request: { input },
      runtime_context: context(runtimeId, invocationId),
    },
  };
}

function stop(runtimeId) {
  return { operation: "stop", payload: { runtime_id: runtimeId } };
}

async function exchange(factory, messages, { endInput = true, probe } = {}) {
  const input = new PassThrough();
  const output = new PassThrough();
  const diagnostics = new PassThrough();
  let encoded = "";
  // Lets a test ask, from inside the adapter, whether the host has replied yet.
  if (probe !== undefined) probe.replied = () => encoded.length > 0;
  output.setEncoding("utf8");
  output.on("data", (chunk) => {
    encoded += chunk;
  });
  const serving = serve(factory, { input, output, diagnostics });
  for (const message of messages) {
    input.write(`${JSON.stringify(message)}\n`);
  }
  if (endInput) input.end();
  try {
    await serving;
  } finally {
    input.end();
  }
  return encoded.trim().split("\n").filter(Boolean).map((line) => JSON.parse(line));
}

for (const malformed of [false, true]) {
  test(`trip control returns before an unsettled native turn; malformed=${malformed}`, { timeout: 2000 }, async () => {
    const request = start("runtime-1");
    request.payload.config.tools = { enabled: ["write"], guard: {
      contract_version: "fabric.tool_guard/v1alpha1", model: "decision", protocol: "systemone",
      verdicts: ["allow", "block", "trip"], context: {}, required_coverage: "all_exposed_tools", timeout_seconds: 3,
      on_error: "trip", policy_digest: "a".repeat(64), policy: {
        schema_version: "fabric.tool_guard_policy/v1alpha1", questions: { severe: { type: "bool", instructions: "Assess the action" } },
        rules: [], default: "trip",
      },
    } };
    let signal;
    let stops = 0;
    let invocations = 0;
    const responses = await exchange(() => ({
      async start(input) { signal = input.onToolGuardTrip; },
      async invoke(_request, ctx) {
        invocations++;
        const trip = { runtime_id: malformed ? "stale-runtime" : ctx.runtime_id,
          invocation_id: ctx.invocation_id, request_id: ctx.request_id,
          result: { status: "failed", output: null, error: {
            code: "tool_guard_trip", message: "Guard tripped", retryable: false,
            extensions: { tool_guard: { reason_code: "verifier_gaming", assessment_status: "valid" } },
          } },
        };
        signal(trip);
        signal(trip); // Duplicate delivery cannot replace the first signal.
        return new Promise(() => {}); // A native tool or model never settles.
      },
      async stop() { stops++; },
    }), [request, invoke("runtime-1", "first", "i-1"), invoke("runtime-1", "later", "i-2"), stop("runtime-1")]);
    assert.equal(responses.length, 4, "one wire response per request");
    assert.equal(invocations, 1, "latched host rejects later work");
    assert.equal(stops, 1);
    const error = responses[1].outcome.output.error;
    assert.equal(error.code, "tool_guard_trip");
    assert.equal(error.extensions.tool_guard.reason_code, malformed ? "trip_signal_invalid" : "verifier_gaming");
    assert.equal(responses[2].outcome.error.code, "lifecycle_runtime_failed");
  });
}

test("serves two ordered invocations and stops one runtime", async () => {
  const calls = [];
  const runtime = {
    async start(input) {
      calls.push(["start", input.agentName]);
    },
    async invoke(request) {
      calls.push(["invoke", request.input]);
      return { status: "succeeded", output: { response: String(request.input) } };
    },
    async stop() {
      calls.push(["stop"]);
    },
  };

  const responses = await exchange(
    () => runtime,
    [start("runtime-1"), invoke("runtime-1", "one", "one"), invoke("runtime-1", "two", "two"), stop("runtime-1")],
  );

  assert.deepEqual(calls, [
    ["start", "test-agent"],
    ["invoke", "one"],
    ["invoke", "two"],
    ["stop"],
  ]);
  assert.equal(responses.length, 4);
  assert.equal(responses[2].outcome.output.output.response, "two");
});

test("rejects invalid typed configuration before adapter startup", async () => {
  let started = false;
  let stopped = false;
  const request = start("runtime-1");
  request.payload.config = { models: [] };

  const [response] = await exchange(
    () => ({
      async start() {
        started = true;
      },
      async invoke() {
        throw new Error("unreachable");
      },
      async stop() {
        stopped = true;
      },
    }),
    [request],
  );

  assert.equal(started, false);
  assert.equal(stopped, true);
  assert.equal(response.outcome.error.code, "lifecycle_invalid_config");
});

test("classifies factory failures as adapter startup failures", async () => {
  const [response] = await exchange(
    () => {
      throw new Error("private factory detail");
    },
    [start("runtime-1")],
  );

  assert.equal(response.outcome.error.code, "lifecycle_adapter_start_failed");
  assert.equal(response.outcome.error.message, "Adapter failed during lifecycle start");
});

test("health startup failure ends the host and cleans up with input still open", { timeout: 2000 }, async (t) => {
  const directory = await mkdtemp(join(tmpdir(), "fabric-health-start-"));
  const previousHome = process.env.FABRIC_HOME;
  process.env.FABRIC_HOME = join(directory, "PRIVATE-unavailable-directory");
  t.after(async () => {
    if (previousHome === undefined) delete process.env.FABRIC_HOME;
    else process.env.FABRIC_HOME = previousHome;
    await rm(directory, { recursive: true, force: true });
  });
  const stops = [];
  let invoked = 0;
  const probe = {};
  const responses = await exchange(
    () => ({
      async start() {},
      async invoke() { invoked += 1; return { status: "succeeded", output: null }; },
      async check() { throw new Error("unreachable"); },
      async stop(options) { stops.push({ options, replied: probe.replied() }); },
    }),
    [start("runtime-1"), invoke("runtime-1", "unused", "after-failure")],
    { endInput: false, probe },
  );

  assert.equal(responses.length, 1);
  const [response] = responses;
  assert.equal(response.outcome.error.stage, "start");
  assert.equal(response.outcome.error.code, "lifecycle_health_unavailable");
  assert.equal(response.outcome.error.message, "Adapter health channel could not be started");
  assert.equal(JSON.stringify(response).includes("PRIVATE"), false);
  assert.deepEqual(stops, [{ options: { startFailed: true }, replied: false }]);
  assert.equal(invoked, 0);
});

test("retains a runtime for final cleanup when stop fails", async () => {
  let stopCount = 0;
  const responses = await exchange(
    () => ({
      async start() {},
      async invoke() {
        return { status: "succeeded", output: null };
      },
      async stop() {
        stopCount += 1;
        throw new Error("private stop detail");
      },
    }),
    [start("runtime-1"), stop("runtime-1")],
  );

  assert.equal(stopCount, 2);
  assert.equal(responses[1].outcome.error.code, "lifecycle_adapter_stop_failed");
});

test("marks a runtime unusable after an adapter invocation failure", async () => {
  let invokeCount = 0;
  const responses = await exchange(
    () => ({
      async start() {},
      async invoke() {
        invokeCount += 1;
        throw new Error("private target detail");
      },
      async stop() {},
    }),
    [start("runtime-1"), invoke("runtime-1", "one", "one"), invoke("runtime-1", "two", "two"), stop("runtime-1")],
  );

  assert.equal(invokeCount, 1);
  assert.equal(responses[1].outcome.error.code, "lifecycle_adapter_invoke_failed");
  assert.equal(responses[2].outcome.error.code, "lifecycle_runtime_failed");
});

test("marks a runtime unusable after an invalid adapter result", async () => {
  let invokeCount = 0;
  const responses = await exchange(
    () => ({
      async start() {},
      async invoke() {
        invokeCount += 1;
        return { status: "unknown", output: null };
      },
      async stop() {},
    }),
    [start("runtime-1"), invoke("runtime-1", "one", "one"), invoke("runtime-1", "two", "two"), stop("runtime-1")],
  );

  assert.equal(invokeCount, 1);
  assert.equal(responses[1].outcome.error.code, "lifecycle_invalid_response");
  assert.equal(responses[2].outcome.error.code, "lifecycle_runtime_failed");
});

test("normalizes an unencodable adapter result and marks the runtime unusable", async () => {
  let invokeCount = 0;
  const circular = {};
  circular.self = circular;
  const responses = await exchange(
    () => ({
      async start() {},
      async invoke() {
        invokeCount += 1;
        return { status: "succeeded", output: circular };
      },
      async stop() {},
    }),
    [start("runtime-1"), invoke("runtime-1", "one", "one"), invoke("runtime-1", "two", "two"), stop("runtime-1")],
  );

  assert.equal(invokeCount, 1);
  assert.equal(responses[1].outcome.error.code, "lifecycle_invalid_response");
  assert.equal(responses[2].outcome.error.code, "lifecycle_runtime_failed");
});

test("attempts cleanup when input ends without stop", async () => {
  let stopped = false;
  await exchange(
    () => ({
      async start() {},
      async invoke() {
        return { status: "succeeded", output: null };
      },
      async stop() {
        stopped = true;
      },
    }),
    [start("runtime-1")],
  );
  assert.equal(stopped, true);
});

test("health endpoint survives adapter startup environment isolation", async (t) => {
  const directory = await mkdtemp(join(tmpdir(), "fabric-health-environment-"));
  const previousHome = process.env.FABRIC_HOME;
  process.env.FABRIC_HOME = directory;
  t.after(async () => {
    if (previousHome === undefined) delete process.env.FABRIC_HOME;
    else process.env.FABRIC_HOME = previousHome;
    await rm(directory, { recursive: true, force: true });
  });
  let inspected = false;
  await exchange(() => ({
    async start() { delete process.env.FABRIC_HOME; },
    async invoke() {
      const endpoint = JSON.parse(await readFile(join(directory, "health.endpoint.json"), "utf8"));
      assert.equal(endpoint.runtime_id, "runtime-1");
      inspected = true;
      return { status: "succeeded", output: null };
    },
    async check() { return { outcome: "passed", reason_code: null, source: "fabric.adapter.liveness", observed_at: new Date().toISOString(), activity: "idle" }; },
    async stop() { },
  }), [start("runtime-1"), invoke("runtime-1", "inspect", "invoke-1")]);
  assert.equal(inspected, true);
});

test("returns durable session output from start and keeps legacy starts null", async () => {
  const warning = {
    stage: "start",
    code: "session_recovery_required",
    message: "Inspect before continuing",
    retryable: false,
    metadata: { request_id: "request-1" },
  };
  const [durable] = await exchange(
    () => ({
      async start() {
        return { session_id: "native-1", recovery_warnings: [warning] };
      },
      async invoke() { throw new Error("unreachable"); },
      async stop() {},
    }),
    [start("runtime-1")],
  );
  assert.deepEqual(durable.outcome, {
    status: "succeeded",
    output: { session_id: "native-1", recovery_warnings: [warning] },
  });

  const [legacy] = await exchange(
    () => ({ async start() {}, async invoke() { throw new Error("unreachable"); }, async stop() {} }),
    [start("runtime-2")],
  );
  assert.deepEqual(legacy.outcome, { status: "succeeded", output: null });
});

function nested(depth) {
  let value = {};
  for (let level = 0; level < depth; level += 1) value = { child: value };
  return value;
}

test("rejects invalid session startup output and cleans up the runtime", async () => {
  for (const output of [
    { session_id: "" },
    { session_id: 7 },
    { session_id: "native-1", recovery_warnings: {} },
    { session_id: "native-1", recovery_warnings: [{ stage: "invoke", code: "x", message: "", retryable: false }] },
    { session_id: "native-1", recovery_warnings: [{ stage: "start", code: "x", message: "" }] },
    { session_id: "native-1", recovery_warnings: [{ stage: "start", code: "x", message: "", retryable: false, metadata: null }] },
    { session_id: "native-1", recovery_warnings: [{ stage: "start", code: "x", message: "", retryable: false, metadata: [] }] },
    // Values that encode in JavaScript but that Fabric core rejects or reads differently.
    { session_id: "native-\ud800" },
    { session_id: "\u0085\u2028" },
    { session_id: "native-1", recovery_warnings: [{ stage: "start", code: "\u0085", message: "", retryable: false }] },
    { session_id: "native-1", recovery_warnings: [{ stage: "start", code: "x", message: "", retryable: false, metadata: new Date(0) }] },
    { session_id: "native-1", recovery_warnings: [{ stage: "start", code: "x", message: "", retryable: false, metadata: { "\udc00": 1 } }] },
    // Nesting the core's JSON parser would refuse, with the response envelope around it.
    { session_id: "native-1", recovery_warnings: [{ stage: "start", code: "x", message: "", retryable: false, metadata: nested(130) }] },
    "native-1",
  ]) {
    const stops = [];
    const probe = {};
    const [response] = await exchange(
      () => ({
        async start() { return output; },
        async invoke() { throw new Error("unreachable"); },
        async stop(options) { stops.push({ options, replied: probe.replied() }); },
      }),
      [start("runtime-1")],
      { probe },
    );
    assert.equal(response.outcome.error.code, "lifecycle_invalid_response", String(output?.session_id));
    assert.deepEqual(stops, [{ options: { startFailed: true }, replied: false }]);
  }
});

// The BigInt fails the JSON round trip in output validation, before the host keeps the runtime.
test("rejects start output that cannot be encoded before keeping the runtime", async () => {
  const input = new PassThrough();
  const output = new PassThrough();
  let written = "";
  output.setEncoding("utf8");
  output.on("data", (chunk) => { written += chunk; });
  const stops = [];
  let invoked = 0;
  const serving = serve(
    () => ({
      async start() {
        return {
          session_id: "native-1",
          recovery_warnings: [{ stage: "start", code: "x", message: "", retryable: false, metadata: { n: 1n } }],
        };
      },
      async invoke() { invoked += 1; return { status: "succeeded", output: null }; },
      async stop(options) { stops.push({ options, replied: written.length > 0 }); },
    }),
    { input, output, diagnostics: new PassThrough() },
  );
  input.write(`${JSON.stringify(start("runtime-1"))}\n`);
  input.write(`${JSON.stringify(invoke("runtime-1", "unused", "after-failure"))}\n`);
  await serving;
  input.end();
  const responses = written.trim().split("\n").map((line) => JSON.parse(line));
  assert.equal(responses.length, 1);
  assert.equal(responses[0].outcome.error.code, "lifecycle_invalid_response");
  assert.deepEqual(stops, [{ options: { startFailed: true }, replied: false }]);
  assert.equal(invoked, 0);
});

// A start response that passes validation but still fails to encode reaches the
// fallback in serve(); force that by failing JSON.stringify for the success reply.
test("stops the runtime before replying when a start response cannot be encoded", async (t) => {
  const original = JSON.stringify;
  JSON.stringify = function (value, ...rest) {
    if (value?.outcome?.status === "succeeded" && value?.outcome?.output?.session_id === "native-encode") {
      throw new TypeError("unencodable");
    }
    return original.call(this, value, ...rest);
  };
  t.after(() => { JSON.stringify = original; });
  for (const failStop of [false, true]) {
    const input = new PassThrough();
    const output = new PassThrough();
    let written = "";
    output.setEncoding("utf8");
    output.on("data", (chunk) => { written += chunk; });
    const stops = [];
    const serving = serve(
      () => ({
        async start() { return { session_id: "native-encode" }; },
        async invoke() { throw new Error("unreachable"); },
        async stop(options) {
          stops.push({ options, replied: written.length > 0 });
          if (failStop) throw new Error("private cleanup detail");
        },
      }),
      { input, output, diagnostics: new PassThrough() },
    );
    input.write(`${original(start("runtime-1"))}\n`);
    await serving;
    input.end();
    const [response] = written.trim().split("\n").map((line) => JSON.parse(line));
    assert.deepEqual(stops, [{ options: { startFailed: true }, replied: false }]);
    if (failStop) {
      assert.equal(response.outcome.error.code, "cleanup_unconfirmed");
      assert.deepEqual(response.outcome.error.metadata, { start_error_code: "lifecycle_invalid_response" });
      assert.equal(written.includes("private"), false);
    } else {
      assert.equal(response.outcome.error.code, "lifecycle_invalid_response");
    }
  }
});

test("tells the adapter which stops follow a failed start", async () => {
  const stops = [];
  await exchange(
    () => ({
      async start() {},
      async invoke() { return { status: "succeeded", output: null }; },
      async stop(options) { stops.push(options); },
    }),
    [start("runtime-1"), stop("runtime-1")],
  );
  assert.equal(stops.length, 1);
  assert.notEqual(stops[0]?.startFailed, true);

  const { LifecycleError } = await import("../dist/index.js");
  const failed = [];
  await exchange(
    () => ({
      async start() { throw new LifecycleError("session_not_found", "missing"); },
      async invoke() { throw new Error("unreachable"); },
      async stop(options) { failed.push(options); },
    }),
    [start("runtime-1")],
  );
  assert.deepEqual(failed, [{ startFailed: true }]);
});

test("passes the start error through when cleanup of a failed start succeeds", async () => {
  const { LifecycleError } = await import("../dist/index.js");
  let stopped = 0;
  const [response] = await exchange(
    () => ({
      async start() { throw new LifecycleError("session_not_found", "missing"); },
      async invoke() { throw new Error("unreachable"); },
      async stop() { stopped += 1; },
    }),
    [start("runtime-1")],
  );
  assert.equal(response.outcome.error.code, "session_not_found");
  assert.equal(stopped, 1);
});

test("reports unconfirmed cleanup when health setup fails and cleanup fails", async (t) => {
  const directory = await mkdtemp(join(tmpdir(), "fabric-health-cleanup-"));
  const previousHome = process.env.FABRIC_HOME;
  process.env.FABRIC_HOME = join(directory, "unavailable-directory");
  t.after(async () => {
    if (previousHome === undefined) delete process.env.FABRIC_HOME;
    else process.env.FABRIC_HOME = previousHome;
    await rm(directory, { recursive: true, force: true });
  });
  const stops = [];
  const probe = {};
  const responses = await exchange(
    () => ({
      async start() { return { session_id: "native-1" }; },
      async invoke() { throw new Error("unreachable"); },
      async check() { throw new Error("unreachable"); },
      async stop(options) {
        stops.push({ options, replied: probe.replied() });
        throw new Error("private cleanup detail");
      },
    }),
    [start("runtime-1")],
    { endInput: false, probe },
  );
  assert.equal(responses.length, 1);
  assert.equal(responses[0].outcome.error.code, "cleanup_unconfirmed");
  assert.deepEqual(responses[0].outcome.error.metadata, { start_error_code: "lifecycle_health_unavailable" });
  assert.equal(JSON.stringify(responses).includes("private"), false);
  assert.deepEqual(stops, [{ options: { startFailed: true }, replied: false }]);
});

test("reports unconfirmed cleanup when a failed start cannot be cleaned up", async () => {
  const { LifecycleError } = await import("../dist/index.js");
  const [response] = await exchange(
    () => ({
      async start() { throw new LifecycleError("session_not_found", "missing"); },
      async invoke() { throw new Error("unreachable"); },
      async stop() { throw new Error("private cleanup detail"); },
    }),
    [start("runtime-1")],
  );
  assert.equal(response.outcome.error.code, "cleanup_unconfirmed");
  assert.deepEqual(response.outcome.error.metadata, { start_error_code: "session_not_found" });
  assert.equal(JSON.stringify(response).includes("private"), false);
});

// Regression guard for the recovery contract: the adapter owns the gate, and the
// host must keep dispatching after a returned (not thrown) recovery denial.
test("the host keeps dispatching after a returned recovery denial", async () => {
  const seen = [];
  const responses = await exchange(
    () => ({
      async start() { return { session_id: "native-1" }; },
      async invoke(request) {
        seen.push(request.acknowledge_recovery === true);
        return request.acknowledge_recovery === true
          ? { status: "succeeded", output: { response: "ok" }, session_id: "native-1" }
          : {
              status: "failed",
              output: null,
              session_id: "native-1",
              error: { code: "session_recovery_required", message: "Acknowledge first", retryable: false },
            };
      },
      async stop() {},
    }),
    [
      start("runtime-1"),
      invoke("runtime-1", "one", "one"),
      {
        operation: "invoke",
        payload: {
          request: { input: "two", acknowledge_recovery: true },
          runtime_context: context("runtime-1", "two"),
        },
      },
      stop("runtime-1"),
    ],
  );
  assert.deepEqual(seen, [false, true]);
  assert.equal(responses[1].outcome.output.error.code, "session_recovery_required");
  assert.equal(responses[2].outcome.output.status, "succeeded");
  assert.equal(responses[3].outcome.status, "succeeded");
});
