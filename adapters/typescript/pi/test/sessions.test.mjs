// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { appendFile, chmod, mkdir, mkdtemp, readdir, readFile, realpath, rm, stat, symlink, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import { LifecycleError } from "nemo-fabric-adapters-common";

import { PiSdkSessionFactory } from "../dist/pi-sdk.js";
import { PiAdapterRuntime } from "../dist/runtime.js";
import { PiTurnTracker, analyzeTurn, sessionStore, validateSessionText } from "../dist/sessions.js";

const [major, minor] = process.versions.node.split(".").map(Number);
const skip = major > 22 || (major === 22 && minor >= 19) ? false : "Pi requires Node >=22.19";
const POSIX = process.platform !== "win32";
const SESSION_ID = "019a0000-0000-7000-8000-000000000001";

function header(overrides = {}) {
  return { type: "session", version: 3, id: SESSION_ID, timestamp: "2026-12-01T00:00:00.000Z", cwd: "/w", ...overrides };
}

function entry(id, parentId, fields) {
  return { id, parentId, timestamp: "2026-12-01T00:00:00.000Z", ...fields };
}

function lines(...records) {
  return records.map((record) => `${JSON.stringify(record)}\n`).join("");
}

const user = (text) => ({ type: "message", message: { role: "user", content: [{ type: "text", text }], timestamp: 0 } });
const assistant = (stopReason, content = [{ type: "text", text: "done" }]) => ({
  type: "message",
  message: { role: "assistant", content, stopReason, api: "openai-completions", provider: "p", model: "m", timestamp: 0 },
});
const toolResult = (toolCallId) => ({
  type: "message",
  message: { role: "toolResult", toolCallId, toolName: "bash", content: [], isError: false, timestamp: 0 },
});

test("strict validation accepts complete Pi 1.0.3 history including self-kept compaction", () => {
  const text = lines(
    header(),
    entry("a", null, { type: "model_change", provider: "p", modelId: "m" }),
    entry("b", "a", user("hello")),
    entry("c", "b", assistant("stop")),
    entry("d", "c", { type: "compaction", summary: "s", firstKeptEntryId: "d", tokensBefore: 1 }),
    entry("e", "d", { type: "label", targetId: "b", label: "x" }),
    // Pi summarizes a branch left from before the first entry with fromId "root".
    entry("f", "b", { type: "branch_summary", fromId: "root", summary: "s" }),
    // Pi omits an entry with a null replacement and keeps an ancestor as the compaction's first entry.
    entry("g", "f", { type: "context_edit", targetId: "c", replacement: null }),
    entry("h", "g", { type: "compaction", summary: "s", firstKeptEntryId: "b", tokensBefore: 1 }),
  );
  assert.equal(validateSessionText(text, SESSION_ID).length, 8);
});

for (const [description, text] of [
  ["an empty file", ""],
  ["a missing final newline", lines(header()).slice(0, -1)],
  ["a malformed line", `${lines(header())}{not json\n`],
  ["a blank line", `${lines(header())}\n`],
  ["an unsupported format", lines(header({ version: 2 }))],
  ["another native identity", lines(header({ id: "other" }))],
  ["no session header", lines(entry("a", null, user("x")))],
  ["an unknown entry type", lines(header(), entry("a", null, { type: "mystery" }))],
  ["a dangling parent", lines(header(), entry("a", "missing", user("x")))],
  ["a duplicate entry id", lines(header(), entry("a", null, user("x")), entry("a", "a", user("y")))],
  ["a dangling compaction", lines(header(), entry("a", null, { type: "compaction", summary: "s", firstKeptEntryId: "z" }))],
  ["a context edit without replacement content", lines(header(), entry("a", null, user("x")), entry("b", "a", { type: "context_edit", targetId: "a" }))],
  [
    "a compaction keeping an entry off its branch",
    lines(header(), entry("a", null, user("x")), entry("b", "a", user("y")), entry("c", "a", user("z")),
      entry("d", "c", { type: "compaction", summary: "s", firstKeptEntryId: "b" })),
  ],
  ["a dangling branch summary", lines(header(), entry("a", null, { type: "branch_summary", fromId: "z", summary: "s" }))],
  ["an invalid message", lines(header(), entry("a", null, { type: "message", message: { role: "robot" } }))],
]) {
  test(`strict validation rejects ${description}`, () => {
    assert.throws(() => validateSessionText(text, SESSION_ID), { code: "session_incompatible" });
  });
}

function fakeManager(branch, entryCount = branch.length) {
  return { getBranch: () => branch, getEntryCount: () => entryCount };
}

test("turn analysis confirms only terminal responses with every tool result", () => {
  const before = entry("a", null, { type: "thinking_level_change", thinkingLevel: "off" });
  const record = { leaf_id: "a", entry_count: 1 };
  const call = [{ type: "toolCall", id: "call-1", name: "bash", arguments: {} }];
  assert.deepEqual(analyzeTurn(fakeManager([before]), record), { complete: true, pendingToolCallIds: [] });
  assert.equal(analyzeTurn(fakeManager([before, entry("b", "a", user("x"))]), record).complete, false);
  assert.deepEqual(
    analyzeTurn(fakeManager([before, entry("b", "a", user("x")), entry("c", "b", assistant("toolUse", call))]), record),
    { complete: false, pendingToolCallIds: ["call-1"] },
  );
  // An identifier that is not well-formed text still blocks completion but is not reported.
  const malformed = [{ type: "toolCall", id: "call-\uD800", name: "bash", arguments: {} }];
  assert.deepEqual(
    analyzeTurn(fakeManager([before, entry("b", "a", user("x")), entry("c", "b", assistant("toolUse", malformed))]), record),
    { complete: false, pendingToolCallIds: [] },
  );
  assert.equal(
    analyzeTurn(fakeManager([before, entry("b", "a", user("x")), entry("c", "b", assistant("toolUse", call)),
      entry("d", "c", toolResult("call-1"))]), record).complete,
    false,
  );
  assert.equal(
    analyzeTurn(fakeManager([before, entry("b", "a", user("x")), entry("c", "b", assistant("toolUse", call)),
      entry("d", "c", toolResult("call-1")), entry("e", "d", assistant("stop"))]), record).complete,
    true,
  );
  // After Pi's run settled, any ending stop reason completes the turn.
  for (const reason of ["stop", "length", "error", "aborted"]) {
    const branch = [before, entry("b", "a", user("x")), entry("c", "b", assistant(reason))];
    assert.equal(analyzeTurn(fakeManager(branch), record, true).complete, true, reason);
  }
  // From history alone Pi may still retry an error or recover from a length stop.
  for (const [reason, complete] of [["stop", true], ["aborted", true], ["length", false], ["error", false]]) {
    const branch = [before, entry("b", "a", user("x")), entry("c", "b", assistant(reason))];
    assert.equal(analyzeTurn(fakeManager(branch), record).complete, complete, reason);
  }
  // A tool executed before a retryable error, then a crash during the retry.
  assert.equal(
    analyzeTurn(fakeManager([before, entry("b", "a", user("x")), entry("c", "b", assistant("toolUse", call)),
      entry("d", "c", toolResult("call-1")), entry("e", "d", assistant("error"))]), record).complete,
    false,
  );
  // A tool batch that ended the run settles on its tool result.
  const terminated = [before, entry("b", "a", user("x")), entry("c", "b", assistant("toolUse", call)),
    entry("d", "c", toolResult("call-1"))];
  assert.equal(analyzeTurn(fakeManager(terminated), record, true).complete, true);
  assert.equal(analyzeTurn(fakeManager(terminated), record).complete, false);
  assert.equal(
    analyzeTurn(fakeManager([before, entry("b", "a", user("x")), entry("c", "b", assistant("toolUse", call))]), record, true)
      .complete,
    false,
  );
  // A recorded position that left the active branch, or shrank, is uncertain.
  assert.equal(analyzeTurn(fakeManager([entry("z", null, user("x"))]), record).complete, false);
  assert.equal(analyzeTurn(fakeManager([before], 0), record).complete, false);
  // After a crash, a running turn with no native messages is uncertain; a settled one is not.
  const running = { leaf_id: "a", entry_count: 1, state: "running" };
  assert.equal(analyzeTurn(fakeManager([before]), running).complete, false);
  assert.equal(analyzeTurn(fakeManager([before]), running, true).complete, true);
  assert.equal(analyzeTurn(fakeManager([before]), { ...running, state: "complete" }).complete, true);
  // A leaf past the recorded count marks a damaged record.
  const ended = [before, entry("b", "a", user("x"))];
  assert.equal(analyzeTurn(fakeManager(ended), { leaf_id: "b", entry_count: 1 }).complete, false);
  // A completed record whose leaf left the branch judges the branch's latest turn.
  const done = { ...record, state: "complete" };
  const moved = [entry("z", null, user("x")), entry("y", "z", assistant("stop"))];
  assert.equal(analyzeTurn(fakeManager(moved), done).complete, true);
  assert.equal(analyzeTurn(fakeManager([...moved, entry("w", "y", user("again"))]), done).complete, false);
  assert.equal(analyzeTurn(fakeManager([...moved.slice(0, 1), entry("y", "z", assistant("toolUse", call))]), done).complete, false);
});

// --- Runtime gate with a fake durable handle -------------------------------------------------

function runtimeInput() {
  return {
    agentName: "pi-test",
    baseDir: "/tmp",
    config: {},
    runtimeContext: {
      artifacts: {},
      environment: { control_location: "external_control", environment_id: "e", ownership: "caller_owned", provider: "local" },
      invocation_id: "start",
      request_id: "request-start",
      runtime_id: "runtime-1",
    },
  };
}

function invocation(id) {
  return { ...runtimeInput().runtimeContext, invocation_id: id, request_id: `request-${id}` };
}

function fakeDurable({ recovery = false, finish = [] } = {}) {
  const state = { recovery, began: [], uncertain: 0, identityOk: true, finish: [...finish] };
  return {
    state,
    durable: {
      sessionId: "native-1",
      recoveryWarnings: recovery
        ? [{ stage: "start", code: "session_recovery_required", message: "uncertain", retryable: false }]
        : [],
      confirmIdentity() {
        if (!state.identityOk) throw new LifecycleError("session_identity_changed", "changed");
      },
      async beginTurn(identity, acknowledge) {
        if (state.recovery && !acknowledge) return false;
        state.began.push(identity);
        state.recovery = false;
        return true;
      },
      markUncertain() {
        state.uncertain += 1;
        state.recovery = true;
      },
      async finishTurn() {
        const result = state.finish.length === 0 ? true : state.finish.shift();
        if (!result) state.recovery = true;
        return result;
      },
    },
  };
}

function durableRuntime(durable, prompt) {
  let turnCount = 0;
  const prompts = [];
  const runtime = new PiAdapterRuntime({
    async create() {
      return {
        durable,
        get turnCount() {
          return turnCount;
        },
        async prompt(text) {
          prompts.push(text);
          if (prompt !== undefined) return prompt(text);
          turnCount += 1;
          return { accepted: true, turnStarted: true, turnCount, text: `reply:${text}`, stopReason: "stop" };
        },
        async stop() {},
        async check() {
          throw new Error("unused");
        },
      };
    },
  });
  return { runtime, prompts };
}

test("start reports the durable identity and recovery warnings; results always confirm it", async () => {
  const { durable } = fakeDurable({ recovery: true });
  const { runtime } = durableRuntime(durable);
  const output = await runtime.start(runtimeInput());
  assert.deepEqual(output, {
    session_id: "native-1",
    recovery_warnings: [{ stage: "start", code: "session_recovery_required", message: "uncertain", retryable: false }],
  });
  const unsupported = await runtime.invoke({ input: { messages: [] } }, invocation("one"));
  assert.equal(unsupported.session_id, "native-1");
  assert.equal(unsupported.error.code, "pi_unsupported_input");
});

test("in-memory starts return no durable identity and results carry none", async () => {
  const runtime = new PiAdapterRuntime({
    async create() {
      return {
        async prompt() {
          return { accepted: true, turnStarted: true, turnCount: 1, text: "ok", stopReason: "stop" };
        },
        async stop() {},
      };
    },
  });
  assert.equal(await runtime.start(runtimeInput()), undefined);
  const result = await runtime.invoke({ input: "x" }, invocation("one"));
  assert.equal(result.status, "succeeded");
  assert.equal("session_id" in result, false);
});

test("an uncertain earlier turn blocks model work until acknowledgment and never replays", async () => {
  const { durable, state } = fakeDurable({ recovery: true });
  const { runtime, prompts } = durableRuntime(durable);
  await runtime.start(runtimeInput());

  const denied = await runtime.invoke({ input: "new work" }, invocation("one"));
  assert.equal(denied.status, "failed");
  assert.equal(denied.error.code, "session_recovery_required");
  assert.equal(denied.session_id, "native-1");
  assert.deepEqual(prompts, []);

  const allowed = await runtime.invoke({ input: "reviewed", acknowledge_recovery: true }, invocation("two"));
  assert.equal(allowed.status, "succeeded");
  assert.deepEqual(prompts, ["reviewed"]);
  assert.deepEqual(state.began, [{ requestId: "request-two", invocationId: "two" }]);
  const next = await runtime.invoke({ input: "ordinary" }, invocation("three"));
  assert.equal(next.status, "succeeded");
});

test("a live turn without confirmed native completion closes the recovery gate", async () => {
  const { durable } = fakeDurable({ finish: [false] });
  const { runtime, prompts } = durableRuntime(durable);
  await runtime.start(runtimeInput());
  const uncertain = await runtime.invoke({ input: "one" }, invocation("one"));
  assert.equal(uncertain.status, "failed");
  assert.equal(uncertain.error.code, "session_recovery_required");
  assert.deepEqual(uncertain.output, { response: "reply:one" });
  const blocked = await runtime.invoke({ input: "two" }, invocation("two"));
  assert.equal(blocked.error.code, "session_recovery_required");
  assert.deepEqual(prompts, ["one"]);
});

test("an extension shutdown during an uncertain turn still retires the runtime", async () => {
  const { durable } = fakeDurable({ finish: [false] });
  const { runtime } = durableRuntime(durable, async () => ({
    accepted: true, turnStarted: true, turnCount: 1, stopReason: "aborted", shutdownRequested: true,
  }));
  await runtime.start(runtimeInput());
  const result = await runtime.invoke({ input: "x" }, invocation("one"));
  assert.equal(result.error.code, "session_recovery_required");
  await assert.rejects(
    runtime.invoke({ input: "y", acknowledge_recovery: true }, invocation("two")),
    { code: "pi_runtime_unusable" },
  );
});

test("a terminal-interface runtime refuses a selected conversation before starting", async () => {
  let created = 0;
  const runtime = new PiAdapterRuntime({ async create() { created += 1; throw new Error("unreachable"); } });
  const input = runtimeInput();
  input.config = { harness: { settings: { sdk: { enabled: false }, interfaces: { terminal: {} } } } };
  input.runtimeContext.state_dir = "/tmp/unused";
  input.runtimeContext.session_ref = { schema_version: "fabric.session_ref/v1alpha1", adapter_id: "nvidia.fabric.pi", session_id: "x" };
  await assert.rejects(runtime.start(input), { code: "session_resume_unsupported" });
  assert.equal(created, 0);
});

test("a rejected prompt with a shutdown request keeps an in-memory runtime usable, as before", async () => {
  let calls = 0;
  const { runtime } = durableRuntime(undefined, async () => {
    calls += 1;
    return calls === 1
      ? { accepted: false, turnStarted: false, turnCount: 0, shutdownRequested: true }
      : { accepted: true, turnStarted: true, turnCount: 1, text: "ok", stopReason: "stop" };
  });
  await runtime.start(runtimeInput());
  assert.equal((await runtime.invoke({ input: "x" }, invocation("one"))).error.code, "pi_prompt_rejected");
  assert.equal((await runtime.invoke({ input: "y" }, invocation("two"))).status, "succeeded");
});

test("a failed completion write keeps the recovery gate closed", async (t) => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-tracker-")));
  t.after(() => rm(root, { recursive: true, force: true }));
  const store = await sessionStore(root, true);
  // A successful start's prepareStore creates the turn folder.
  await mkdir(store.turnsDir, { mode: 0o700 });
  const file = join(store.sessionsDir, "native.jsonl");
  await writeFile(file, lines(header()));
  const branch = [];
  const manager = {
    getBranch: () => branch,
    getEntryCount: () => branch.length,
    getLeafId: () => branch.at(-1)?.id ?? null,
    getSessionId: () => SESSION_ID,
    getSessionFile: () => file,
  };
  const selected = { sessionId: SESSION_ID, file, original: { size: 0, sha256: "" } };
  const tracker = await PiTurnTracker.open(store, selected, manager);
  assert.deepEqual(tracker.warnings, []);
  assert.equal(await tracker.begin({ requestId: "one" }, false), true);
  branch.push(entry("a", null, user("x")), entry("b", "a", assistant("stop")));
  // The native sync fails: no completion, gate closed, runtime still usable.
  await rm(file);
  assert.equal(await tracker.finish(), false);
  assert.equal(await tracker.begin({ requestId: "two" }, false), false);
  const record = JSON.parse(await readFile(join(store.turnsDir, `${SESSION_ID}.json`), "utf8"));
  assert.equal(record.state, "running");
  assert.equal(record.request_id, "one");
  if (!POSIX || process.getuid?.() === 0) return;
  // The native sync succeeds but the completion record cannot be written.
  await writeFile(file, lines(header()));
  assert.equal(await tracker.begin({ requestId: "three" }, true), true);
  branch.push(entry("c", "b", user("y")), entry("d", "c", assistant("stop")));
  await chmod(store.turnsDir, 0o500);
  t.after(() => chmod(store.turnsDir, 0o700).catch(() => {}));
  assert.equal(await tracker.finish(), false);
  await chmod(store.turnsDir, 0o700);
  assert.equal(await tracker.begin({ requestId: "four" }, false), false);
  const kept = JSON.parse(await readFile(join(store.turnsDir, `${SESSION_ID}.json`), "utf8"));
  assert.equal(kept.state, "running");
  assert.equal(kept.request_id, "three");
});

test("a thrown Pi turn stays uncertain and an identity change makes the runtime unusable", async () => {
  const { durable, state } = fakeDurable();
  const { runtime } = durableRuntime(durable, async () => {
    throw new Error("crashed");
  });
  await runtime.start(runtimeInput());
  await assert.rejects(runtime.invoke({ input: "x" }, invocation("one")), /crashed/);
  assert.equal(state.uncertain, 1);

  const second = fakeDurable();
  const { runtime: changed } = durableRuntime(second.durable);
  await changed.start(runtimeInput());
  second.state.identityOk = false;
  await assert.rejects(changed.invoke({ input: "x" }, invocation("one")), { code: "session_identity_changed" });
  second.state.identityOk = true;
  await assert.rejects(changed.invoke({ input: "x" }, invocation("two")), { code: "pi_runtime_unusable" });
});

// --- Real Pi SDK resume against a deterministic model endpoint ------------------------------

async function modelEndpoint(toolCalls = []) {
  const requests = [];
  const pendingCalls = [...toolCalls];
  const server = createServer(async (request, response) => {
    const chunks = [];
    for await (const chunk of request) chunks.push(chunk);
    requests.push(JSON.parse(Buffer.concat(chunks).toString("utf8")));
    const frame = (value) =>
      `data: ${JSON.stringify({ id: `c-${requests.length}`, object: "chat.completion.chunk", created: 0, model: "m", ...value })}\n\n`;
    response.writeHead(200, { "content-type": "text/event-stream" });
    // Answer the next scripted tool call once per user prompt, then finish with text.
    const last = JSON.parse(Buffer.concat(chunks).toString("utf8")).messages.at(-1);
    if (last?.role === "user" && pendingCalls.length > 0) {
      const call = pendingCalls.shift();
      response.end(
        frame({ choices: [{ index: 0, delta: { role: "assistant", tool_calls: [{ index: 0, id: call.id, type: "function",
          function: { name: call.name, arguments: JSON.stringify(call.arguments) } }] }, finish_reason: "tool_calls" }] })
          + "data: [DONE]\n\n",
      );
      return;
    }
    response.end(
      frame({ choices: [{ index: 0, delta: { role: "assistant", content: `answer-${requests.length}` }, finish_reason: "stop" }] })
        + frame({ choices: [], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } })
        + "data: [DONE]\n\n",
    );
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  return {
    requests,
    url: `http://127.0.0.1:${server.address().port}/v1`,
    async close() {
      server.closeAllConnections();
      await new Promise((resolve) => server.close(resolve));
    },
  };
}

async function fixture(t, toolCalls = []) {
  const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-resume-")));
  const workspace = join(root, "workspace");
  const stateDir = join(root, "state");
  await mkdir(workspace);
  await mkdir(stateDir, { mode: 0o700 });
  const endpoint = await modelEndpoint(toolCalls);
  t.after(async () => {
    await endpoint.close();
    await rm(root, { recursive: true, force: true });
  });
  return { root, workspace, stateDir, endpoint };
}

function piInput({ workspace, stateDir, endpoint }, { sessionRef, runtimeId = "runtime-1" } = {}) {
  return {
    agentName: "resume-test",
    baseDir: workspace,
    config: {
      models: {
        default: { provider: "nvidia", model: "openai/gpt-oss-20b", base_url: endpoint.url, api_key_env: "TEST_API_KEY" },
      },
      tools: { enabled: [] },
    },
    runtimeContext: {
      artifacts: {},
      environment: {
        control_location: "external_control",
        environment_id: "resume-test",
        ownership: "caller_owned",
        provider: "local",
        workspace,
        env: { TEST_API_KEY: "unused" },
      },
      invocation_id: "start",
      request_id: "start",
      runtime_id: runtimeId,
      ...(stateDir === undefined ? {} : { state_dir: stateDir }),
      ...(sessionRef === undefined ? {} : { session_ref: sessionRef }),
    },
  };
}

function reference(sessionId, adapterId = "nvidia.fabric.pi") {
  return { schema_version: "fabric.session_ref/v1alpha1", adapter_id: adapterId, session_id: sessionId };
}

async function withRuntime(input, body) {
  const runtime = new PiAdapterRuntime(new PiSdkSessionFactory());
  try {
    const output = await runtime.start(input);
    return await body(runtime, output);
  } finally {
    await runtime.stop();
  }
}

function lastUserTexts(request) {
  return request.messages.filter((message) => message.role === "user").map((message) => JSON.stringify(message.content));
}

async function snapshot(stateDir) {
  const files = {};
  for (const folder of ["", "pi-sessions", ".fabric-turns"]) {
    const path = join(stateDir, folder);
    let names = [];
    try {
      names = await readdir(path);
    } catch {
      continue;
    }
    for (const name of names) {
      const info = await stat(join(path, name));
      if (info.isFile()) files[join(folder, name)] = await readFile(join(path, name), "utf8");
    }
  }
  return files;
}

test("resumes the selected conversation with the same native identity and a new runtime", { skip }, async (t) => {
  const env = await fixture(t);
  const seed = async (text, runtimeId) =>
    withRuntime(piInput(env, { runtimeId }), async (runtime, output) => {
      const result = await runtime.invoke({ input: text }, invocation(runtimeId));
      assert.equal(result.status, "succeeded");
      assert.equal(result.session_id, output.session_id);
      assert.deepEqual(output.recovery_warnings, []);
      return output.session_id;
    });
  const a = await seed("Remember: the project codename is Cedar.", "seed-a");
  const b = await seed("Remember: the project codename is Birch.", "seed-b");
  assert.notEqual(a, b);

  const before = env.endpoint.requests.length;
  await withRuntime(piInput(env, { sessionRef: reference(a), runtimeId: "resume-a" }), async (runtime, output) => {
    assert.deepEqual(output, { session_id: a, recovery_warnings: [] });
    const result = await runtime.invoke({ input: "What is the project codename?" }, invocation("ask"));
    assert.equal(result.status, "succeeded");
    assert.equal(result.session_id, a);
  });
  const resumed = env.endpoint.requests[before];
  const sent = JSON.stringify(resumed.messages);
  assert.match(sent, /Cedar/);
  assert.doesNotMatch(sent, /Birch/);
  // The earlier request appears once: history is restored, never replayed.
  assert.equal(lastUserTexts(resumed).filter((text) => text.includes("Cedar")).length, 1);
  assert.match(sent, /answer-1/);

  await withRuntime(piInput(env, { runtimeId: "fresh" }), async (runtime, output) => {
    assert.notEqual(output.session_id, a);
    assert.notEqual(output.session_id, b);
    await runtime.invoke({ input: "Hello" }, invocation("fresh"));
  });
  const fresh = JSON.stringify(env.endpoint.requests.at(-1).messages);
  assert.doesNotMatch(fresh, /Cedar|Birch/);
});

test("reopens an empty conversation saved before its first prompt", { skip }, async (t) => {
  const env = await fixture(t);
  const id = await withRuntime(piInput(env), async (_runtime, output) => output.session_id);
  assert.equal(env.endpoint.requests.length, 0);
  await withRuntime(piInput(env, { sessionRef: reference(id) }), async (runtime, output) => {
    assert.deepEqual(output, { session_id: id, recovery_warnings: [] });
    await runtime.invoke({ input: "first" }, invocation("first"));
  });
  assert.equal(lastUserTexts(env.endpoint.requests[0]).length, 1);
});

test("a failed resume of an empty conversation leaves conversation state unchanged", { skip }, async (t) => {
  const env = await fixture(t);
  const id = await withRuntime(piInput(env), async (_runtime, output) => output.session_id);
  // Loosen permissions and drop the turn folder to show validation itself changes nothing.
  // The conversation stores are compared; Pi's own agent folder (pi-agent) is not.
  await rm(join(env.stateDir, ".fabric-turns"), { recursive: true });
  if (POSIX) await chmod(join(env.stateDir, "pi-sessions"), 0o755);
  const before = await snapshot(env.stateDir);
  const failing = piInput(env, { sessionRef: reference(id) });
  failing.config.tools.enabled = ["not-a-registered-tool"];
  await assert.rejects(new PiSdkSessionFactory().create(failing), { code: "pi_tool_missing" });
  assert.deepEqual(await snapshot(env.stateDir), before);
  assert.equal((await readdir(env.stateDir)).includes(".fabric-turns"), false);
  if (POSIX) assert.equal((await stat(join(env.stateDir, "pi-sessions"))).mode & 0o777, 0o755);
  // A successful resume then makes the stores private again.
  await withRuntime(piInput(env, { sessionRef: reference(id) }), async (_runtime, output) => {
    assert.equal(output.session_id, id);
  });
  if (POSIX) assert.equal((await stat(join(env.stateDir, "pi-sessions"))).mode & 0o777, 0o700);
  assert.equal((await stat(join(env.stateDir, ".fabric-turns"))).isDirectory(), true);
});

test("a stop after a start that failed in the host restores retained state", { skip: skip || (!POSIX && "POSIX permissions") }, async (t) => {
  const env = await fixture(t);
  const id = await withRuntime(piInput(env), async (_runtime, output) => output.session_id);
  await rm(join(env.stateDir, ".fabric-turns"), { recursive: true });
  const file = await sessionFile(env.stateDir);
  await chmod(join(env.stateDir, "pi-sessions"), 0o755);
  await chmod(file, 0o644);
  await chmod(join(env.stateDir, "session-index.json"), 0o644);
  const before = await snapshot(env.stateDir);
  const modes = async () => Promise.all(
    [join(env.stateDir, "pi-sessions"), file, join(env.stateDir, "session-index.json")]
      .map(async (path) => (await stat(path)).mode & 0o777),
  );

  // The adapter's start succeeds; then the host fails the start (for example an
  // unavailable health channel) and stops the runtime with startFailed.
  const runtime = new PiAdapterRuntime(new PiSdkSessionFactory());
  const output = await runtime.start(piInput(env, { sessionRef: reference(id) }));
  assert.equal(output.session_id, id);
  assert.deepEqual(await modes(), [0o700, 0o600, 0o600]);
  assert.notDeepEqual(await snapshot(env.stateDir), before);
  await runtime.stop({ startFailed: true });

  assert.deepEqual(await snapshot(env.stateDir), before);
  assert.deepEqual(await modes(), [0o755, 0o644, 0o644]);
  assert.equal((await readdir(env.stateDir)).includes(".fabric-turns"), false);

  // An ordinary stop keeps what the start wrote.
  const kept = new PiAdapterRuntime(new PiSdkSessionFactory());
  await kept.start(piInput(env, { sessionRef: reference(id) }));
  await kept.stop();
  assert.notDeepEqual(await snapshot(env.stateDir), before);
  assert.deepEqual(await modes(), [0o700, 0o600, 0o600]);
});

const unprivileged = POSIX && process.getuid?.() !== 0 ? false : "needs POSIX permissions enforced";

test("a resume that cannot prepare the store restores the permissions it changed", { skip: skip || unprivileged }, async (t) => {
  const env = await fixture(t);
  const id = await withRuntime(piInput(env), async (_runtime, output) => output.session_id);
  await rm(join(env.stateDir, ".fabric-turns"), { recursive: true });
  await chmod(join(env.stateDir, "pi-sessions"), 0o755);
  const before = await snapshot(env.stateDir);
  // The turn folder cannot be created after the session folder was tightened.
  await chmod(env.stateDir, 0o500);
  t.after(() => chmod(env.stateDir, 0o700).catch(() => {}));
  await assert.rejects(new PiSdkSessionFactory().create(piInput(env, { sessionRef: reference(id) })));
  await chmod(env.stateDir, 0o700);
  assert.deepEqual(await snapshot(env.stateDir), before);
  assert.equal((await stat(join(env.stateDir, "pi-sessions"))).mode & 0o777, 0o755);
});

test("a fresh start whose index cannot be written leaves no conversation behind", { skip: skip || unprivileged }, async (t) => {
  const env = await fixture(t);
  await withRuntime(piInput(env), async () => {});
  const before = await snapshot(env.stateDir);
  await chmod(env.stateDir, 0o500);
  t.after(() => chmod(env.stateDir, 0o700).catch(() => {}));
  await assert.rejects(new PiSdkSessionFactory().create(piInput(env)));
  await chmod(env.stateDir, 0o700);
  assert.deepEqual(await snapshot(env.stateDir), before);
});

test("a repeated stop retries a failed start rollback", { skip: skip || unprivileged }, async (t) => {
  const env = await fixture(t);
  const runtime = new PiAdapterRuntime(new PiSdkSessionFactory());
  await runtime.start(piInput(env));
  const sessions = join(env.stateDir, "pi-sessions");
  await chmod(sessions, 0o500);
  t.after(() => chmod(sessions, 0o700).catch(() => {}));
  await assert.rejects(runtime.stop({ startFailed: true }), { code: "pi_session_rollback_failed" });
  assert.equal((await readdir(sessions)).length, 1);
  await chmod(sessions, 0o700);
  await runtime.stop();
  assert.deepEqual(await readdir(sessions), []);
  assert.deepEqual(JSON.parse(await readFile(join(env.stateDir, "session-index.json"), "utf8")).sessions, {});
});

test("a failed fresh start leaves existing store folders unchanged", { skip: skip || (!POSIX && "POSIX permissions") }, async (t) => {
  const env = await fixture(t);
  await withRuntime(piInput(env), async () => {});
  await rm(join(env.stateDir, ".fabric-turns"), { recursive: true });
  await chmod(join(env.stateDir, "pi-sessions"), 0o755);
  const before = await snapshot(env.stateDir);
  const failing = piInput(env);
  failing.config.tools.enabled = ["not-a-registered-tool"];
  await assert.rejects(new PiSdkSessionFactory().create(failing), { code: "pi_tool_missing" });
  assert.deepEqual(await snapshot(env.stateDir), before);
  assert.equal((await readdir(env.stateDir)).includes(".fabric-turns"), false);
  assert.equal((await stat(join(env.stateDir, "pi-sessions"))).mode & 0o777, 0o755);
});

test("a failed start rolls back even when its session file is already gone", { skip }, async (t) => {
  const env = await fixture(t);
  const runtime = new PiAdapterRuntime(new PiSdkSessionFactory());
  await runtime.start(piInput(env));
  await rm(await sessionFile(env.stateDir));
  await runtime.stop({ startFailed: true });
  assert.deepEqual(JSON.parse(await readFile(join(env.stateDir, "session-index.json"), "utf8")).sessions, {});
});

test("a fresh start never publishes an index too large to read back", { skip }, async (t) => {
  const env = await fixture(t);
  await withRuntime(piInput(env), async () => {});
  const indexPath = join(env.stateDir, "session-index.json");
  const index = JSON.parse(await readFile(indexPath, "utf8"));
  // Fill the index to just under the 4 MiB read limit; each filler adds a fixed length.
  let size = JSON.stringify(index).length;
  for (let n = 0; size < 4 * 1024 * 1024 - 120; n += 1) {
    const id = `filler-${String(n).padStart(7, "0")}`;
    index.sessions[id] = `${id}.jsonl`;
    size += `,"${id}":"${id}.jsonl"`.length;
  }
  assert.ok(JSON.stringify(index).length < 4 * 1024 * 1024 - 60);
  await writeFile(indexPath, `${JSON.stringify(index)}\n`);
  const before = await snapshot(env.stateDir);
  await assert.rejects(new PiSdkSessionFactory().create(piInput(env)), { code: "session_incompatible" });
  assert.deepEqual(await snapshot(env.stateDir), before);
});

test("a stop after a failed fresh start removes the conversation", { skip }, async (t) => {
  const env = await fixture(t);
  const runtime = new PiAdapterRuntime(new PiSdkSessionFactory());
  await runtime.start(piInput(env));
  await runtime.stop({ startFailed: true });
  assert.deepEqual(await readdir(join(env.stateDir, "pi-sessions")), []);
  assert.deepEqual(JSON.parse(await readFile(join(env.stateDir, "session-index.json"), "utf8")).sessions, {});
});

test("a completed turn with a real tool call needs no acknowledgment on resume", { skip }, async (t) => {
  const env = await fixture(t, [{ id: "call-read-1", name: "read", arguments: { path: "note.txt" } }]);
  await writeFile(join(env.workspace, "note.txt"), "Cedar\n");
  const input = (sessionRef) => {
    const value = piInput(env, { sessionRef });
    value.config.tools.enabled = ["read"];
    return value;
  };
  const id = await withRuntime(input(), async (runtime, output) => {
    const result = await runtime.invoke({ input: "Read note.txt." }, invocation("one"));
    assert.equal(result.status, "succeeded");
    const second = await runtime.invoke({ input: "Thanks." }, invocation("two"));
    assert.equal(second.status, "succeeded");
    return output.session_id;
  });
  const roles = (await nativeEntries(await sessionFile(env.stateDir)))
    .filter((record) => record.type === "message" && record.message.role !== "system")
    .map((record) => record.message.role);
  assert.deepEqual(roles, ["user", "assistant", "toolResult", "assistant", "user", "assistant"]);
  const record = JSON.parse(await readFile(join(env.stateDir, ".fabric-turns", `${id}.json`), "utf8"));
  assert.equal(record.state, "complete");
  await withRuntime(input(reference(id)), async (_runtime, output) => {
    assert.deepEqual(output.recovery_warnings, []);
  });
});

test("an adapter start failure that cannot be rolled back reports unconfirmed cleanup", { skip: skip || unprivileged }, async (t) => {
  const env = await fixture(t);
  const id = await withRuntime(piInput(env), async (runtime, output) => {
    await runtime.invoke({ input: "Hello." }, invocation("one"));
    return output.session_id;
  });
  // The rollback opens the session file for writing; a read-only file makes it fail.
  const file = await sessionFile(env.stateDir);
  await chmod(file, 0o400);
  t.after(() => chmod(file, 0o600).catch(() => {}));
  const failing = piInput(env, { sessionRef: reference(id) });
  failing.config.tools.enabled = ["not-a-registered-tool"];
  await assert.rejects(new PiSdkSessionFactory().create(failing), (error) => {
    assert.equal(error.code, "cleanup_unconfirmed");
    assert.deepEqual(error.metadata, { start_error_code: "pi_tool_missing" });
    return true;
  });
});

test("a failed fresh start removes the conversation it created", { skip }, async (t) => {
  const env = await fixture(t);
  const failing = piInput(env);
  failing.config.tools.enabled = ["not-a-registered-tool"];
  await assert.rejects(new PiSdkSessionFactory().create(failing), { code: "pi_tool_missing" });
  assert.deepEqual(await readdir(join(env.stateDir, "pi-sessions")), []);
  const index = JSON.parse(await readFile(join(env.stateDir, "session-index.json"), "utf8"));
  assert.deepEqual(index.sessions, {});
});

test("keeps the in-memory behavior without a state folder", { skip }, async (t) => {
  const env = await fixture(t);
  await withRuntime(piInput({ ...env, stateDir: undefined }), async (runtime, output) => {
    assert.equal(output, undefined);
    const result = await runtime.invoke({ input: "x" }, invocation("x"));
    assert.equal("session_id" in result, false);
  });
  assert.deepEqual(await readdir(env.stateDir), []);
});

test("keeps native history and indexes private", { skip: skip || (!POSIX && "POSIX permissions") }, async (t) => {
  const env = await fixture(t);
  const id = await withRuntime(piInput(env), async (runtime, output) => {
    await runtime.invoke({ input: "x" }, invocation("x"));
    return output.session_id;
  });
  const sessions = join(env.stateDir, "pi-sessions");
  const [file] = await readdir(sessions);
  assert.match(file, new RegExp(`_${id}\\.jsonl$`));
  for (const [path, mode] of [
    [sessions, 0o700],
    [join(env.stateDir, ".fabric-turns"), 0o700],
    [join(sessions, file), 0o600],
    [join(env.stateDir, "session-index.json"), 0o600],
    [join(env.stateDir, ".fabric-turns", `${id}.json`), 0o600],
  ]) {
    assert.equal((await stat(path)).mode & 0o777, mode, path);
  }
});

test("applies the current workspace to a resumed conversation", { skip }, async (t) => {
  const env = await fixture(t);
  const id = await withRuntime(piInput(env), async (_runtime, output) => output.session_id);
  const moved = join(env.root, "moved-workspace");
  await mkdir(moved);
  const handle = await new PiSdkSessionFactory().create(piInput({ ...env, workspace: moved }, { sessionRef: reference(id) }));
  try {
    assert.equal(handle.session.sessionManager.getCwd(), moved);
    assert.equal(handle.durable.sessionId, id);
  } finally {
    await handle.stop();
  }
});

async function sessionFile(stateDir) {
  const [file] = await readdir(join(stateDir, "pi-sessions"));
  return join(stateDir, "pi-sessions", file);
}

async function nativeEntries(path) {
  return (await readFile(path, "utf8")).trim().split("\n").map((line) => JSON.parse(line)).slice(1);
}

test("requires acknowledgment after a crash left a tool call unfinished", { skip }, async (t) => {
  const env = await fixture(t);
  const id = await withRuntime(piInput(env), async (runtime, output) => {
    await runtime.invoke({ input: "Prepare the invoice." }, invocation("one"));
    return output.session_id;
  });
  // Simulate a host killed after the model requested a tool but before its result.
  const path = await sessionFile(env.stateDir);
  const entries = await nativeEntries(path);
  const leaf = entries.at(-1).id;
  const now = new Date().toISOString();
  await appendFile(path, lines(
    { type: "message", id: "crash001", parentId: leaf, timestamp: now, message: user("Send the invoice.").message },
    { type: "message", id: "crash002", parentId: "crash001", timestamp: now, message: assistant("toolUse", [
      { type: "toolCall", id: "call-1", name: "bash", arguments: { command: "send" } },
    ]).message },
  ));
  await writeFile(join(env.stateDir, ".fabric-turns", `${id}.json`), JSON.stringify({
    format: "nemo-fabric.pi-turn/v1", session_id: id, state: "running", leaf_id: leaf,
    entry_count: entries.length, request_id: "request-crash", invocation_id: "crash",
  }));

  const before = env.endpoint.requests.length;
  await withRuntime(piInput(env, { sessionRef: reference(id) }), async (runtime, output) => {
    assert.equal(output.session_id, id);
    assert.equal(output.recovery_warnings.length, 1);
    const [warning] = output.recovery_warnings;
    assert.equal(warning.code, "session_recovery_required");
    assert.deepEqual(warning.metadata.pending_tool_call_ids, ["call-1"]);
    assert.equal(warning.metadata.request_id, "request-crash");

    const denied = await runtime.invoke({ input: "Continue." }, invocation("two"));
    assert.equal(denied.error.code, "session_recovery_required");
    assert.equal(env.endpoint.requests.length, before);

    const allowed = await runtime.invoke({ input: "Continue with the reviewed state.", acknowledge_recovery: true },
      invocation("three"));
    assert.equal(allowed.status, "succeeded");
    assert.equal(env.endpoint.requests.length, before + 1);
  });
  const sent = lastUserTexts(env.endpoint.requests.at(-1));
  // Acknowledgment sends only the new request; the unfinished one is not resubmitted.
  assert.equal(sent.filter((text) => text.includes("Send the invoice")).length, 1);
  assert.equal(sent.filter((text) => text.includes("reviewed state")).length, 1);

  // The acknowledged turn completed durably, so the next resume needs no acknowledgment.
  await withRuntime(piInput(env, { sessionRef: reference(id) }), async (_runtime, output) => {
    assert.deepEqual(output.recovery_warnings, []);
  });
});

test("a turn that completed natively before a lost completion record needs no acknowledgment", { skip }, async (t) => {
  const env = await fixture(t);
  const id = await withRuntime(piInput(env), async (_runtime, output) => output.session_id);
  const path = await sessionFile(env.stateDir);
  const setup = await nativeEntries(path);
  await withRuntime(piInput(env, { sessionRef: reference(id) }), async (runtime) => {
    await runtime.invoke({ input: "Finish this." }, invocation("one"));
  });
  // Restore a running record from before that turn, as if the host died before marking it complete.
  await writeFile(join(env.stateDir, ".fabric-turns", `${id}.json`), JSON.stringify({
    format: "nemo-fabric.pi-turn/v1", session_id: id, state: "running", leaf_id: setup.at(-1).id,
    entry_count: setup.length,
  }));
  await withRuntime(piInput(env, { sessionRef: reference(id) }), async (_runtime, output) => {
    assert.deepEqual(output.recovery_warnings, []);
  });
});

test("rejects selection without storage or for another adapter before reading state", { skip }, async (t) => {
  const env = await fixture(t);
  const factory = new PiSdkSessionFactory();
  await assert.rejects(
    factory.create(piInput({ ...env, stateDir: undefined }, { sessionRef: reference("anything") })),
    { code: "session_storage_required" },
  );
  await assert.rejects(
    factory.create(piInput(env, { sessionRef: reference("anything", "nvidia.fabric.hermes") })),
    { code: "session_adapter_mismatch" },
  );
  await assert.rejects(factory.create(piInput(env, { sessionRef: reference("unknown") })), { code: "session_not_found" });
  assert.equal(env.endpoint.requests.length, 0);
});

for (const [description, corrupt, code] of [
  ["truncated", async (path) => writeFile(path, (await readFile(path, "utf8")).slice(0, -1)), "session_incompatible"],
  ["malformed", async (path) => appendFile(path, "{oops\n"), "session_incompatible"],
  ["empty", async (path) => writeFile(path, ""), "session_incompatible"],
  ["missing", async (path) => rm(path), "session_not_found"],
  ["byte-order-marked", async (path) => writeFile(path, Buffer.concat([Buffer.from([0xef, 0xbb, 0xbf]), await readFile(path)])), "session_incompatible"],
  [
    "an older format",
    async (path) => {
      const [first, ...rest] = (await readFile(path, "utf8")).split("\n");
      await writeFile(path, [JSON.stringify({ ...JSON.parse(first), version: 2 }), ...rest].join("\n"));
    },
    "session_incompatible",
  ],
  [
    "identity-mismatched",
    async (path) => {
      const [first, ...rest] = (await readFile(path, "utf8")).split("\n");
      await writeFile(path, [JSON.stringify({ ...JSON.parse(first), id: "someone-else" }), ...rest].join("\n"));
    },
    "session_incompatible",
  ],
  [
    "a symbolic link",
    async (path, t) => {
      const copy = `${path}.copy`;
      await writeFile(copy, await readFile(path));
      await rm(path);
      try {
        await symlink(copy, path);
      } catch (error) {
        // Windows accounts without symlink privilege cannot build this fixture.
        if (!POSIX && error.code === "EPERM") {
          t.skip("symbolic links need privilege on this Windows account");
          return "skipped";
        }
        throw error;
      }
    },
    "session_incompatible",
  ],
]) {
  test(`fails explicitly for ${description} selected state without starting fresh`, { skip }, async (t) => {
    const env = await fixture(t);
    const id = await withRuntime(piInput(env), async (runtime, output) => {
      await runtime.invoke({ input: "Remember Cedar." }, invocation("one"));
      return output.session_id;
    });
    if ((await corrupt(await sessionFile(env.stateDir), t)) === "skipped") return;
    const before = await snapshot(env.stateDir);
    const requests = env.endpoint.requests.length;
    await assert.rejects(new PiSdkSessionFactory().create(piInput(env, { sessionRef: reference(id) })), { code });
    assert.deepEqual(await snapshot(env.stateDir), before);
    assert.equal(env.endpoint.requests.length, requests);
  });
}

for (const [description, index] of [
  ["a duplicate mapping", (id, file) => ({ [id]: file, other: file })],
  ["a path escape", (id) => ({ [id]: "../escape.jsonl" })],
  ["an unknown format", (id, file) => ({ __format: true, [id]: file })],
]) {
  test(`rejects an index with ${description}`, { skip }, async (t) => {
    const env = await fixture(t);
    const id = await withRuntime(piInput(env), async (_runtime, output) => output.session_id);
    const indexPath = join(env.stateDir, "session-index.json");
    const current = JSON.parse(await readFile(indexPath, "utf8"));
    const value = index(id, current.sessions[id]);
    const format = value.__format ? "other" : current.format;
    delete value.__format;
    // Written in the adapter's canonical form, so the specific check rejects it.
    await writeFile(indexPath, `${JSON.stringify({ format, sessions: value })}\n`);
    await assert.rejects(new PiSdkSessionFactory().create(piInput(env, { sessionRef: reference(id) })), {
      code: "session_incompatible",
      message: /invalid|duplicate mapping/,
    });
  });
}

test("rejects an index with a duplicate identity key or another layout", { skip }, async (t) => {
  const env = await fixture(t);
  const id = await withRuntime(piInput(env), async (_runtime, output) => output.session_id);
  const indexPath = join(env.stateDir, "session-index.json");
  const current = JSON.parse(await readFile(indexPath, "utf8"));
  const file = current.sessions[id];
  for (const text of [
    `{"format":${JSON.stringify(current.format)},"sessions":{"${id}":"other.jsonl","${id}":"${file}"}}\n`,
    `${JSON.stringify(current, null, 2)}\n`,
  ]) {
    await writeFile(indexPath, text);
    await assert.rejects(new PiSdkSessionFactory().create(piInput(env, { sessionRef: reference(id) })), {
      code: "session_incompatible",
      message: /expected form or contains a duplicate mapping/,
    });
    // A fresh start fails too rather than overwrite mappings it cannot trust.
    await assert.rejects(new PiSdkSessionFactory().create(piInput(env)), { code: "session_incompatible" });
    assert.equal(await readFile(indexPath, "utf8"), text);
  }
});
