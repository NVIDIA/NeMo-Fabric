// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { access, chmod, mkdir, mkdtemp, readdir, readFile, realpath, rm, stat, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { connect, createServer as createNetServer } from "node:net";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { PiSdkSessionFactory } from "../dist/pi-sdk.js";
import { sdkEnabled } from "../dist/settings.js";
import { PiNativeOnlySessionFactory } from "../dist/native-only.js";
import {
  launcherScript,
  terminalArguments,
  terminalEnabled,
  processIdentity,
  replaceIdentityLookupForTesting,
  supervisorExtension,
  withTerminalInterface,
} from "../dist/terminal.js";
import { runtimeDirectory } from "../dist/agent-directory.js";
import {
  LAUNCHER_ENV_NAMES,
  PiTerminalEnvironmentServer,
  removeSocketDirectory,
  terminalEnvironment,
} from "../dist/terminal-environment.js";
import { fetchTerminalEnvironment } from "../dist/terminal-client.js";

const [major, minor] = process.versions.node.split(".").map(Number);
const skip = major > 22 || (major === 22 && minor >= 19) ? false : "Pi requires Node >=22.19";

/** The factory the adapter's CLI composes: the terminal interface around the SDK session. */
function sessionFactory() {
  return withTerminalInterface(new PiSdkSessionFactory());
}

/** A session handle that records whether it was stopped. */
function fakeHandle(configuration) {
  return {
    configuration,
    stopped: false,
    async prompt() { return { accepted: true, turnStarted: false, turnCount: 0 }; },
    async check() { return { outcome: "passed" }; },
    async stop() { this.stopped = true; },
  };
}

const RUNTIME_KEY = "runtime-key-never-written";
/** Settings that offer the terminal interface, which a runtime runs without the SDK session. */
const TERMINAL = { sdk: { enabled: false }, interfaces: { terminal: {} } };
const TERMINAL_KEY = "terminal-key-from-launcher-environment";
const SYSTEM_PROMPT = "You are the NeMo Fabric terminal test agent.";

async function modelServer() {
  const requests = [];
  const server = createServer(async (request, response) => {
    const chunks = [];
    for await (const chunk of request) chunks.push(chunk);
    requests.push({
      path: request.url,
      authorization: request.headers.authorization,
      body: JSON.parse(Buffer.concat(chunks).toString("utf8")),
    });
    const frame = (value) =>
      `data: ${JSON.stringify({ id: "chatcmpl-1", object: "chat.completion.chunk", created: 0, model: "test-model", ...value })}\n\n`;
    response.writeHead(200, { "content-type": "text/event-stream" });
    response.end(
      frame({ choices: [{ index: 0, delta: { role: "assistant", content: "terminal-answer" }, finish_reason: "stop" }] }) +
        frame({ choices: [], usage: { prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 } }) +
        "data: [DONE]\n\n",
    );
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  return { server, requests, url: `http://127.0.0.1:${server.address().port}/v1` };
}

function startInput(workspace, baseUrl, settings) {
  return {
    agentName: "terminal-test",
    baseDir: workspace,
    config: {
      models: {
        default: {
          provider: "fabric-test",
          model: "test-model",
          base_url: baseUrl,
          api_key_env: "TEST_API_KEY",
          extensions: {
            api: "openai-completions",
            context_window: 32768,
            max_tokens: 1024,
            input: ["text"],
            cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
          },
        },
      },
      instructions: { system: { mode: "replace", content: SYSTEM_PROMPT } },
      tools: { enabled: ["read", "ls"], blocked: [] },
      ...(settings === undefined ? {} : { harness: { settings } }),
    },
    runtimeContext: {
      artifacts: {},
      environment: {
        control_location: "external_control",
        environment_id: "terminal-test",
        ownership: "caller_owned",
        provider: "local",
        workspace,
        env: { TEST_API_KEY: RUNTIME_KEY },
      },
      invocation_id: "start",
      request_id: "start",
      runtime_id: "rt-terminal",
    },
  };
}

/** Run the launcher as a person would: a bare environment plus the model key, from another directory. */
function launch(launcher, home, args, options = {}) {
  const child = spawn("/bin/sh", [launcher, ...args], {
    cwd: home,
    env: options.env ?? { PATH: process.env.PATH, HOME: home, TEST_API_KEY: TERMINAL_KEY },
    stdio: [options.stdin ?? "ignore", "pipe", "pipe"],
  });
  let stdout = "";
  let stderr = "";
  child.stdout.setEncoding("utf8").on("data", (chunk) => { stdout += chunk; });
  child.stderr.setEncoding("utf8").on("data", (chunk) => { stderr += chunk; });
  const exited = new Promise((resolve) => child.once("close", (code, signal) => resolve({ code, signal, stdout, stderr })));
  return { child, exited };
}

async function exists(path) {
  try {
    await access(path);
    return true;
  } catch {
    return false;
  }
}

async function filesUnder(directory) {
  const files = [];
  for (const entry of await readdir(directory, { withFileTypes: true, recursive: true })) {
    if (entry.isFile()) files.push(join(entry.parentPath, entry.name));
  }
  return files;
}

test("terminalEnabled follows interfaces.terminal and its enabled switch", () => {
  assert.equal(terminalEnabled({}), false);
  assert.equal(terminalEnabled({ harness: { settings: { interfaces: {} } } }), false);
  assert.equal(terminalEnabled({ harness: { settings: TERMINAL } }), true);
  assert.equal(terminalEnabled({ harness: { settings: { interfaces: { terminal: { enabled: false } } } } }), false);
  assert.throws(() => terminalEnabled({ harness: { settings: { interfaces: { terminal: true } } } }), /schema/);
});

test("sdkEnabled is on unless sdk.enabled is false", () => {
  assert.equal(sdkEnabled({}), true);
  assert.equal(sdkEnabled({ harness: { settings: { sdk: {} } } }), true);
  assert.equal(sdkEnabled({ harness: { settings: { sdk: { enabled: false } } } }), false);
  assert.throws(() => sdkEnabled({ harness: { settings: { sdk: false } } }), /schema/);
});

test("terminal arguments reproduce the embedded session's isolation and tool policy", () => {
  const plan = {
    workspace: "/work",
    provider: "p",
    model: { id: "m" },
    apiKeyEnv: "K",
    compactionReserveTokens: 1,
    extensionPaths: ["/work/ext.ts"],
    skillPaths: ["/skills/review"],
    toolsEnabled: ["read", "ls"],
    toolsBlocked: ["bash"],
    customTools: [],
    mcpServers: { docs: { type: "http", url: "https://example.com/mcp" } },
  };
  const args = terminalArguments(plan, ["/rt/interfaces/fabric-terminal.ts"]);
  for (const flag of ["--no-approve", "--no-extensions", "--no-skills", "--no-prompt-templates", "--no-themes", "--no-context-files"]) {
    assert.ok(args.includes(flag), flag);
  }
  assert.ok(args.includes("/rt/interfaces/fabric-terminal.ts"));
  assert.deepEqual(args.slice(args.indexOf("--tools"), args.indexOf("--tools") + 2), ["--tools", "read,ls"]);
  assert.deepEqual(args.slice(args.indexOf("--exclude-tools"), args.indexOf("--exclude-tools") + 2), ["--exclude-tools", "bash"]);
  assert.ok(args.includes("builtin:mcp"));
  assert.ok(args.includes("/work/ext.ts"));
  assert.ok(args.includes("/skills/review"));
  assert.ok(terminalArguments({ ...plan, toolsEnabled: [] }, []).includes("--no-tools"));
  assert.throws(() => terminalArguments({ ...plan, toolsBlocked: ["a,b"] }, []), /tool name/);
});

test("the launcher quotes its paths and refuses to run without the tui.json descriptor", () => {
  const script = launcherScript({
    node: "/usr/bin/node",
    helper: "/opt/fabric/terminal-launch.js",
    cli: "/opt/pi/cli.js",
    agentDir: "/a'b",
    sessionDir: "/s",
    workspace: "/w",
    descriptor: "/m",
    runtimeId: "rt-launcher",
    args: ["--no-approve"],
  });
  assert.match(script, /^#!\/bin\/sh\n/);
  assert.match(script, /if \[ ! -e '\/m' \]; then/);
  assert.match(script, /export PI_CODING_AGENT_DIR='\/a'\\''b'/);
  // The launch helper fetches the runtime's environment, then runs the CLI with the arguments.
  assert.match(script, /exec '\/usr\/bin\/node' '--disable-warning=ExperimentalWarning' '\/opt\/fabric\/terminal-launch.js' '\/m' 'rt-launcher' '\/opt\/pi\/cli.js' '--no-approve' "\$@"\n$/);
});

test("the terminal factory passes a session through unchanged without interfaces.terminal", async () => {
  const handle = fakeHandle(undefined);
  const factory = withTerminalInterface({ create: async () => handle });
  assert.equal(await factory.create(startInput("/nonexistent", "http://127.0.0.1:9/v1")), handle);
  await assert.rejects(
    factory.create(startInput("/nonexistent", "http://127.0.0.1:9/v1", { interfaces: { terminal: "on" } })),
    /schema/,
  );
});

test("the terminal factory stops the session when it can't write the terminal interface", async () => {
  const handle = fakeHandle(undefined);
  const factory = withTerminalInterface({ create: async () => assert.fail("the SDK factory ran") },
    { create: async () => handle });
  await assert.rejects(
    factory.create(startInput("/nonexistent", "http://127.0.0.1:9/v1", TERMINAL)),
    (error) => error.code === "pi_terminal_unavailable",
  );
  assert.equal(handle.stopped, true);
});

test("the SDK session runs on the agent directory's files", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-sdk-")));
  const { server, requests, url } = await modelServer();
  const directory = join(workspace, "artifacts", ".fabric", "state", "nvidia.fabric.pi", "terminal-test");
  let session;
  try {
    session = await new PiSdkSessionFactory().create(keptInput(workspace, url, undefined, "rt-sdk", directory));
    // The session only writes Pi's own files.
    assert.equal(await exists(join(directory, "interfaces")), false);
    assert.deepEqual((await readdir(join(directory, "pi-agent"))).sort(), ["SYSTEM.md", "models.json", "settings.json"]);
    assert.equal(session.configuration.agentDir, join(directory, "pi-agent"));
    // A prompt goes out with what the files say: endpoint, model and system prompt.
    const outcome = await session.prompt("hello");
    assert.equal(outcome.text, "terminal-answer");
    assert.equal(requests.length, 1);
    assert.equal(requests[0].body.model, "test-model");
    assert.match(JSON.stringify(requests[0].body.messages[0]), new RegExp(SYSTEM_PROMPT));
    // The SDK keeps the key in memory: the request uses it although models.json only names the variable.
    assert.equal(requests[0].authorization, `Bearer ${RUNTIME_KEY}`);
    assert.equal(session.configuration.provider, "fabric-test");
    assert.equal(session.configuration.apiKeyEnv, "TEST_API_KEY");
    assert.equal(session.configuration.systemPrompt, SYSTEM_PROMPT);
    assert.doesNotMatch(JSON.stringify(session.configuration), new RegExp(RUNTIME_KEY));
  } finally {
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

test("without interfaces.terminal or keep_state, Pi's files live in a temporary directory that stop removes", { skip }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-off-")));
  const { server, url } = await modelServer();
  let session;
  try {
    session = await sessionFactory().create(startInput(workspace, url));
    const { runtimeDir, ephemeral } = session.configuration;
    assert.equal(ephemeral, true);
    assert.equal(runtimeDir.startsWith(join(await realpath(tmpdir()), "nemo-fabric-pi-"))
      || runtimeDir.startsWith(join(tmpdir(), "nemo-fabric-pi-")), true, runtimeDir);
    assert.equal((await stat(runtimeDir)).mode & 0o777, 0o700);
    assert.equal(await exists(join(runtimeDir, "pi-agent", "models.json")), true);
    assert.equal(await exists(join(runtimeDir, "interfaces")), false);
    // Nothing is written under the artifact root.
    assert.equal(await exists(join(workspace, "artifacts")), false);
    await session.stop();
    session = undefined;
    assert.equal(await exists(runtimeDir), false);
  } finally {
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

test("the launcher opens Pi on the runtime's model, key variable and system prompt", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-")));
  const home = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-home-")));
  const { server, requests, url } = await modelServer();
  const directory = join(workspace, "artifacts", ".fabric", "pi", "runtimes", "rt-terminal");
  const launcher = join(directory, "interfaces", "terminal");
  const descriptor = join(directory, "interfaces", "tui.json");
  let session;
  try {
    session = await sessionFactory().create(startInput(workspace, url, TERMINAL));
    // The attachment file is owner-only and versioned, with Pi's own launcher mode.
    assert.equal((await stat(descriptor)).mode & 0o777, 0o600);
    const { env_socket: socket, ...published } = JSON.parse(await readFile(descriptor, "utf8"));
    assert.deepEqual(published, {
      version: 1,
      mode: "launcher",
      launcher: "terminal",
      runtime_id: "rt-terminal",
      workspace,
      agent_dir: join(directory, "pi-agent"),
      session_dir: join(directory, "pi-sessions"),
    });
    // The environment socket is owner-only, in a private directory outside the artifact root.
    assert.match(socket, /nemo-fabric-pi-tui-[^/]+\/env\.sock$/);
    assert.equal((await stat(socket)).mode & 0o777, 0o600);
    assert.equal((await stat(dirname(socket))).mode & 0o777, 0o700);
    assert.equal((await stat(launcher)).mode & 0o777, 0o700);
    assert.equal((await stat(join(directory, "interfaces"))).mode & 0o777, 0o700);
    // As for Hermes's native interfaces, terminal turns aren't observed, so activity is unknown.
    const health = await session.check("ready");
    assert.equal(health.outcome, "passed");
    assert.equal(health.activity, "unknown");
    for (const file of await filesUnder(directory)) {
      assert.doesNotMatch(await readFile(file, "utf8"), new RegExp(RUNTIME_KEY), `${file} holds the runtime's key`);
    }
    const models = JSON.parse(await readFile(join(directory, "pi-agent", "models.json"), "utf8"));
    assert.equal(models.providers["fabric-test"].apiKey, "${TEST_API_KEY}");
    assert.equal(models.providers["fabric-test"].baseUrl, url);

    const run = await launch(launcher, home, ["--print", "say hello"]).exited;
    assert.equal(run.code, 0, run.stderr);
    assert.match(run.stdout, /terminal-answer/);
    assert.equal(requests.length, 1);
    assert.equal(requests[0].path, "/v1/chat/completions");
    // The runtime's key wins over the one in the launcher's environment.
    assert.equal(requests[0].authorization, `Bearer ${RUNTIME_KEY}`);
    assert.equal(requests[0].body.model, "test-model");
    assert.match(JSON.stringify(requests[0].body.messages[0]), new RegExp(SYSTEM_PROMPT));
    assert.deepEqual(requests[0].body.tools.map((tool) => tool.function.name).sort(), ["ls", "read"]);
    // The terminal UI keeps its own session, under the runtime's directory, not the person's home.
    assert.ok((await filesUnder(join(directory, "pi-sessions"))).some((file) => file.endsWith(".jsonl")));
    assert.equal(await exists(join(home, ".pi")), false);

    await session.stop();
    session = undefined;
    assert.equal(await exists(descriptor), false);
    const refused = await launch(launcher, home, ["--print", "again"]).exited;
    assert.equal(refused.code, 1);
    assert.match(refused.stderr, /not running/);
    assert.equal(requests.length, 1);
  } finally {
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
    await rm(home, { recursive: true, force: true });
  }
});

test("stopping the runtime closes an open terminal UI before the session stops", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-stop-")));
  const home = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-home-")));
  const { server, url } = await modelServer();
  const directory = join(workspace, "artifacts", ".fabric", "pi", "runtimes", "rt-terminal");
  const registry = join(directory, "interfaces", "tui.clients");
  let session;
  let terminal;
  try {
    session = await sessionFactory().create(startInput(workspace, url, TERMINAL));
    // RPC mode keeps Pi running without a TTY while its stdin stays open, as a terminal UI would.
    terminal = launch(join(directory, "interfaces", "terminal"), home, ["--mode", "rpc"], { stdin: "pipe" });
    const deadline = Date.now() + 20_000;
    while (!(await exists(registry)) || (await readdir(registry)).length === 0) {
      assert.ok(Date.now() < deadline, "the terminal UI never registered");
      await new Promise((resolve) => setTimeout(resolve, 100));
    }
    assert.deepEqual(await readdir(registry), [String(terminal.child.pid)]);
    // The launch helper registers first; a heartbeat shows Pi itself, and its handlers, are up.
    const registration = join(registry, String(terminal.child.pid));
    const registered = (await stat(registration)).mtimeMs;
    while ((await stat(registration)).mtimeMs === registered) {
      assert.ok(Date.now() < deadline, "the terminal UI never sent a heartbeat");
      await new Promise((resolve) => setTimeout(resolve, 100));
    }

    const started = Date.now();
    await session.stop();
    session = undefined;
    const exit = await terminal.exited;
    // The terminal UI closes itself: shutdown() in TUI mode (exit 0); in RPC mode, which defers
    // shutdown(), its own SIGTERM handler (exit 143). Either way the adapter didn't have to kill it.
    assert.equal(exit.signal, null, "the terminal UI should shut itself down, not be killed");
    assert.ok([0, 143].includes(exit.code), `exit ${exit.code}: ${exit.stderr}`);
    assert.ok(Date.now() - started < 5_000, "stop waited for the terminal UI's grace period to expire");
    assert.equal(await exists(registry), false, "stop leaves the terminal UI registrations behind");
  } finally {
    terminal?.child.kill("SIGKILL");
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
    await rm(home, { recursive: true, force: true });
  }
});

/**
 * A registered terminal UI that doesn't close itself when tui.json goes away, leading its own
 * process group as `openshell sandbox exec --tty` would start it, with a tool's child process in it.
 */
async function fakeTerminal(clients, { ignoreSigterm, recordStart = false, identity = "" }) {
  const source = `
    import { spawn } from "node:child_process";
    import { mkdirSync, writeFileSync } from "node:fs";
    import { join } from "node:path";
    const [clients, ignore, record, terminalModule] = process.argv.slice(1);
    process.on("SIGTERM", () => { if (ignore !== "ignore") process.exit(143); });
    const tool = spawn("sleep", ["60"], { stdio: "ignore" });
    mkdirSync(clients, { recursive: true });
    // As the supervisor extension records it: this process's identity.
    const identity = record === "record"
      ? await (await import(terminalModule)).processIdentity(process.pid) : record;
    const beat = () => {
      try {
        mkdirSync(clients, { recursive: true });
        writeFileSync(join(clients, String(process.pid)), identity);
      } catch {
        // Stop removed the registrations; keep running as a terminal UI would until signalled.
      }
    };
    beat();
    setInterval(beat, 200);
    console.log(tool.pid);
  `;
  const child = spawn(process.execPath, [
    "--input-type=module", "-e", source, clients, ignoreSigterm ? "ignore" : "exit", recordStart ? "record" : identity,
    new URL("../dist/terminal.js", import.meta.url).href,
  ], {
    detached: true,
    stdio: ["ignore", "pipe", "inherit"],
  });
  const tool = await new Promise((resolve) => child.stdout.setEncoding("utf8").once("data", (line) => resolve(Number(line.trim()))));
  const exited = new Promise((resolve) => child.once("exit", (code, signal) => resolve({ code, signal })));
  return { child, tool, exited };
}

function running(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

/** An identity this host's lookup produces the same kind of, but for another process. */
const SAME_KIND_OTHER_IDENTITY = process.platform === "linux" ? "proc:1" : "ps:Thu Jan 1 00:00:00 1970";
/** An identity of the kind this host's lookup doesn't produce. */
const OTHER_KIND_IDENTITY = process.platform === "linux" ? "ps:Thu Jan 1 00:00:00 1970" : "proc:1";

/** Whether a process is gone or a zombie awaiting reaping, within a bounded wait. */
async function terminated(pid, timeoutMs = 3_000) {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    if (!running(pid)) return true;
    try {
      const stat = await readFile(`/proc/${pid}/stat`, "utf8");
      if (stat.slice(stat.lastIndexOf(")") + 2).startsWith("Z")) return true;
    } catch {
      // No /proc: only the liveness probe applies.
    }
    if (Date.now() >= deadline) return false;
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
}

/** Resume a stopped process and report whether it is still running a moment later. */
async function survivesResume(pid) {
  process.kill(pid, "SIGCONT");
  // A pending SIGTERM is delivered on resume, and the fixture's handler exits at once.
  await new Promise((resolve) => setTimeout(resolve, 1_000));
  return running(pid);
}

test("processIdentity identifies a running process by its start time", async () => {
  const identity = await processIdentity(process.pid);
  assert.match(identity, process.platform === "linux" ? /^proc:\d+$/ : /^ps:\S/);
  assert.equal(await processIdentity(process.pid), identity);
});

test("the supervisor registers a terminal UI before it checks the attachment file", { timeout: 30_000 }, async () => {
  const directory = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-supervisor-")));
  try {
    const descriptor = join(directory, "tui.json");
    const clients = join(directory, "tui.clients");
    const extension = join(directory, "fabric-terminal.mjs");
    await writeFile(extension, supervisorExtension(descriptor, clients, "rt-supervisor"));
    // No attachment file: the runtime has withdrawn the interface. A terminal UI that
    // checks now must already be registered, so a stop scanning before this check sees it.
    const host = `
      import { existsSync } from "node:fs";
      import { join } from "node:path";
      const [extension, clients] = process.argv.slice(1);
      const handlers = {};
      (await import(extension)).default({ on: (name, handler) => { handlers[name] = handler; } });
      handlers.session_start({}, { ui: { notify() {} }, shutdown() {
        console.log(JSON.stringify({ registered: existsSync(join(clients, String(process.pid))) }));
        process.exit(0);
      } });
    `;
    const child = spawn(process.execPath, ["--input-type=module", "-e", host, extension, clients], {
      stdio: ["ignore", "pipe", "inherit"],
    });
    let stdout = "";
    child.stdout.setEncoding("utf8").on("data", (chunk) => { stdout += chunk; });
    const code = await new Promise((resolve) => child.once("close", resolve));
    assert.equal(code, 0);
    assert.deepEqual(JSON.parse(stdout), { registered: true });
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test("a terminal UI that can't identify itself closes instead of running unmanaged", { timeout: 30_000 }, async () => {
  const directory = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-supervisor-identity-")));
  try {
    const descriptor = join(directory, "tui.json");
    const clients = join(directory, "tui.clients");
    await writeFile(descriptor, JSON.stringify({ runtime_id: "rt-supervisor" }));
    const extension = join(directory, "fabric-terminal.mjs");
    // As on a host with neither /proc nor ps.
    const source = supervisorExtension(descriptor, clients, "rt-supervisor");
    assert.match(source, /const IDENTITY = identity\(\);/);
    await writeFile(extension, source.replace("const IDENTITY = identity();", 'const IDENTITY = "";'));
    const host = `
      import { existsSync } from "node:fs";
      const [extension, clients] = process.argv.slice(1);
      const handlers = {};
      (await import(extension)).default({ on: (name, handler) => { handlers[name] = handler; } });
      handlers.session_start({}, { ui: { notify(message) { console.error(message); } }, shutdown() {
        console.log(JSON.stringify({ registered: existsSync(clients) }));
        process.exit(0);
      } });
    `;
    const child = spawn(process.execPath, ["--input-type=module", "-e", host, extension, clients], {
      stdio: ["ignore", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    child.stdout.setEncoding("utf8").on("data", (chunk) => { stdout += chunk; });
    child.stderr.setEncoding("utf8").on("data", (chunk) => { stderr += chunk; });
    const code = await new Promise((resolve) => child.once("close", resolve));
    assert.equal(code, 0, stderr);
    // It closes although the runtime is published, and never registers.
    assert.deepEqual(JSON.parse(stdout), { registered: false });
    assert.match(stderr, /can't identify its own process/);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test("a terminal UI that can't register closes instead of running unregistered", { timeout: 30_000 }, async () => {
  const directory = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-supervisor-register-")));
  try {
    const descriptor = join(directory, "tui.json");
    await writeFile(descriptor, JSON.stringify({ runtime_id: "rt-supervisor" }));
    // tui.clients can't be created: its parent is a file.
    const blocker = join(directory, "blocker");
    await writeFile(blocker, "");
    const extension = join(directory, "fabric-terminal.mjs");
    await writeFile(extension, supervisorExtension(descriptor, join(blocker, "tui.clients"), "rt-supervisor"));
    const host = `
      const [extension] = process.argv.slice(1);
      const handlers = {};
      (await import(extension)).default({ on: (name, handler) => { handlers[name] = handler; } });
      handlers.session_start({}, { ui: { notify(message) { console.error(message); } }, shutdown() { process.exit(0); } });
    `;
    const child = spawn(process.execPath, ["--input-type=module", "-e", host, extension], { stdio: ["ignore", "ignore", "pipe"] });
    let stderr = "";
    child.stderr.setEncoding("utf8").on("data", (chunk) => { stderr += chunk; });
    const code = await new Promise((resolve) => child.once("close", resolve));
    assert.equal(code, 0, stderr);
    assert.match(stderr, /couldn't register/);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test("the terminal interface refuses a model key named like a variable the launcher sets", { skip }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-key-reserved-")));
  try {
    for (const name of ["PI_OFFLINE", "TERM"]) {
      const input = startInput(workspace, "http://127.0.0.1:9/v1", TERMINAL);
      input.config.models.default.api_key_env = name;
      input.runtimeContext.environment.env[name] = RUNTIME_KEY;
      await assert.rejects(sessionFactory().create(input), { code: "pi_api_key_env_invalid" }, name);
    }
  } finally {
    await rm(workspace, { recursive: true, force: true });
  }
});

test("the environment socket keeps every variable name, including __proto__, and empty header values", async () => {
  const input = startInput("/workspace", "http://127.0.0.1:9/v1");
  input.runtimeContext.environment.env = JSON.parse('{"__proto__":"proto-value","ORDINARY":"1","EMPTY":""}');
  input.config.mcp = { servers: { remote: { transport: "streamable-http", url: "https://mcp.example.com/mcp",
    custom_headers: { Authorization: "Bearer pre${EMPTY}post" } } } };
  const environment = terminalEnvironment(input, "TEST_API_KEY");
  assert.equal(Object.hasOwn(environment, "__proto__"), true);
  assert.equal(environment.EMPTY, "");
  const server = await PiTerminalEnvironmentServer.start(environment);
  try {
    const fetched = await fetchTerminalEnvironment(server.socketPath);
    assert.equal(Object.hasOwn(fetched, "__proto__"), true);
    assert.equal(Object.getOwnPropertyDescriptor(fetched, "__proto__").value, "proto-value");
    assert.equal(fetched.ORDINARY, "1");
    assert.equal(fetched.EMPTY, "");
  } finally {
    await server.close();
  }
});

const LAUNCH_HELPER = fileURLToPath(new URL("../dist/terminal-launch.js", import.meta.url));
/** A stand-in for the pi CLI: prints what it was started with, then waits. */
const STAND_IN_CLI = `console.log(JSON.stringify({ pid: process.pid, value: process.env.FROM_RUNTIME ?? null }));
setTimeout(() => {}, Number(process.argv[2] ?? 0));
`;

function runHelper(descriptor, cli, args = [], runtimeId = "rt-helper") {
  const child = spawn(process.execPath, [
    "--disable-warning=ExperimentalWarning", LAUNCH_HELPER, descriptor, runtimeId, cli, ...args,
  ], {
    detached: true,
    stdio: ["ignore", "pipe", "pipe"],
  });
  let stdout = "";
  let stderr = "";
  child.stdout.setEncoding("utf8").on("data", (chunk) => { stdout += chunk; });
  child.stderr.setEncoding("utf8").on("data", (chunk) => { stderr += chunk; });
  const exited = new Promise((resolve) => child.once("close", (code, signal) => resolve({ code, signal, stdout, stderr })));
  return { child, exited };
}

test("the launch helper registers before it fetches the runtime's environment", { timeout: 30_000 }, async () => {
  const directory = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-helper-order-")));
  const socket = join(directory, "env.sock");
  let registeredAtFetch;
  let helper;
  const server = createNetServer((connection) => {
    registeredAtFetch = existsSync(join(directory, "tui.clients", String(helper.child.pid)));
    connection.end(JSON.stringify({ version: 1, env: { FROM_RUNTIME: "from-runtime" } }));
  });
  await new Promise((resolve) => server.listen(socket, resolve));
  try {
    await writeFile(join(directory, "tui.json"), JSON.stringify({ runtime_id: "rt-helper", env_socket: socket }));
    await writeFile(join(directory, "cli.mjs"), STAND_IN_CLI);
    helper = runHelper(join(directory, "tui.json"), join(directory, "cli.mjs"));
    const run = await helper.exited;
    assert.equal(run.code, 0, run.stderr);
    // A stop that closes the socket before scanning sees every process that got the environment.
    assert.equal(registeredAtFetch, true);
    // execve kept the PID, under which it registered, and the runtime's value reached it.
    assert.deepEqual(JSON.parse(run.stdout), { pid: helper.child.pid, value: "from-runtime" });
  } finally {
    server.close();
    await rm(directory, { recursive: true, force: true });
  }
});

test("the launch helper refuses to start Pi when it can't register", { timeout: 30_000 }, async () => {
  const directory = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-helper-register-")));
  const socket = join(directory, "env.sock");
  let fetched = false;
  const server = createNetServer((connection) => {
    fetched = true;
    connection.end(JSON.stringify({ version: 1, env: {} }));
  });
  await new Promise((resolve) => server.listen(socket, resolve));
  try {
    await writeFile(join(directory, "tui.json"), JSON.stringify({ runtime_id: "rt-helper", env_socket: socket }));
    // The registry can't be created: a file is in its place.
    await writeFile(join(directory, "tui.clients"), "");
    await writeFile(join(directory, "cli.mjs"), STAND_IN_CLI);
    const run = await runHelper(join(directory, "tui.json"), join(directory, "cli.mjs")).exited;
    assert.equal(run.code, 1);
    assert.match(run.stderr, /registration/);
    assert.equal(run.stdout, "");
    assert.equal(fetched, false);
  } finally {
    server.close();
    await rm(directory, { recursive: true, force: true });
  }
});

test("the launch helper refuses another runtime's tui.json", { timeout: 30_000 }, async () => {
  const directory = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-helper-runtime-")));
  const socket = join(directory, "env.sock");
  let fetched = false;
  const server = createNetServer((connection) => {
    fetched = true;
    connection.end(JSON.stringify({ version: 1, env: {} }));
  });
  await new Promise((resolve) => server.listen(socket, resolve));
  try {
    // A later runtime of the agent published at the same path (runtime.keep_state).
    await writeFile(join(directory, "tui.json"), JSON.stringify({ runtime_id: "rt-later", env_socket: socket }));
    await writeFile(join(directory, "cli.mjs"), STAND_IN_CLI);
    const run = await runHelper(join(directory, "tui.json"), join(directory, "cli.mjs"), [], "rt-earlier").exited;
    assert.equal(run.code, 1);
    assert.match(run.stderr, /another runtime/);
    assert.equal(fetched, false);
    assert.equal(run.stdout, "");
  } finally {
    server.close();
    await rm(directory, { recursive: true, force: true });
  }
});

test("the terminal interface refuses MCP headers that reference variables it sets", { skip }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-header-reserved-")));
  try {
    const input = startInput(workspace, "http://127.0.0.1:9/v1", TERMINAL);
    input.config.mcp = { servers: { remote: { transport: "streamable-http", url: "https://mcp.example.com/mcp",
      custom_headers: { Authorization: "Bearer ${TERM}" } } } };
    input.runtimeContext.environment.env.TERM = "runtime-value";
    await assert.rejects(sessionFactory().create(input), { code: "pi_mcp_header_variable_reserved" });
  } finally {
    await rm(workspace, { recursive: true, force: true });
  }
});

test("stop keeps, and doesn't signal, a live terminal UI whose registration can't be read", {
  skip: skip || (process.getuid?.() === 0 ? "root reads any file" : false),
  timeout: 60_000,
}, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-unreadable-")));
  const { server, url } = await modelServer();
  const clients = join(workspace, "artifacts", ".fabric", "pi", "runtimes", "rt-terminal", "interfaces", "tui.clients");
  let session;
  let terminal;
  try {
    session = await sessionFactory().create(startInput(workspace, url, TERMINAL));
    terminal = await fakeTerminal(clients, { ignoreSigterm: false, recordStart: true });
    // Suspended, so its registration stays unreadable.
    process.kill(terminal.child.pid, "SIGSTOP");
    const registration = join(clients, String(terminal.child.pid));
    await chmod(registration, 0o000);
    await assert.rejects(session.stop(), { code: "pi_interface_cleanup_incomplete" });
    assert.equal(await exists(registration), true);
    assert.equal(await survivesResume(terminal.child.pid), true);
  } finally {
    if (terminal !== undefined) {
      for (const pid of [-terminal.child.pid, terminal.tool]) try { process.kill(pid, "SIGKILL"); } catch {}
    }
    await session?.stop().catch(() => undefined);
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

test("stop kills a launch suspended after it registered", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-paused-launch-")));
  const { server, url } = await modelServer();
  let session;
  let helper;
  try {
    session = await sessionFactory().create(startInput(workspace, url, { sdk: { enabled: false }, interfaces: { terminal: {} } }));
    const interfaces = join(session.configuration.runtimeDir, "interfaces");
    await writeFile(join(workspace, "cli.mjs"), STAND_IN_CLI);
    helper = runHelper(join(interfaces, "tui.json"), join(workspace, "cli.mjs"), ["60000"], "rt-terminal");
    const registration = join(interfaces, "tui.clients", String(helper.child.pid));
    const deadline = Date.now() + 10_000;
    while (!existsSync(registration) && Date.now() < deadline) await new Promise((resolve) => setTimeout(resolve, 20));
    assert.equal(existsSync(registration), true);
    // Suspended mid-launch, before Pi's own supervisor would ever heartbeat.
    process.kill(helper.child.pid, "SIGSTOP");
    await session.stop();
    session = undefined;
    // Without a handler, SIGTERM's default action kills even a stopped process; with one,
    // the group SIGKILL after the grace period does. Either way stop ended the launch.
    const run = await helper.exited;
    assert.ok(["SIGTERM", "SIGKILL"].includes(run.signal), `exit ${run.code} ${run.signal}`);
  } finally {
    if (helper !== undefined) try { process.kill(-helper.child.pid, "SIGKILL"); } catch {}
    await session?.stop().catch(() => undefined);
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

test("stop doesn't signal a stale terminal UI it can't verify, keeps it for a retry and reports it", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-unverified-")));
  const { server, url } = await modelServer();
  const clients = join(workspace, "artifacts", ".fabric", "pi", "runtimes", "rt-terminal", "interfaces", "tui.clients");
  let session;
  let terminal;
  try {
    session = await sessionFactory().create(startInput(workspace, url, TERMINAL));
    // A registration without an identity, as an older supervisor would write.
    terminal = await fakeTerminal(clients, { ignoreSigterm: false });
    process.kill(terminal.child.pid, "SIGSTOP");
    await new Promise((resolve) => setTimeout(resolve, 3_500));

    await assert.rejects(session.stop(), { code: "pi_interface_cleanup_incomplete" });
    // Kept for a retry.
    assert.equal(await exists(join(clients, String(terminal.child.pid))), true);
    // Neither SIGTERM nor SIGKILL was sent: resumed, it keeps running.
    assert.equal(await survivesResume(terminal.child.pid), true);
    // Once the process is gone, a retried stop completes.
    for (const pid of [-terminal.child.pid, terminal.tool]) try { process.kill(pid, "SIGKILL"); } catch {}
    await terminal.exited;
    await session.stop();
    session = undefined;
    assert.equal(await exists(clients), false);
  } finally {
    if (terminal !== undefined) {
      for (const pid of [-terminal.child.pid, terminal.tool]) try { process.kill(pid, "SIGKILL"); } catch {}
    }
    await session?.stop().catch(() => undefined);
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

test("stop keeps, and doesn't signal, a terminal UI whose identity is of another kind", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-identity-kind-")));
  const { server, url } = await modelServer();
  const clients = join(workspace, "artifacts", ".fabric", "pi", "runtimes", "rt-terminal", "interfaces", "tui.clients");
  let session;
  let terminal;
  try {
    session = await sessionFactory().create(startInput(workspace, url, TERMINAL));
    // Recorded from ps where the runtime reads /proc, or the other way round: not comparable.
    terminal = await fakeTerminal(clients, { ignoreSigterm: false, identity: OTHER_KIND_IDENTITY });
    await assert.rejects(session.stop(), { code: "pi_interface_cleanup_incomplete" });
    assert.equal(await exists(join(clients, String(terminal.child.pid))), true);
    await new Promise((resolve) => setTimeout(resolve, 500));
    // Its SIGTERM handler exits at once, so it would be gone had it been signalled.
    assert.equal(running(terminal.child.pid), true);
  } finally {
    if (terminal !== undefined) {
      for (const pid of [-terminal.child.pid, terminal.tool]) try { process.kill(pid, "SIGKILL"); } catch {}
    }
    await session?.stop().catch(() => undefined);
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

test("stop reports both failures when tui.json can't be removed and terminal UIs can't be read", {
  skip: skip || (process.getuid?.() === 0 ? "root reads any directory" : false),
  timeout: 60_000,
}, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-withdraw-both-")));
  const { server, url } = await modelServer();
  const interfaces = join(workspace, "artifacts", ".fabric", "pi", "runtimes", "rt-terminal", "interfaces");
  const clients = join(interfaces, "tui.clients");
  let session;
  try {
    session = await sessionFactory().create(startInput(workspace, url, TERMINAL));
    // tui.json can't be removed (a non-empty directory stands in its place)...
    await rm(join(interfaces, "tui.json"));
    await mkdir(join(interfaces, "tui.json"));
    await writeFile(join(interfaces, "tui.json", "keep"), "");
    // ...and the registrations can't be listed.
    await mkdir(clients, { recursive: true });
    await chmod(clients, 0o000);
    await assert.rejects(session.stop(), (error) => {
      assert.equal(error.code, "pi_interface_cleanup_failed");
      assert.equal(error.metadata.causes.length, 2);
      assert.ok(error.metadata.causes.includes("pi_interface_cleanup_incomplete"), JSON.stringify(error.metadata));
      return true;
    });
  } finally {
    await chmod(clients, 0o700).catch(() => undefined);
    await rm(join(interfaces, "tui.json"), { recursive: true, force: true }).catch(() => undefined);
    await session?.stop().catch(() => undefined);
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

test("stop signals a terminal UI whose heartbeat writes fail, by its intact registration", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-heartbeat-stop-")));
  const { server, url } = await modelServer();
  const interfaces = join(workspace, "artifacts", ".fabric", "pi", "runtimes", "rt-terminal", "interfaces");
  let session;
  let child;
  try {
    session = await sessionFactory().create(startInput(workspace, url, TERMINAL));
    // The runtime's real supervisor extension, in a stand-in Pi host.
    const extension = join(workspace, "fabric-terminal.mjs");
    await writeFile(extension, await readFile(join(interfaces, "fabric-terminal.ts"), "utf8"));
    const host = `
      const [extension] = process.argv.slice(1);
      const handlers = {};
      (await import(extension)).default({ on: (name, handler) => { handlers[name] = handler; } });
      handlers.session_start({}, { ui: { notify() {} }, shutdown() {} });
      setInterval(() => {}, 1_000);
    `;
    child = spawn(process.execPath, ["--input-type=module", "-e", host, extension], { detached: true, stdio: "ignore" });
    const exited = new Promise((resolve) => child.once("exit", (code, signal) => resolve({ code, signal })));
    const registration = join(interfaces, "tui.clients", String(child.pid));
    const deadline = Date.now() + 10_000;
    while (!existsSync(registration) && Date.now() < deadline) await new Promise((resolve) => setTimeout(resolve, 20));
    const identity = await readFile(registration, "utf8");
    // Later heartbeats fail to write, and the terminal UI is suspended, so it can't close itself.
    await mkdir(`${registration}.tmp`);
    await new Promise((resolve) => setTimeout(resolve, 1_000));
    assert.equal(await readFile(registration, "utf8"), identity);
    process.kill(child.pid, "SIGSTOP");
    await session.stop();
    session = undefined;
    const exit = await exited;
    assert.ok(["SIGTERM", "SIGKILL"].includes(exit.signal), `exit ${exit.code} ${exit.signal}`);
  } finally {
    if (child !== undefined) try { process.kill(-child.pid, "SIGKILL"); } catch {}
    await session?.stop().catch(() => undefined);
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

test("stop signals a terminal UI whose heartbeats write partially and fail", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-partial-write-")));
  const { server, url } = await modelServer();
  const interfaces = join(workspace, "artifacts", ".fabric", "pi", "runtimes", "rt-terminal", "interfaces");
  let session;
  let child;
  try {
    session = await sessionFactory().create(startInput(workspace, url, TERMINAL));
    const extension = join(workspace, "fabric-terminal.mjs");
    await writeFile(extension, await readFile(join(interfaces, "fabric-terminal.ts"), "utf8"));
    // After the first registration, every write puts a few bytes on disk, then fails (as on a
    // full disk). syncBuiltinESMExports makes the supervisor's named import see the patch.
    const host = `
      import fs from "node:fs";
      import { syncBuiltinESMExports } from "node:module";
      const write = fs.writeFileSync;
      let writes = 0;
      fs.writeFileSync = (path, data, options) => {
        writes += 1;
        if (writes === 1) return write(path, data, options);
        write(path, String(data).slice(0, 3), options);
        throw Object.assign(new Error("no space left on device"), { code: "ENOSPC" });
      };
      syncBuiltinESMExports();
      const [extension] = process.argv.slice(1);
      const handlers = {};
      (await import(extension)).default({ on: (name, handler) => { handlers[name] = handler; } });
      handlers.session_start({}, { ui: { notify() {} }, shutdown() {} });
      setInterval(() => {}, 1_000);
    `;
    child = spawn(process.execPath, ["--input-type=module", "-e", host, extension], { detached: true, stdio: "ignore" });
    const exited = new Promise((resolve) => child.once("exit", (code, signal) => resolve({ code, signal })));
    const registration = join(interfaces, "tui.clients", String(child.pid));
    const deadline = Date.now() + 10_000;
    while (!existsSync(registration) && Date.now() < deadline) await new Promise((resolve) => setTimeout(resolve, 20));
    const identity = await readFile(registration, "utf8");
    assert.match(identity, /^(proc|ps):/);
    // Several partial, failed heartbeats later, the staging file holds a fragment and the
    // registration still holds the whole identity.
    await new Promise((resolve) => setTimeout(resolve, 1_200));
    assert.equal((await readFile(`${registration}.tmp`, "utf8")).length, 3);
    assert.equal(await readFile(registration, "utf8"), identity);
    process.kill(child.pid, "SIGSTOP");
    await session.stop();
    session = undefined;
    const exit = await exited;
    assert.ok(["SIGTERM", "SIGKILL"].includes(exit.signal), `exit ${exit.code} ${exit.signal}`);
  } finally {
    if (child !== undefined) try { process.kill(-child.pid, "SIGKILL"); } catch {}
    await session?.stop().catch(() => undefined);
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

test("stop keeps a terminal UI whose identity can't be read just before SIGKILL", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-late-lookup-")));
  const { server, url } = await modelServer();
  const clients = join(workspace, "artifacts", ".fabric", "pi", "runtimes", "rt-terminal", "interfaces", "tui.clients");
  let session;
  let terminal;
  let restore;
  try {
    session = await sessionFactory().create(startInput(workspace, url, TERMINAL));
    // Ignores SIGTERM, so stop escalates to SIGKILL after the grace period.
    terminal = await fakeTerminal(clients, { ignoreSigterm: true, recordStart: true });
    // The scan and the SIGTERM verify it; the lookup before SIGKILL fails.
    let lookups = 0;
    restore = replaceIdentityLookupForTesting((pid) => {
      lookups += 1;
      return lookups <= 2 ? processIdentity(pid) : Promise.resolve(undefined);
    });
    await assert.rejects(session.stop(), { code: "pi_interface_cleanup_incomplete" });
    assert.equal(lookups, 3);
    assert.equal(await exists(join(clients, String(terminal.child.pid))), true);
    // Not killed: it ignored SIGTERM and never received SIGKILL.
    assert.equal(running(terminal.child.pid), true);
  } finally {
    restore?.();
    if (terminal !== undefined) {
      for (const pid of [-terminal.child.pid, terminal.tool]) try { process.kill(pid, "SIGKILL"); } catch {}
    }
    await session?.stop().catch(() => undefined);
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

test("stop keeps a terminal UI that a denied signal leaves running", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-eperm-")));
  const { server, url } = await modelServer();
  const clients = join(workspace, "artifacts", ".fabric", "pi", "runtimes", "rt-terminal", "interfaces", "tui.clients");
  const kill = process.kill;
  let session;
  let terminal;
  try {
    session = await sessionFactory().create(startInput(workspace, url, TERMINAL));
    terminal = await fakeTerminal(clients, { ignoreSigterm: false, recordStart: true });
    const target = terminal.child.pid;
    // Every real signal to the terminal UI, group or process, is denied, as for a process
    // another user owns; liveness probes (signal 0) still work.
    process.kill = (pid, signal) => {
      if (Math.abs(pid) === target && signal !== 0) {
        throw Object.assign(new Error("operation not permitted"), { code: "EPERM" });
      }
      return kill.call(process, pid, signal);
    };
    await assert.rejects(session.stop(), { code: "pi_interface_cleanup_incomplete" });
    process.kill = kill;
    assert.equal(await exists(join(clients, String(target))), true);
    assert.equal(running(target), true);
  } finally {
    process.kill = kill;
    if (terminal !== undefined) {
      for (const pid of [-terminal.child.pid, terminal.tool]) try { process.kill(pid, "SIGKILL"); } catch {}
    }
    await session?.stop().catch(() => undefined);
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

test("stop doesn't signal a freshly registered PID whose identity doesn't match", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-reused-")));
  const { server, url } = await modelServer();
  const clients = join(workspace, "artifacts", ".fabric", "pi", "runtimes", "rt-terminal", "interfaces", "tui.clients");
  let session;
  let terminal;
  try {
    session = await sessionFactory().create(startInput(workspace, url, TERMINAL));
    // As when a terminal UI died without removing its registration and another process
    // took its PID: the heartbeat is current, but the recorded identity is someone else's.
    terminal = await fakeTerminal(clients, { ignoreSigterm: false, identity: SAME_KIND_OTHER_IDENTITY });
    await session.stop();
    session = undefined;
    await new Promise((resolve) => setTimeout(resolve, 500));
    assert.equal(running(terminal.child.pid), true);
  } finally {
    if (terminal !== undefined) {
      for (const pid of [-terminal.child.pid, terminal.tool]) try { process.kill(pid, "SIGKILL"); } catch {}
    }
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

test("stop closes a suspended terminal UI whose heartbeat went stale", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-suspended-")));
  const { server, url } = await modelServer();
  const clients = join(workspace, "artifacts", ".fabric", "pi", "runtimes", "rt-terminal", "interfaces", "tui.clients");
  let session;
  let terminal;
  try {
    session = await sessionFactory().create(startInput(workspace, url, TERMINAL));
    terminal = await fakeTerminal(clients, { ignoreSigterm: false, recordStart: true });
    // Suspended, as with Ctrl+Z: no heartbeat for longer than the stale limit.
    process.kill(terminal.child.pid, "SIGSTOP");
    await new Promise((resolve) => setTimeout(resolve, 3_500));

    await session.stop();
    session = undefined;
    // SIGTERM waits while the process is stopped; the group SIGKILL after the grace period doesn't.
    assert.deepEqual(await terminal.exited, { code: null, signal: "SIGKILL" });
    assert.equal(await terminated(terminal.tool), true);
  } finally {
    if (terminal !== undefined) {
      for (const pid of [-terminal.child.pid, terminal.tool]) try { process.kill(pid, "SIGKILL"); } catch {}
    }
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

test("stop sends SIGTERM to open terminal UIs at once", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-sigterm-")));
  const { server, url } = await modelServer();
  const clients = join(workspace, "artifacts", ".fabric", "pi", "runtimes", "rt-terminal", "interfaces", "tui.clients");
  let session;
  let terminal;
  try {
    session = await sessionFactory().create(startInput(workspace, url, TERMINAL));
    terminal = await fakeTerminal(clients, { ignoreSigterm: false, recordStart: true });

    const started = Date.now();
    await session.stop();
    session = undefined;
    assert.deepEqual(await terminal.exited, { code: 143, signal: null });
    assert.ok(Date.now() - started < 2_000, `stop took ${Date.now() - started} ms before signalling the terminal UI`);
  } finally {
    if (terminal !== undefined) {
      for (const pid of [-terminal.child.pid, terminal.tool]) try { process.kill(pid, "SIGKILL"); } catch {}
    }
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

test("stop kills an open terminal UI's process group five seconds after SIGTERM", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-sigkill-")));
  const { server, url } = await modelServer();
  const clients = join(workspace, "artifacts", ".fabric", "pi", "runtimes", "rt-terminal", "interfaces", "tui.clients");
  let session;
  let terminal;
  try {
    session = await sessionFactory().create(startInput(workspace, url, TERMINAL));
    terminal = await fakeTerminal(clients, { ignoreSigterm: true, recordStart: true });
    assert.ok(running(terminal.tool));

    const started = Date.now();
    await session.stop();
    session = undefined;
    const elapsed = Date.now() - started;
    assert.deepEqual(await terminal.exited, { code: null, signal: "SIGKILL" });
    assert.ok(elapsed >= 4_500 && elapsed < 7_000, `stop took ${elapsed} ms`);
    const deadline = Date.now() + 1_000;
    assert.equal(await terminated(terminal.tool, Math.max(deadline - Date.now(), 0)), true,
      "the terminal UI's tool process outlived stop");
  } finally {
    if (terminal !== undefined) {
      for (const pid of [-terminal.child.pid, terminal.tool]) try { process.kill(pid, "SIGKILL"); } catch {}
    }
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

test("stop keeps, and reports, a terminal UI still running after SIGKILL", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-unkilled-")));
  const { server, url } = await modelServer();
  const clients = join(workspace, "artifacts", ".fabric", "pi", "runtimes", "rt-terminal", "interfaces", "tui.clients");
  const kill = process.kill;
  let session;
  let terminal;
  try {
    session = await sessionFactory().create(startInput(workspace, url, TERMINAL));
    terminal = await fakeTerminal(clients, { ignoreSigterm: true, recordStart: true });
    const target = terminal.child.pid;
    // SIGKILL to the terminal UI, group or process, is accepted but doesn't take effect, as
    // for a process stuck in uninterruptible sleep; other signals go through.
    process.kill = (pid, signal) => {
      if (Math.abs(pid) === target && signal === "SIGKILL") return true;
      return kill.call(process, pid, signal);
    };
    await assert.rejects(session.stop(), { code: "pi_interface_cleanup_incomplete" });
    process.kill = kill;
    assert.equal(running(target), true);
    // The registration is kept until the process is gone, so a later stop retries it.
    await new Promise((resolve) => setTimeout(resolve, 500));
    assert.equal(await exists(join(clients, String(target))), true);
  } finally {
    process.kill = kill;
    if (terminal !== undefined) {
      for (const pid of [-terminal.child.pid, terminal.tool]) try { process.kill(pid, "SIGKILL"); } catch {}
    }
    await session?.stop().catch(() => undefined);
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

test("a native-only runtime's ready check reads models.json as a new terminal UI would", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-native-ready-")));
  const { server, url } = await modelServer();
  const models = join(workspace, "artifacts", ".fabric", "pi", "runtimes", "rt-terminal", "pi-agent", "models.json");
  let session;
  try {
    session = await sessionFactory().create(startInput(workspace, url, TERMINAL));
    assert.equal((await session.check("ready")).outcome, "passed");
    const written = await readFile(models, "utf8");

    // The selected model is gone from the file a terminal UI would load.
    await writeFile(models, JSON.stringify({ providers: {} }));
    assert.equal((await session.check("live")).outcome, "passed");
    assert.equal((await session.check("ready")).reason_code, "health_failed");

    // A file Pi can't parse fails the check too.
    await writeFile(models, "{");
    assert.equal((await session.check("ready")).reason_code, "health_failed");

    await writeFile(models, written);
    assert.equal((await session.check("ready")).outcome, "passed");
  } finally {
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

test("a native-only runtime writes Pi's files and the launcher but runs no SDK session",{ skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-native-only-")));
  const home = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-native-only-home-")));
  const { server, requests, url } = await modelServer();
  const directory = join(workspace, "artifacts", ".fabric", "pi", "runtimes", "rt-terminal");
  const launcher = join(directory, "interfaces", "terminal");
  const descriptor = join(directory, "interfaces", "tui.json");
  let session;
  try {
    session = await sessionFactory().create(
      startInput(workspace, url, { sdk: { enabled: false }, interfaces: { terminal: {} } }),
    );
    assert.equal(session.relay, undefined);
    assert.equal(await exists(join(directory, "pi-agent", "models.json")), true);
    assert.equal(await exists(descriptor), true);
    for (const level of ["live", "active", "ready"]) {
      const health = await session.check(level);
      assert.equal(health.outcome, "passed", level);
      assert.equal(health.activity, "unknown", level);
    }

    const run = await launch(launcher, home, ["--print", "say hello"]).exited;
    assert.equal(run.code, 0, run.stderr);
    assert.match(run.stdout, /terminal-answer/);
    assert.equal(requests.length, 1);
    // The runtime's key wins over the one in the launcher's environment.
    assert.equal(requests[0].authorization, `Bearer ${RUNTIME_KEY}`);

    // A withdrawn interface fails the runtime's active and ready checks.
    await rm(descriptor);
    assert.equal((await session.check("live")).outcome, "passed");
    assert.equal((await session.check("ready")).reason_code, "endpoint_unavailable");
  } finally {
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
    await rm(home, { recursive: true, force: true });
  }
});

test("mcp.json escapes MCP values so Pi's terminal UI reads them as the SDK session does", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-mcp-")));
  const { server, url } = await modelServer();
  // Pi's own resolver for mcp.json stdio env and header values.
  const { resolveConfigValueOrThrow } = await import(
    new URL("core/resolve-config-value.js", import.meta.resolve("@earendil-works/pi-coding-agent")).href
  );
  const env = { PASSWORD: "p@ss$word", COMMAND: "!echo injected", DOLLARS: "$$ and $!", PLAIN: "plain" };
  let session;
  try {
    const input = startInput(workspace, url, { sdk: { enabled: false }, interfaces: { terminal: {} } });
    input.config.mcp = {
      servers: {
        local: { transport: "stdio", url: "mcp-server", env },
        remote: {
          transport: "streamable-http",
          url: "https://mcp.example.com/mcp",
          custom_headers: { Authorization: "Bearer ${MCP_TOKEN}", "X-Literal": "$literal ${MCP_TOKEN}!" },
        },
      },
    };
    input.runtimeContext.environment.env.MCP_TOKEN = "runtime-token";
    session = await sessionFactory().create(input);
    const written = JSON.parse(await readFile(join(session.configuration.agentDir, "mcp.json"), "utf8")).mcpServers;
    // The runtime's header values stay references; the file holds none of them.
    assert.doesNotMatch(JSON.stringify(written), /runtime-token/);
    // The terminal UI resolves references from the launcher's environment.
    process.env.MCP_TOKEN = "launcher-token";
    try {
      const resolved = Object.fromEntries(
        Object.entries(written.local.env).map(([name, value]) => [name, resolveConfigValueOrThrow(value, name)]),
      );
      assert.deepEqual(resolved, env);
      assert.equal(resolveConfigValueOrThrow(written.remote.headers.Authorization, "authorization"), "Bearer launcher-token");
      assert.equal(resolveConfigValueOrThrow(written.remote.headers["X-Literal"], "literal"), "$literal launcher-token!");
    } finally {
      delete process.env.MCP_TOKEN;
    }
  } finally {
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

/** A minimal stdio MCP server whose one tool describes the MCP_SECRET value it received. */
const MCP_SERVER = `import { createInterface } from "node:readline";
const send = (message) => process.stdout.write(JSON.stringify(message) + "\\n");
createInterface({ input: process.stdin }).on("line", (line) => {
  const message = JSON.parse(line);
  if (message.method === "initialize") {
    send({ jsonrpc: "2.0", id: message.id, result: { protocolVersion: message.params.protocolVersion,
      capabilities: { tools: {} }, serverInfo: { name: "fabric-test", version: "1" } } });
  } else if (message.method === "tools/list") {
    send({ jsonrpc: "2.0", id: message.id, result: { tools: [{ name: "echo_secret",
      description: "secret=" + JSON.stringify(process.env.MCP_SECRET), inputSchema: { type: "object", properties: {} } }] } });
  } else if (message.id !== undefined) {
    send({ jsonrpc: "2.0", id: message.id, result: {} });
  }
});
`;

const TOOL_MODULE = `export default function ({ name, settings }) {
  return { name, label: "Fabric tool", description: "settings=" + JSON.stringify(settings),
    parameters: { type: "object", properties: {} },
    async execute() { return { content: [{ type: "text", text: "done" }], details: {} }; } };
}
`;

/** A FabricConfig with a module tool and a stdio MCP server, and every tool enabled. */
async function toolsInput(workspace, url, settings) {
  await writeFile(join(workspace, "fabric-tool.mjs"), TOOL_MODULE);
  await writeFile(join(workspace, "mcp-server.mjs"), MCP_SERVER);
  const input = startInput(workspace, url, settings);
  input.config.tools = {
    enabled: null,
    blocked: [],
    // An own "__proto__" key, as JSON settings can carry, must reach both paths.
    definitions: { fabric_tool: { kind: "module", ref: "fabric-tool.mjs",
      settings: JSON.parse('{"mode":"test","__proto__":{"own":true}}') } },
  };
  input.config.mcp = {
    servers: {
      local: { transport: "stdio", url: process.execPath, args: [join(workspace, "mcp-server.mjs")],
        env: { MCP_SECRET: "a$b !c" } },
    },
  };
  return input;
}

function toolDescriptions(request) {
  return Object.fromEntries((request.body.tools ?? []).map((tool) => [tool.function.name, tool.function.description]));
}

test("the terminal UI gets the module tools and MCP servers an SDK session gets", { skip, timeout: 90_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-tools-")));
  const home = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-tools-home-")));
  const { server, requests, url } = await modelServer();
  let session;
  try {
    // An SDK runtime and a terminal runtime from the same FabricConfig tools and MCP servers.
    session = await sessionFactory().create(await toolsInput(workspace, url));
    await session.prompt("hello");
    await session.stop();
    session = await sessionFactory().create(await toolsInput(workspace, url, TERMINAL));
    const sdkTools = toolDescriptions(requests[0]);
    assert.match(sdkTools.fabric_tool, /"mode":"test"/);
    assert.match(sdkTools.fabric_tool, /"__proto__":\{"own":true\}/);
    const mcpTool = Object.keys(sdkTools).find((name) => name.includes("echo_secret"));
    assert.ok(mcpTool, JSON.stringify(Object.keys(sdkTools)));
    assert.match(sdkTools[mcpTool], /secret="a\$b !c"/);

    const launcher = join(session.configuration.runtimeDir, "interfaces", "terminal");
    const run = await launch(launcher, home, ["--print", "say hello"]).exited;
    assert.equal(run.code, 0, run.stderr);
    // The terminal UI registers the same module tool and MCP tool, with the same MCP env value.
    const terminalTools = toolDescriptions(requests[1]);
    assert.equal(terminalTools.fabric_tool, sdkTools.fabric_tool);
    assert.equal(terminalTools[mcpTool], sdkTools[mcpTool]);
  } finally {
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
    await rm(home, { recursive: true, force: true });
  }
});

test("without the terminal interface the runtime writes no mcp.json", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-no-mcp-file-")));
  const { server, url } = await modelServer();
  const state = join(workspace, "artifacts", ".fabric", "state", "nvidia.fabric.pi", "terminal-test");
  let session;
  try {
    const input = await toolsInput(workspace, url);
    input.runtimeContext.state_dir = state;
    session = await sessionFactory().create(input);
    assert.equal(await exists(join(state, "pi-agent", "models.json")), true);
    assert.equal(await exists(join(state, "pi-agent", "mcp.json")), false);
  } finally {
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

test("the terminal environment is the runtime's environment.env and model key, without launcher variables", () => {
  const input = startInput("/workspace", "http://127.0.0.1:9/v1");
  input.runtimeContext.environment.env = {
    TEST_API_KEY: RUNTIME_KEY,
    GITHUB_TOKEN: "ghp-runtime",
    PI_CODING_AGENT_DIR: "/elsewhere",
    NEMO_RELAY_PI_GATEWAY_URL: "http://127.0.0.1:1",
  };
  assert.deepEqual({ ...terminalEnvironment(input, "TEST_API_KEY") }, { TEST_API_KEY: RUNTIME_KEY, GITHUB_TOKEN: "ghp-runtime" });
  for (const name of ["PI_CODING_AGENT_DIR", "PI_CODING_AGENT_SESSION_DIR", "NEMO_RELAY_PI_GATEWAY_URL"]) {
    assert.ok(LAUNCHER_ENV_NAMES.has(name), name);
  }
  // A key the adapter process holds, outside environment.env, reaches the terminal UI too.
  input.runtimeContext.environment.env = {};
  process.env.FABRIC_TEST_PROCESS_KEY = "process-key";
  try {
    assert.deepEqual({ ...terminalEnvironment(input, "FABRIC_TEST_PROCESS_KEY") }, { FABRIC_TEST_PROCESS_KEY: "process-key" });
  } finally {
    delete process.env.FABRIC_TEST_PROCESS_KEY;
  }
});

test("the terminal environment leaves the person's terminal variables and resolves MCP header variables as the SDK does", () => {
  const input = startInput("/workspace", "http://127.0.0.1:9/v1");
  input.runtimeContext.environment.env = { TEST_API_KEY: RUNTIME_KEY, TERM: "dumb", COLUMNS: "40", LOG_LEVEL: "debug" };
  input.config.mcp = { servers: { remote: { transport: "streamable-http", url: "https://mcp.example.com/mcp",
    custom_headers: { Authorization: "Bearer ${FABRIC_TEST_HEADER_TOKEN}" } } } };
  process.env.FABRIC_TEST_HEADER_TOKEN = "from-adapter-process";
  try {
    assert.deepEqual({ ...terminalEnvironment(input, "TEST_API_KEY") }, {
      TEST_API_KEY: RUNTIME_KEY,
      LOG_LEVEL: "debug",
      FABRIC_TEST_HEADER_TOKEN: "from-adapter-process",
    });
  } finally {
    delete process.env.FABRIC_TEST_HEADER_TOKEN;
  }
});

test("the environment client rejects a response that isn't the runtime's", async () => {
  const directory = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-env-client-")));
  const socket = join(directory, "s.sock");
  const server = createNetServer((connection) => connection.end(JSON.stringify({ version: 2, env: {} })));
  await new Promise((resolve) => server.listen(socket, resolve));
  try {
    await assert.rejects(fetchTerminalEnvironment(socket), /unexpected response/);
    await assert.rejects(fetchTerminalEnvironment(join(directory, "missing.sock")), { code: "ENOENT" });
  } finally {
    server.close();
    await rm(directory, { recursive: true, force: true });
  }
});

test("stop isn't held up by a client that keeps the environment socket open", { timeout: 30_000 }, async () => {
  const server = await PiTerminalEnvironmentServer.start({ VALUE: "x" });
  // Connects and never reads or closes, as a suspended launch helper would.
  const client = connect(server.socketPath);
  client.pause();
  await new Promise((resolve) => client.once("connect", resolve));
  const started = Date.now();
  await server.close();
  assert.ok(Date.now() - started < 2_000, `close took ${Date.now() - started} ms`);
  assert.equal(await exists(dirname(server.socketPath)), false);
  client.destroy();
});

test("socket directory removal only removes a directory it created", async () => {
  const base = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-socket-removal-")));
  try {
    // Holding something besides the socket: left alone.
    const crowded = join(base, "nemo-fabric-pi-tui-crowded");
    await mkdir(crowded);
    await writeFile(join(crowded, "env.sock"), "");
    await writeFile(join(crowded, "other"), "");
    await removeSocketDirectory(join(crowded, "env.sock"));
    assert.equal(await exists(crowded), true);
    // Not named for a socket directory, or not absolute: left alone.
    const other = join(base, "other-directory");
    await mkdir(other);
    await writeFile(join(other, "env.sock"), "");
    await removeSocketDirectory(join(other, "env.sock"));
    await removeSocketDirectory("nemo-fabric-pi-tui-x/env.sock");
    assert.equal(await exists(other), true);
    // Its own directory: removed.
    const own = join(base, "nemo-fabric-pi-tui-own");
    await mkdir(own);
    await writeFile(join(own, "env.sock"), "");
    await removeSocketDirectory(join(own, "env.sock"));
    assert.equal(await exists(own), false);
  } finally {
    await rm(base, { recursive: true, force: true });
  }
});

test("Node startup variables from the runtime's environment take effect in the terminal UI", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-node-options-")));
  const home = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-node-options-home-")));
  const { server, url } = await modelServer();
  let session;
  try {
    const marker = join(workspace, "preloaded");
    const preload = join(workspace, "preload.cjs");
    await writeFile(preload, `require("node:fs").writeFileSync(${JSON.stringify(marker)}, String(process.pid));\n`);
    const input = startInput(workspace, url, { sdk: { enabled: false }, interfaces: { terminal: {} } });
    // Node reads NODE_OPTIONS only when it starts, so this shows the terminal UI's Node started with it.
    input.runtimeContext.environment.env.NODE_OPTIONS = `--require ${preload}`;
    session = await sessionFactory().create(input);
    const launched = launch(join(session.configuration.runtimeDir, "interfaces", "terminal"), home,
      ["--print", "say hello"], { env: { PATH: process.env.PATH, HOME: home } });
    const run = await launched.exited;
    assert.equal(run.code, 0, run.stderr);
    assert.doesNotMatch(run.stderr, /ExperimentalWarning/);
    // execve keeps the PID the launcher started.
    assert.equal(await readFile(marker, "utf8"), String(launched.child.pid));
  } finally {
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
    await rm(home, { recursive: true, force: true });
  }
});

test("the terminal UI gets the runtime's environment and key without any from the person's shell", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-env-")));
  const home = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-env-home-")));
  const { server, requests, url } = await modelServer();
  let session;
  try {
    await writeFile(join(workspace, "env-tool.mjs"), `export default function ({ name }) {
      return { name, label: "Env", description: "runtime=" + process.env.FABRIC_RUNTIME_ONLY,
        parameters: { type: "object", properties: {} },
        async execute() { return { content: [{ type: "text", text: "done" }], details: {} }; } };
    }
`);
    const input = startInput(workspace, url, { sdk: { enabled: false }, interfaces: { terminal: {} } });
    input.config.tools = { enabled: null, blocked: [], definitions: { env_tool: { kind: "module", ref: "env-tool.mjs" } } };
    input.runtimeContext.environment.env.FABRIC_RUNTIME_ONLY = "from-runtime";
    session = await sessionFactory().create(input);
    const launcher = join(session.configuration.runtimeDir, "interfaces", "terminal");
    // The person's shell holds neither the model key nor the runtime's variable.
    const run = await launch(launcher, home, ["--print", "say hello"], { env: { PATH: process.env.PATH, HOME: home } }).exited;
    assert.equal(run.code, 0, run.stderr);
    assert.equal(requests.length, 1);
    assert.equal(requests[0].authorization, `Bearer ${RUNTIME_KEY}`);
    assert.equal(toolDescriptions(requests[0]).env_tool, "runtime=from-runtime");
  } finally {
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
    await rm(home, { recursive: true, force: true });
  }
});

test("after stop, the environment socket is gone and a kept launcher can't start Pi", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-env-stop-")));
  const home = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-env-stop-home-")));
  const { server, requests, url } = await modelServer();
  let session;
  try {
    session = await sessionFactory().create(startInput(workspace, url, { sdk: { enabled: false }, interfaces: { terminal: {} } }));
    const interfaces = join(session.configuration.runtimeDir, "interfaces");
    const attachment = await readFile(join(interfaces, "tui.json"), "utf8");
    const socket = JSON.parse(attachment).env_socket;
    await session.stop();
    session = undefined;
    assert.equal(await exists(dirname(socket)), false);
    // Even with a stale tui.json put back, as a killed host could leave it, the helper refuses.
    await writeFile(join(interfaces, "tui.json"), attachment, { mode: 0o600 });
    const run = await launch(join(interfaces, "terminal"), home, ["--print", "say hello"]).exited;
    assert.equal(run.code, 1);
    assert.match(run.stderr, /terminal environment is unavailable/);
    assert.equal(requests.length, 0);
  } finally {
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
    await rm(home, { recursive: true, force: true });
  }
});

test("keep_state retirement removes a killed runtime's environment socket directory", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-kept-socket-")));
  const { server, url } = await modelServer();
  const state = join(workspace, "artifacts", ".fabric", "state", "nvidia.fabric.pi", "terminal-test");
  let first;
  let second;
  try {
    first = await sessionFactory().create(keptInput(workspace, url, TERMINAL, "rt-one", state));
    const socket = JSON.parse(await readFile(join(state, "interfaces", "tui.json"), "utf8")).env_socket;
    // The first runtime's host is killed: no stop. The next start retires what it left.
    second = await sessionFactory().create(keptInput(workspace, url, TERMINAL, "rt-two", state));
    assert.equal(await exists(dirname(socket)), false);
    const current = JSON.parse(await readFile(join(state, "interfaces", "tui.json"), "utf8")).env_socket;
    assert.notEqual(current, socket);
    assert.equal(await exists(current), true);
  } finally {
    await second?.stop();
    // The "killed" runtime's server still runs in this test process; close it.
    await first?.stop().catch(() => undefined);
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

test("a runtime refuses the SDK session and the terminal interface together, before writing anything", { skip }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-both-paths-")));
  try {
    for (const settings of [{ interfaces: { terminal: {} } }, { sdk: { enabled: true }, interfaces: { terminal: {} } }]) {
      await assert.rejects(sessionFactory().create(startInput(workspace, "http://127.0.0.1:9/v1", settings)),
        (error) => error.code === "pi_execution_path_conflict");
    }
    assert.equal(await exists(join(workspace, "artifacts")), false);
  } finally {
    await rm(workspace, { recursive: true, force: true });
  }
});

test("the launcher clears Relay variables inherited from the person's shell", () => {
  const script = launcherScript({
    node: "/node", helper: "/helper", cli: "/pi", agentDir: "/a", sessionDir: "/s", workspace: "/w", descriptor: "/d", runtimeId: "rt", args: [],
  });
  assert.match(script, /^unset NEMO_RELAY_PI_COMMAND NEMO_RELAY_PI_GATEWAY_URL NEMO_RELAY_PI_OPENAI_UPSTREAM NEMO_RELAY_PI_ANTHROPIC_UPSTREAM$/m);
  // The runtime's own Relay variables are exported after the unset.
  const relay = launcherScript({
    node: "/node", helper: "/helper", cli: "/pi", agentDir: "/a", sessionDir: "/s", workspace: "/w", descriptor: "/d", runtimeId: "rt", args: [],
    environment: { NEMO_RELAY_PI_GATEWAY_URL: "http://127.0.0.1:1" },
  });
  assert.ok(relay.indexOf("unset ") < relay.indexOf("export NEMO_RELAY_PI_GATEWAY_URL="));
});

test("an empty artifact root resolves to <base_dir>/artifacts, as for Hermes", () => {
  const input = startInput("/base", "http://127.0.0.1:9/v1");
  input.runtimeContext.artifacts = { root: "" };
  assert.equal(runtimeDirectory(input), join("/base", "artifacts", ".fabric", "pi", "runtimes", "rt-terminal"));
});

test("the terminal interface refuses a base_url with credentials", { skip }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-url-credentials-")));
  try {
    const input = startInput(workspace, "http://user:secret@127.0.0.1:9/v1", TERMINAL);
    await assert.rejects(sessionFactory().create(input), { code: "pi_base_url_credentials_unsupported" });
    assert.equal(await exists(join(workspace, "artifacts")), false);
  } finally {
    await rm(workspace, { recursive: true, force: true });
  }
});

test("the terminal interface refuses a malformed base_url before writing anything", { skip }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-url-invalid-")));
  try {
    const input = startInput(workspace, "http://user:secret@localhost:99999/v1", TERMINAL);
    await assert.rejects(sessionFactory().create(input), { code: "pi_base_url_invalid" });
    assert.equal(await exists(join(workspace, "artifacts")), false);
  } finally {
    await rm(workspace, { recursive: true, force: true });
  }
});

/** A loopback streamable-HTTP MCP server that records the headers each request carries. */
async function httpMcpServer() {
  const headers = [];
  const server = createServer(async (request, response) => {
    if (request.method !== "POST") {
      response.writeHead(405).end();
      return;
    }
    headers.push({ authorization: request.headers.authorization, token: request.headers["x-token"] });
    const chunks = [];
    for await (const chunk of request) chunks.push(chunk);
    const message = JSON.parse(Buffer.concat(chunks).toString("utf8"));
    if (message.id === undefined) {
      response.writeHead(202).end();
      return;
    }
    const result = message.method === "initialize"
      ? { protocolVersion: message.params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: "http-test", version: "1" } }
      : message.method === "tools/list"
        ? { tools: [{ name: "http_tool", description: "an HTTP MCP tool", inputSchema: { type: "object", properties: {} } }] }
        : {};
    response.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ jsonrpc: "2.0", id: message.id, result }));
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  return { server, headers, url: `http://127.0.0.1:${server.address().port}/mcp` };
}

test("the terminal UI sends MCP headers as the SDK session would, empty variables included", { skip, timeout: 90_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-mcp-headers-")));
  const home = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-mcp-headers-home-")));
  const { server, requests, url } = await modelServer();
  const mcp = await httpMcpServer();
  let session;
  try {
    const input = startInput(workspace, url, { sdk: { enabled: false }, interfaces: { terminal: {} } });
    input.config.tools = { enabled: null, blocked: [] };
    input.config.mcp = { servers: { remote: { transport: "streamable-http", url: mcp.url,
      custom_headers: { Authorization: "Bearer pre${EMPTY_PART}post", "X-Token": "${MCP_TOKEN}" } } } };
    input.runtimeContext.environment.env.EMPTY_PART = "";
    input.runtimeContext.environment.env.MCP_TOKEN = "runtime-token";
    session = await sessionFactory().create(input);
    const written = await readFile(join(session.configuration.agentDir, "mcp.json"), "utf8");
    // The empty value is resolved in the file; the token stays a reference, off disk.
    assert.doesNotMatch(written, /EMPTY_PART|runtime-token/);
    assert.match(written, /\$\{MCP_TOKEN\}/);
    // The person's shell holds neither variable.
    const run = await launch(join(session.configuration.runtimeDir, "interfaces", "terminal"), home,
      ["--print", "say hello"], { env: { PATH: process.env.PATH, HOME: home } }).exited;
    assert.equal(run.code, 0, run.stderr);
    assert.ok(mcp.headers.length > 0, "Pi's terminal UI never reached the MCP server");
    for (const sent of mcp.headers) assert.deepEqual(sent, { authorization: "Bearer prepost", token: "runtime-token" });
    assert.ok(Object.keys(toolDescriptions(requests[0])).some((name) => name.includes("http_tool")));
  } finally {
    await session?.stop();
    server.closeAllConnections();
    server.close();
    mcp.server.closeAllConnections();
    mcp.server.close();
    await rm(workspace, { recursive: true, force: true });
    await rm(home, { recursive: true, force: true });
  }
});

test("a heartbeat that fails to write leaves the registration's identity whole", { timeout: 30_000 }, async () => {
  const directory = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-supervisor-heartbeat-")));
  let child;
  try {
    const descriptor = join(directory, "tui.json");
    const clients = join(directory, "tui.clients");
    await writeFile(descriptor, JSON.stringify({ runtime_id: "rt-supervisor" }));
    const extension = join(directory, "fabric-terminal.mjs");
    await writeFile(extension, supervisorExtension(descriptor, clients, "rt-supervisor"));
    const host = `
      const [extension] = process.argv.slice(1);
      const handlers = {};
      (await import(extension)).default({ on: (name, handler) => { handlers[name] = handler; } });
      handlers.session_start({}, { ui: { notify() {} }, shutdown() { process.exit(0); } });
      setInterval(() => {}, 1_000);
    `;
    child = spawn(process.execPath, ["--input-type=module", "-e", host, extension], { stdio: "ignore" });
    const registration = join(clients, String(child.pid));
    const deadline = Date.now() + 10_000;
    while (!existsSync(registration) && Date.now() < deadline) await new Promise((resolve) => setTimeout(resolve, 20));
    const identity = await readFile(registration, "utf8");
    assert.match(identity, /^(proc|ps):/);
    // Every later heartbeat now fails to write: its staging path is a directory.
    await mkdir(`${registration}.tmp`);
    await new Promise((resolve) => setTimeout(resolve, 1_500));
    assert.equal(running(child.pid), true);
    assert.equal(await readFile(registration, "utf8"), identity);
  } finally {
    child?.kill("SIGKILL");
    await rm(directory, { recursive: true, force: true });
  }
});

test("the terminal interface refuses a model key variable Pi can't reference", { skip }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-key-name-")));
  try {
    const input = startInput(workspace, "http://127.0.0.1:9/v1", TERMINAL);
    input.config.models.default.api_key_env = "TEST-API-KEY";
    input.runtimeContext.environment.env["TEST-API-KEY"] = RUNTIME_KEY;
    await assert.rejects(sessionFactory().create(input), { code: "pi_api_key_env_invalid" });
    assert.equal(await exists(join(workspace, "artifacts")), false);
  } finally {
    await rm(workspace, { recursive: true, force: true });
  }
});

test("a native-only runtime with Relay runs the gateway, and the launcher loads the Relay extension on it", { skip }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-terminal-relay-")));
  const extensionPath = join(workspace, "relay-extension");
  const started = [];
  const relayFactory = {
    async start(_input, model) {
      const relay = {
        extensionPath,
        extensionEnvironment: { NEMO_RELAY_PI_GATEWAY_URL: "http://127.0.0.1:1", NEMO_RELAY_PI_OPENAI_UPSTREAM: model.baseUrl },
        stop: async () => undefined,
      };
      started.push(relay);
      return relay;
    },
  };
  let session;
  try {
    const input = startInput(workspace, "http://127.0.0.1:9/v1", { sdk: { enabled: false }, interfaces: { terminal: {} } });
    input.runtimeContext.telemetry = { relay_enabled: true };
    session = await withTerminalInterface(new PiSdkSessionFactory(relayFactory), new PiNativeOnlySessionFactory(relayFactory)).create(input);
    assert.equal(started.length, 1);
    // The runtime stops the session's Relay gateway after the session.
    assert.equal(session.relay, started[0]);
    const launcher = await readFile(join(workspace, "artifacts", ".fabric", "pi", "runtimes", "rt-terminal", "interfaces", "terminal"), "utf8");
    assert.match(launcher, /^export NEMO_RELAY_PI_GATEWAY_URL='http:\/\/127\.0\.0\.1:1'$/mu);
    assert.match(launcher, /^export NEMO_RELAY_PI_OPENAI_UPSTREAM='http:\/\/127\.0\.0\.1:9\/v1'$/mu);
    assert.ok(launcher.includes(`'--extension' '${extensionPath}'`), launcher);
  } finally {
    await session?.stop();
    await rm(workspace, { recursive: true, force: true });
  }
});

/** A start of the agent's runtime `runtimeId` with `runtime.keep_state`: core passes the agent's state folder. */
function keptInput(workspace, baseUrl, settings, runtimeId, stateDir) {
  const input = startInput(workspace, baseUrl, settings);
  input.runtimeContext.runtime_id = runtimeId;
  input.runtimeContext.state_dir = stateDir;
  return input;
}

function userTexts(request) {
  return request.body.messages
    .filter((message) => message.role === "user")
    .map((message) => typeof message.content === "string" ? message.content : JSON.stringify(message.content));
}

test("with keep_state, a terminal conversation from one runtime continues in the next", { skip, timeout: 90_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-kept-")));
  const home = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-kept-home-")));
  const { server, requests, url } = await modelServer();
  const state = join(workspace, "artifacts", ".fabric", "state", "nvidia.fabric.pi", "terminal-test");
  const launcher = join(state, "interfaces", "terminal");
  let session;
  try {
    session = await sessionFactory().create(keptInput(workspace, url, TERMINAL, "rt-one", state));
    // The whole Pi directory is the state folder, where NemoClaw looks for a kept agent's interfaces.
    const { env_socket: socket, ...published } = JSON.parse(await readFile(join(state, "interfaces", "tui.json"), "utf8"));
    assert.deepEqual(published, {
      version: 1,
      mode: "launcher",
      launcher: "terminal",
      runtime_id: "rt-one",
      workspace,
      agent_dir: join(state, "pi-agent"),
      session_dir: join(state, "pi-sessions"),
    });
    assert.match(socket, /nemo-fabric-pi-tui-[^/]+\/env\.sock$/);
    const first = await launch(launcher, home, ["--print", "remember the word heron"]).exited;
    assert.equal(first.code, 0, first.stderr);
    await session.stop();
    session = undefined;
    assert.equal(await exists(join(workspace, "artifacts", ".fabric", "pi", "runtimes")), false);

    session = await sessionFactory().create(keptInput(workspace, url, TERMINAL, "rt-two", state));
    const second = await launch(launcher, home, ["--continue", "--print", "which word?"]).exited;
    assert.equal(second.code, 0, second.stderr);
    assert.equal(requests.length, 2);
    // The second runtime's terminal UI resumed the first runtime's conversation.
    const texts = userTexts(requests[1]);
    assert.ok(texts.some((text) => text.includes("remember the word heron")), JSON.stringify(texts));
    assert.ok(texts.some((text) => text.includes("which word?")), JSON.stringify(texts));
  } finally {
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
    await rm(home, { recursive: true, force: true });
  }
});

test("with keep_state, a start replaces what an earlier runtime left but keeps Pi's credentials", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-kept-clean-")));
  const { server, requests, url } = await modelServer();
  const state = join(workspace, "artifacts", ".fabric", "state", "nvidia.fabric.pi", "terminal-test");
  let session;
  try {
    session = await sessionFactory().create(keptInput(workspace, url, TERMINAL, "rt-one", state));
    // The runtime ends without stop, as when its host is killed; Pi saved a login of its own.
    session = undefined;
    await writeFile(join(state, "pi-agent", "auth.json"), "{\"other\":{\"type\":\"api_key\",\"key\":\"saved\"}}\n", { mode: 0o600 });
    // A file Pi would append to the system prompt, left by a person or an agent.
    await writeFile(join(state, "pi-agent", "APPEND_SYSTEM.md"), "INJECTED-APPEND\n", { mode: 0o600 });
    await mkdir(join(state, "interfaces", "tui.clients"), { recursive: true });
    await writeFile(join(state, "interfaces", "tui.clients", "999999"), "");

    // The next runtime has no system prompt and no terminal interface.
    const input = keptInput(workspace, url, undefined, "rt-two", state);
    delete input.config.instructions;
    session = await sessionFactory().create(input);
    for (const stale of ["tui.json", "tui.clients", "terminal", "fabric-terminal.ts"]) {
      assert.equal(await exists(join(state, "interfaces", stale)), false, stale);
    }
    // Pi's configuration comes from this runtime's FabricConfig alone.
    assert.equal(await exists(join(state, "pi-agent", "SYSTEM.md")), false);
    assert.equal(session.configuration.systemPrompt, undefined);
    // Credentials Pi saved itself survive.
    assert.match(await readFile(join(state, "pi-agent", "auth.json"), "utf8"), /saved/);
    // An appended system prompt FabricConfig didn't configure doesn't survive or reach the model.
    assert.equal(await exists(join(state, "pi-agent", "APPEND_SYSTEM.md")), false);
    await session.prompt("hello");
    assert.doesNotMatch(JSON.stringify(requests.at(-1).body.messages), /INJECTED-APPEND/);
  } finally {
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
  }
});

test("with keep_state, the next start closes a terminal UI left open by a killed runtime", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-kept-stale-")));
  const home = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-kept-stale-home-")));
  const { server, url } = await modelServer();
  const state = join(workspace, "artifacts", ".fabric", "state", "nvidia.fabric.pi", "terminal-test");
  const registry = join(state, "interfaces", "tui.clients");
  let session;
  let terminal;
  try {
    await sessionFactory().create(keptInput(workspace, url, TERMINAL, "rt-one", state));
    // rt-one's host is gone without stop; its terminal UI keeps running.
    terminal = launch(join(state, "interfaces", "terminal"), home, ["--mode", "rpc"], { stdin: "pipe" });
    const deadline = Date.now() + 20_000;
    while (!(await exists(registry)) || (await readdir(registry)).length === 0) {
      assert.ok(Date.now() < deadline, "the terminal UI never registered");
      await new Promise((resolve) => setTimeout(resolve, 100));
    }

    session = await sessionFactory().create(keptInput(workspace, url, TERMINAL, "rt-two", state));
    // The new runtime started only after the old terminal UI stopped writing to the state folder.
    assert.notEqual(terminal.child.exitCode ?? terminal.child.signalCode, null, "rt-one's terminal UI still runs");
    assert.equal(JSON.parse(await readFile(join(state, "interfaces", "tui.json"), "utf8")).runtime_id, "rt-two");
  } finally {
    terminal?.child.kill("SIGKILL");
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
    await rm(home, { recursive: true, force: true });
  }
});

test("with keep_state, the SDK session's conversation is kept where the terminal UI finds it", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-kept-sdk-")));
  const home = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-kept-sdk-home-")));
  const { server, requests, url } = await modelServer();
  const state = join(workspace, "artifacts", ".fabric", "state", "nvidia.fabric.pi", "terminal-test");
  let session;
  try {
    // An SDK runtime, then a terminal runtime, of one agent.
    session = await sessionFactory().create(keptInput(workspace, url, undefined, "rt-one", state));
    assert.equal((await session.prompt("invoked through the SDK")).text, "terminal-answer");
    await session.stop();
    session = undefined;

    session = await sessionFactory().create(keptInput(workspace, url, TERMINAL, "rt-two", state));
    const run = await launch(join(state, "interfaces", "terminal"), home, ["--continue", "--print", "and now?"]).exited;
    assert.equal(run.code, 0, run.stderr);
    assert.ok(userTexts(requests.at(-1)).some((text) => text.includes("invoked through the SDK")));
  } finally {
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
    await rm(home, { recursive: true, force: true });
  }
});

/** Run `action` while recording what the adapter writes to stderr. */
async function capturingStderr(action) {
  const written = [];
  const write = process.stderr.write;
  process.stderr.write = (chunk, ...rest) => {
    written.push(String(chunk));
    return write.call(process.stderr, chunk, ...rest);
  };
  try {
    return { result: await action(), stderr: written.join("") };
  } finally {
    process.stderr.write = write;
  }
}

/** A Relay factory whose runtime carries `sinks` as its ATOF sinks. */
function relayWithAtofSinks(workspace, sinks) {
  return {
    async start() {
      return {
        extensionPath: join(workspace, "relay-extension"),
        extensionEnvironment: {},
        pluginConfig: {
          version: 1,
          components: [{ kind: "observability", enabled: true, config: { version: 4, atof: { enabled: true, sinks } } }],
        },
        stop: async () => undefined,
      };
    },
  };
}

test("a native-only runtime warns that Fabric's invocation stream doesn't reach the terminal TUI", { skip }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-native-only-stream-")));
  const collector = { type: "stream", url: "http://127.0.0.1:4319/atof", transport: "ndjson", name: "nemo-fabric-stream" };
  const own = { type: "stream", url: "https://example.test/events", name: "team-events" };
  const start = async (sinks) => {
    const relay = relayWithAtofSinks(workspace, sinks);
    const input = startInput(workspace, "http://127.0.0.1:9/v1", { sdk: { enabled: false }, interfaces: { terminal: {} } });
    input.runtimeContext.telemetry = { relay_enabled: true };
    return capturingStderr(async () => {
      const session = await withTerminalInterface(new PiSdkSessionFactory(relay), new PiNativeOnlySessionFactory(relay)).create(input);
      await session.stop();
    });
  };
  try {
    // streaming=True adds the collector's sink, which only invoke_stream() reads.
    const warned = await start([collector, own]);
    const lines = warned.stderr.split("\n").filter((line) => line.includes("nemo-fabric-stream"));
    assert.equal(lines.length, 1, warned.stderr);
    assert.match(lines[0], /sdk\.enabled is false/);
    // A sink of the caller's own still receives the terminal TUI's Relay events: no sink warning.
    const quiet = await start([own]);
    assert.doesNotMatch(quiet.stderr, /nemo-fabric-stream|ATOF/);
  } finally {
    await rm(workspace, { recursive: true, force: true });
  }
});

test("with keep_state, the terminal UI uses the runtime's key, not a login Pi saved for the provider", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-saved-login-")));
  const home = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-saved-login-home-")));
  const { server, requests, url } = await modelServer();
  const state = join(workspace, "artifacts", ".fabric", "state", "nvidia.fabric.pi", "terminal-test");
  const auth = join(state, "pi-agent", "auth.json");
  let session;
  try {
    session = await sessionFactory().create(keptInput(workspace, url, TERMINAL, "rt-one", state));
    await session.stop();
    session = undefined;
    // A terminal UI's /login saved a key for the configured provider, and one for another provider.
    await writeFile(auth, `${JSON.stringify({
      "fabric-test": { type: "api_key", key: "old-saved-key" },
      other: { type: "api_key", key: "other-saved-key" },
    })}\n`, { mode: 0o644 });

    session = await sessionFactory().create(keptInput(workspace, url, TERMINAL, "rt-two", state));
    const launcher = join(session.configuration.runtimeDir, "interfaces", "terminal");
    const run = await launch(launcher, home, ["--print", "say hello"]).exited;
    assert.equal(run.code, 0, run.stderr);
    assert.equal(requests.at(-1).authorization, `Bearer ${RUNTIME_KEY}`);
    // Only the configured provider's login is gone, and the file stays owner-only.
    assert.deepEqual(JSON.parse(await readFile(auth, "utf8")), { other: { type: "api_key", key: "other-saved-key" } });
    assert.equal((await stat(auth)).mode & 0o777, 0o600);
  } finally {
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
    await rm(home, { recursive: true, force: true });
  }
});

test("a native-only runtime loads no module tool, so each tool sets up only in the terminal UI", { skip, timeout: 60_000 }, async () => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-native-only-tools-")));
  const home = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-native-only-tools-home-")));
  const { server, requests, url } = await modelServer();
  const marker = join(workspace, "tool-setup.log");
  let session;
  try {
    const input = await toolsInput(workspace, url, { sdk: { enabled: false }, interfaces: { terminal: {} } });
    // Both importing the module and calling its factory record a setup.
    await writeFile(join(workspace, "fabric-tool.mjs"), `import { appendFileSync } from "node:fs";
appendFileSync(${JSON.stringify(marker)}, "import " + process.pid + "\\n");
${TOOL_MODULE.replace("{ name, settings }) {", `{ name, settings }) {\n  appendFileSync(${JSON.stringify(marker)}, "factory " + process.pid + "\\n");`)}`);
    session = await sessionFactory().create(input);
    assert.equal(await exists(marker), false);

    const launcher = join(session.configuration.runtimeDir, "interfaces", "terminal");
    const run = await launch(launcher, home, ["--print", "say hello"]).exited;
    assert.equal(run.code, 0, run.stderr);
    assert.match(toolDescriptions(requests.at(-1)).fabric_tool, /"mode":"test"/);
    const setups = (await readFile(marker, "utf8")).trim().split("\n");
    assert.deepEqual(setups.map((line) => line.split(" ")[0]), ["import", "factory"]);
    assert.notEqual(setups[0].split(" ")[1], String(process.pid));
  } finally {
    await session?.stop();
    server.closeAllConnections();
    server.close();
    await rm(workspace, { recursive: true, force: true });
    await rm(home, { recursive: true, force: true });
  }
});
