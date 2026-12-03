// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Pi's terminal UI as a native interface of a Fabric runtime. Every runtime
// writes Pi's own files to its agent directory (agent-directory.ts), so the
// terminal UI is the stock `pi` CLI pointed at them: PI_CODING_AGENT_DIR plus
// the flags for what files can't carry. With harness.settings.interfaces.terminal,
// withTerminalInterface writes that launcher once the runtime is ready, whether
// or not it runs the embedded SDK session.
// A person starts the terminal UI with `openshell sandbox exec --tty`, outside
// the adapter's process tree, so the adapter can't own it as a child; a
// generated extension registers each one and closes it when the runtime stops.
// The launcher holds paths and switches, never secrets: models.json names the
// key's environment variable, and Pi reads it when the terminal UI starts.
// With runtime.keep_state, every runtime of the agent uses the same directory,
// so terminal conversations in pi-sessions outlive the runtime, and a start
// first retires the terminal interface a runtime that ended without stop left.

import { execFile } from "node:child_process";
import { access, chmod, mkdir, readdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

import type { AdapterCheckResult, CheckLevel } from "nemo-fabric-adapter-contract";
import { LifecycleError, type AdapterStartInput } from "nemo-fabric-adapters-common";

import { agentDirectory, keepsState, runtimeDirectory } from "./agent-directory.js";
import type { PiNativeConfiguration, PiNativeCustomTool } from "./native-configuration.js";
import { PiNativeOnlySessionFactory } from "./native-only.js";
import { RELAY_ENV_NAMES, type PiRelayRuntime } from "./relay.js";
import type { PiPromptOutcome, PiSessionFactory, PiSessionHandle } from "./runtime.js";
import { executionPaths, terminalEnabled } from "./settings.js";
import { PiTerminalEnvironmentServer, removeSocketDirectory, terminalEnvironment } from "./terminal-environment.js";

export { terminalEnabled };

const execFileAsync = promisify(execFile);

/** The launch helper shipped beside this module (dist/terminal-launch.js). */
const TERMINAL_LAUNCH_HELPER = fileURLToPath(new URL("./terminal-launch.js", import.meta.url));

/** How long `stop` waits after SIGTERM before it sends SIGKILL to open terminal UIs, as the Hermes adapter does. */
const TERMINAL_STOP_GRACE_MS = 5_000;
/** How long stop waits, after SIGKILL, for each terminal UI it signalled to exit. */
const TERMINAL_KILL_CONFIRM_MS = 2_000;
const TERMINAL_HEARTBEAT_MS = 500;
/** How long a terminal UI waits for its orderly shutdown before it sends itself SIGTERM. */
const TERMINAL_SELF_TERMINATE_MS = 2_000;
const TOOL_NAME = /^[A-Za-z0-9_.:-]+$/u;

/** The bundled `pi` CLI of the Pi package the adapter's SDK session uses, so both run one version. */
export async function resolvePiCli(): Promise<string> {
  let entry: string;
  try {
    entry = fileURLToPath(import.meta.resolve("@earendil-works/pi-coding-agent"));
  } catch {
    throw new LifecycleError("pi_harness_unavailable", "The Pi coding agent package is not installed");
  }
  for (let directory = dirname(entry); directory !== dirname(directory); directory = dirname(directory)) {
    let manifest: { name?: unknown; bin?: unknown };
    try {
      manifest = JSON.parse(await readFile(join(directory, "package.json"), "utf8")) as typeof manifest;
    } catch {
      continue;
    }
    if (manifest.name !== "@earendil-works/pi-coding-agent") continue;
    const bin = typeof manifest.bin === "object" && manifest.bin !== null
      ? (manifest.bin as Record<string, unknown>).pi
      : undefined;
    if (typeof bin !== "string") break;
    const cli = join(directory, bin);
    try {
      await access(cli);
      return cli;
    } catch {
      break;
    }
  }
  throw new LifecycleError("pi_harness_incompatible", "The installed Pi package does not provide its `pi` CLI");
}

function shellQuote(value: string): string {
  return `'${value.replaceAll("'", "'\\''")}'`;
}

function toolList(names: readonly string[], field: string): string {
  for (const name of names) {
    if (!TOOL_NAME.test(name)) {
      throw new LifecycleError("pi_invalid_settings", `Pi's terminal UI can't pass ${field} tool name ${JSON.stringify(name)}`);
    }
  }
  return names.join(",");
}

/**
 * The `pi` arguments for what the agent directory's files can't carry: the embedded
 * session's isolation, its extension and skill paths, its tool policy, and the
 * terminal UI's own extensions.
 */
export function terminalArguments(plan: PiNativeConfiguration, terminalExtensions: readonly string[]): string[] {
  const args = [
    // The embedded session doesn't trust the project: no .pi/ settings, resources or MCP servers.
    "--no-approve",
    // The embedded session loads no ambient extensions, skills, prompts, themes or context files.
    "--no-extensions", "--no-skills", "--no-prompt-templates", "--no-themes", "--no-context-files",
  ];
  for (const path of terminalExtensions) args.push("--extension", path);
  // --no-extensions also turns off built-in MCP, which reads the agent directory's mcp.json.
  if (Object.keys(plan.mcpServers).length > 0) args.push("--extension", "builtin:mcp");
  for (const path of plan.extensionPaths) args.push("--extension", path);
  for (const path of plan.skillPaths) args.push("--skill", path);
  if (plan.toolsEnabled !== undefined && plan.toolsEnabled !== null) {
    if (plan.toolsEnabled.length === 0) args.push("--no-tools");
    else args.push("--tools", toolList(plan.toolsEnabled, "enabled"));
  }
  if (plan.toolsBlocked.length > 0) args.push("--exclude-tools", toolList(plan.toolsBlocked, "blocked"));
  return args;
}

export function launcherScript(options: {
  node: string;
  /** The launch helper, which fetches the runtime's environment and runs the CLI. */
  helper: string;
  cli: string;
  agentDir: string;
  sessionDir: string;
  workspace: string;
  descriptor: string;
  /** The runtime that writes this launcher; the helper refuses another runtime's tui.json. */
  runtimeId: string;
  args: string[];
  environment?: Readonly<Record<string, string>>;
}): string {
  const exports = Object.entries({
    PI_CODING_AGENT_DIR: options.agentDir,
    PI_CODING_AGENT_SESSION_DIR: options.sessionDir,
    // The embedded session makes no model-catalog, version or telemetry requests.
    PI_OFFLINE: "1",
    PI_SKIP_VERSION_CHECK: "1",
    PI_TELEMETRY: "0",
    ...options.environment,
  }).map(([name, value]) => `export ${name}=${shellQuote(value)}`);
  return [
    "#!/bin/sh",
    "# Opens Pi's terminal UI in a separate session with this NeMo Fabric runtime's",
    "# configuration. It holds paths, switches and endpoints, never credentials (the",
    "# runtime refuses a base_url with a user name or password). Its launch helper",
    "# fetches the runtime's environment and model key from the running runtime.",
    `if [ ! -e ${shellQuote(options.descriptor)} ]; then`,
    "  echo 'This NeMo Fabric runtime is not running.' >&2",
    "  exit 1",
    "fi",
    // The Relay extension's variables come only from this runtime, never the person's shell.
    `unset ${RELAY_ENV_NAMES.join(" ")}`,
    ...exports,
    `cd ${shellQuote(options.workspace)} || exit 1`,
    // The helper uses process.execve, still experimental in Node; keep its warning off the TUI.
    `exec ${[options.node, "--disable-warning=ExperimentalWarning", options.helper, options.descriptor, options.runtimeId, options.cli,
      ...options.args].map(shellQuote).join(" ")} "$@"`,
    "",
  ].join("\n");
}

/**
 * A Pi extension that ties each terminal UI to the runtime: it registers the
 * process while it runs, refreshes the registration as a heartbeat, and shuts
 * Pi down in order when the runtime's tui.json attachment file disappears or
 * names another runtime of the agent.
 */
export function supervisorExtension(descriptor: string, clients: string, runtimeId: string): string {
  return `// Generated by the NeMo Fabric Pi adapter. Ties this terminal UI to its runtime.
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const DESCRIPTOR = ${JSON.stringify(descriptor)};
const CLIENTS = ${JSON.stringify(clients)};
const RUNTIME_ID = ${JSON.stringify(runtimeId)};
const ENTRY = join(CLIENTS, String(process.pid));
const STAGING = ENTRY + ".tmp";

// This process's identity, recorded with its PID, so the runtime can still signal it
// while its heartbeat is stale (a suspended terminal UI) without signalling a later
// process that reuses the PID. It matches processIdentity() in the adapter.
function identity() {
  try {
    const stat = readFileSync("/proc/self/stat", "utf8");
    const start = stat.slice(stat.lastIndexOf(")") + 2).split(" ")[19];
    if (/^\\d+$/.test(start ?? "")) return "proc:" + start;
  } catch {
    // No /proc: ask ps.
  }
  // The launcher's PATH is the person's, so look in the usual places too.
  for (const ps of ["ps", "/bin/ps", "/usr/bin/ps"]) {
    try {
      // lstart follows TZ and the locale; fix both so the runtime reads the same text.
      const start = execFileSync(ps, ["-o", "lstart=", "-p", String(process.pid)], {
        encoding: "utf8", stdio: ["ignore", "pipe", "ignore"],
        env: { ...process.env, TZ: "UTC", LC_ALL: "C" },
      }).trim().replace(/\\s+/g, " ");
      if (start.length > 0) return "ps:" + start;
    } catch {
      // Try the next location.
    }
  }
  return "";
}
const IDENTITY = identity();

function close(message) {
  supervisor.stopping = true;
  clearInterval(supervisor.timer);
  // The terminal UI acts on shutdown() at once; other modes defer it until a
  // command finishes, so fall back to SIGTERM, which Pi also handles in order.
  setTimeout(() => process.kill(process.pid, "SIGTERM"), ${TERMINAL_SELF_TERMINATE_MS});
  try {
    supervisor.context?.ui?.notify?.(message, "warning");
    supervisor.context?.shutdown();
  } catch {
    // A context Pi has already torn down; the SIGTERM above still closes Pi.
  }
}

// Pi reruns extension factories when a person switches sessions (/new, /resume,
// /fork), so one process-wide heartbeat serves every session, and it holds only
// the current session's context.
const STATE = Symbol.for("nemo-fabric.pi.terminal-supervisor");
const supervisor = (globalThis[STATE] ??= { context: undefined, stopping: false, timer: undefined, registered: false });

function published() {
  try {
    return JSON.parse(readFileSync(DESCRIPTOR, "utf8")).runtime_id === RUNTIME_ID;
  } catch {
    return false;
  }
}

function beat() {
  if (supervisor.stopping) return;
  // Without an identity, stop couldn't tell this process from one that later reuses its
  // PID, so it couldn't close a suspended terminal UI safely: don't run unmanaged.
  if (IDENTITY === "") {
    close("Pi can't identify its own process (no /proc or ps), so the NeMo Fabric runtime can't manage it; closing Pi.");
    return;
  }
  // Register before checking the attachment file. The runtime removes the file before it
  // scans the registrations, so a terminal UI that still sees the file is registered by
  // the time stop scans, and one that registers later finds the file gone and closes
  // itself, however long it pauses in between.
  try {
    mkdirSync(CLIENTS, { recursive: true, mode: 0o700 });
    // Written whole, then renamed into place: a failed write never leaves the registration
    // without its identity, which stop needs to close a suspended terminal UI.
    writeFileSync(STAGING, IDENTITY, { mode: 0o600 });
    renameSync(STAGING, ENTRY);
    supervisor.registered = true;
  } catch {
    // Unregistered, stop couldn't find this terminal UI: don't run that way. A later
    // heartbeat that fails is retried; the registration from earlier ones remains.
    if (!supervisor.registered) {
      close("Pi couldn't register with the NeMo Fabric runtime; closing Pi.");
      return;
    }
  }
  if (!published()) {
    close("The NeMo Fabric runtime stopped; closing Pi.");
  }
}

export default function (pi) {
  if (supervisor.timer === undefined) {
    supervisor.timer = setInterval(beat, ${TERMINAL_HEARTBEAT_MS});
    supervisor.timer.unref?.();
    process.once("exit", () => {
      // Best effort: a throw here would make process.exit() itself throw.
      try {
        rmSync(ENTRY, { force: true });
      } catch {
        // The registration directory is unusable; stop finds no registration either way.
      }
    });
  }
  pi.on("session_start", (_event, ctx) => {
    supervisor.context = ctx;
    beat();
  });
  pi.on("session_shutdown", () => {
    supervisor.context = undefined;
  });
}
`;
}

/** A module that registers the runtime's Fabric module tools in the terminal UI. */
export function toolBridgeExtension(workspace: string, tools: readonly PiNativeCustomTool[]): string {
  const imports = tools.map((tool, index) => `import * as tool${index} from ${JSON.stringify(tool.path)};`);
  const registrations = tools.map((tool, index) =>
    `  pi.registerTool(await tool${index}[${JSON.stringify(tool.exportName)}](` +
    // JSON.parse keeps every configured key, including an own "__proto__", which an
    // object literal would treat as a prototype setter.
    `{ name: ${JSON.stringify(tool.name)}, settings: JSON.parse(${JSON.stringify(JSON.stringify(tool.settings))}), ` +
    "workspace: WORKSPACE }));");
  return [
    "// Generated by the NeMo Fabric Pi adapter. Registers the runtime's tools.definitions.",
    ...imports,
    "",
    `const WORKSPACE = ${JSON.stringify(workspace)};`,
    "",
    "export default async function (pi) {",
    ...registrations,
    "}",
    "",
  ].join("\n");
}

async function writePrivate(path: string, contents: string, mode = 0o600): Promise<void> {
  await writeFile(path, contents, { mode });
  // writeFile applies the mode only to a new file; a kept directory can hold an older one.
  await chmod(path, mode);
}

/**
 * The attachment file, `interfaces/tui.json`: owner-only, published once the runtime
 * is ready, removed first at stop. It shares `version`, `mode`, and `workspace` with the
 * Hermes adapter's descriptor. Pi's terminal UI has no backend to attach to, so `mode` is
 * `launcher`, and the launcher and Pi's directories take the place of a port and token.
 */
export interface PiTuiDescriptor {
  version: 1;
  mode: "launcher";
  launcher: "terminal";
  /** The runtime that published the attachment file; with runtime.keep_state, runtimes of the agent share its path. */
  runtime_id: string;
  workspace: string;
  agent_dir: string;
  session_dir: string;
  /** The runtime's owner-only socket from which the launch helper fetches its environment. */
  env_socket: string;
}

/** What the launcher needs to load the runtime's Relay Pi extension. */
export interface PiTerminalRelay {
  readonly extensionPath: string;
  readonly extensionEnvironment: Readonly<Record<string, string>>;
}

/** The terminal TUI interface of one runtime. */
export class PiTerminal {
  readonly launcher: string;
  readonly descriptorPath: string;
  private readonly descriptor: PiTuiDescriptor;
  private readonly clients: string;
  private readonly server: PiTerminalEnvironmentServer;
  private withdrawn = false;

  private constructor(launcher: string, descriptorPath: string, descriptor: PiTuiDescriptor, clients: string,
    server: PiTerminalEnvironmentServer) {
    this.launcher = launcher;
    this.descriptorPath = descriptorPath;
    this.descriptor = descriptor;
    this.clients = clients;
    this.server = server;
  }

  /**
   * Write the launcher and the terminal UI's own extensions beside the runtime's agent
   * directory, which the session already wrote; the launcher refuses to run until {@link publish}.
   */
  static async prepare(plan: PiNativeConfiguration, directory: string, runtimeId: string, node: string,
    cli: string, environment: Readonly<Record<string, string>>, relay?: PiTerminalRelay): Promise<PiTerminal> {
    // Stop tells a suspended terminal UI from a process that reused its PID by its identity.
    if (await processIdentity(process.pid) === undefined) {
      throw new LifecycleError(
        "pi_terminal_unsupported_platform",
        "Pi's terminal interface needs /proc or ps to identify the terminal UIs it closes at stop",
      );
    }
    const server = await PiTerminalEnvironmentServer.start(environment);
    try {
      return await PiTerminal.write(plan, directory, runtimeId, node, cli, server, relay);
    } catch (error) {
      await server.close().catch(() => undefined);
      throw error;
    }
  }

  private static async write(plan: PiNativeConfiguration, directory: string, runtimeId: string, node: string,
    cli: string, server: PiTerminalEnvironmentServer, relay?: PiTerminalRelay): Promise<PiTerminal> {
    const sessionDir = plan.sessionDir;
    const interfaces = join(directory, "interfaces");
    const descriptorPath = join(interfaces, "tui.json");
    const clients = join(interfaces, "tui.clients");
    for (const path of [sessionDir, interfaces]) {
      await mkdir(path, { recursive: true, mode: 0o700 });
    }
    // Only the terminal UI loads these, so they stay out of the shared agent directory.
    const extensions = [join(interfaces, "fabric-terminal.ts")];
    await writePrivate(extensions[0]!, supervisorExtension(descriptorPath, clients, runtimeId));
    if (plan.customTools.length > 0) {
      extensions.push(join(interfaces, "fabric-tools.ts"));
      await writePrivate(extensions.at(-1)!, toolBridgeExtension(plan.workspace, plan.customTools));
    }
    // With Relay, terminal turns go through the runtime's gateway as their own Relay sessions.
    if (relay !== undefined && !plan.extensionPaths.includes(relay.extensionPath)) {
      extensions.push(relay.extensionPath);
    }
    const launcher = join(interfaces, "terminal");
    await writePrivate(launcher, launcherScript({
      node,
      helper: TERMINAL_LAUNCH_HELPER,
      cli,
      agentDir: plan.agentDir,
      sessionDir,
      workspace: plan.workspace,
      descriptor: descriptorPath,
      runtimeId,
      args: terminalArguments(plan, extensions),
      environment: relay?.extensionEnvironment,
    }), 0o700);
    const descriptor: PiTuiDescriptor = {
      version: 1,
      mode: "launcher",
      launcher: "terminal",
      runtime_id: runtimeId,
      workspace: plan.workspace,
      agent_dir: plan.agentDir,
      session_dir: sessionDir,
      env_socket: server.socketPath,
    };
    return new PiTerminal(launcher, descriptorPath, descriptor, clients, server);
  }

  /** Whether a person can open the terminal TUI now: the launcher and the published descriptor exist. */
  async available(): Promise<boolean> {
    if (this.withdrawn) return false;
    try {
      await Promise.all([access(this.launcher), access(this.descriptorPath)]);
      return true;
    } catch {
      return false;
    }
  }

  /** Let the launcher run: publish the descriptor once the runtime is ready. */
  async publish(): Promise<void> {
    // Terminal UIs read it while they run, so it appears whole.
    const staging = `${this.descriptorPath}.${process.pid}.tmp`;
    try {
      await writePrivate(staging, `${JSON.stringify(this.descriptor)}\n`);
      await rename(staging, this.descriptorPath);
    } finally {
      // Gone after a successful rename; otherwise don't leave it in a kept directory.
      await rm(staging, { force: true }).catch(() => undefined);
    }
  }

  /**
   * Close the interface before the runtime stops, as the Hermes adapter stops its
   * interfaces: remove the descriptor so the launcher refuses new terminal UIs,
   * send SIGTERM to each open terminal UI's process group, and send SIGKILL to
   * those still running after the grace period.
   */
  async withdraw(): Promise<void> {
    if (this.withdrawn) return;
    let unpublishError: unknown;
    try {
      await rm(this.descriptorPath, { force: true });
    } catch (error) {
      unpublishError = error;
    }
    // No new launch gets the runtime's environment once stop has begun, even if the
    // attachment file couldn't be removed.
    await this.server.close();
    // Close terminal UIs even then: a suspended one can't close itself. Withdrawn only once
    // the attachment file is gone and the terminal UIs are closed, so a retry repeats both.
    let closeError: unknown;
    try {
      await closeTerminals(this.clients);
    } catch (error) {
      closeError = error;
    }
    if (unpublishError !== undefined && closeError !== undefined) {
      // Both matter: tui.json may remain, and terminal UIs may still run.
      throw new AggregateError([unpublishError, closeError], "Pi's terminal interface could not be withdrawn");
    }
    if (unpublishError !== undefined) throw unpublishError;
    if (closeError !== undefined) throw closeError;
    this.withdrawn = true;
  }
}

/**
 * Close the registered terminal UIs as the Hermes adapter stops its interfaces:
 * send SIGTERM to each one's process group, send SIGKILL to the groups still
 * running after the grace period, and remove their registrations.
 */
async function closeTerminals(clients: string): Promise<void> {
  // The attachment file is already gone. A terminal UI registers before it checks that file,
  // so any terminal UI that saw it published is registered now; any other closes itself.
  const { live, unverified } = await liveTerminals(clients);
  // A terminal UI whose identity can't be read when it is signalled isn't signalled either.
  const unsignalled = await stopTerminals(live, TERMINAL_STOP_GRACE_MS);
  unverified.push(...unsignalled);
  if (unverified.length > 0) {
    // Keep these registrations for a retry; remove the ones just closed.
    for (const terminal of live) {
      if (!unsignalled.includes(terminal.pid)) await rm(join(clients, String(terminal.pid)), { force: true });
    }
    throw new LifecycleError(
      "pi_interface_cleanup_incomplete",
      "A Pi terminal UI couldn't be verified and signalled, or still ran after SIGKILL; its registration is kept",
      { metadata: { pids: unverified } },
    );
  }
  await rm(clients, { recursive: true, force: true });
}

/** A registered terminal UI: its PID and the identity it recorded, if any. */
interface RegisteredTerminal {
  pid: number;
  identity: string;
}

/**
 * SIGTERM each terminal UI's process group, then SIGKILL the groups after the grace period,
 * and wait for the terminal UIs SIGKILL reached to exit. Returns the PIDs stop can't show are
 * gone: their identity couldn't be read, the signal failed, or the process still ran after SIGKILL.
 */
async function stopTerminals(terminals: readonly RegisteredTerminal[], graceMs: number): Promise<number[]> {
  if (terminals.length === 0) return [];
  await signal(terminals, "SIGTERM");
  const exited = new Set<number>();
  const deadline = Date.now() + graceMs;
  for (;;) {
    for (const { pid } of terminals) if (!alive(pid)) exited.add(pid);
    if (exited.size === terminals.length || Date.now() >= deadline) break;
    await sleep(100);
  }
  // The group too: processes the terminal UI's tools started can outlive it. A terminal UI
  // seen to exit gets no signal of its own, since its PID may now belong to another process.
  const killed = terminals.filter(({ pid }) => !exited.has(pid));
  const unsignalled = [
    ...await signal(killed, "SIGKILL"),
    ...await signal(terminals.filter(({ pid }) => exited.has(pid)), "SIGKILL", { groupOnly: true }),
  ];
  // SIGKILL takes effect asynchronously, and not while a process waits in the kernel, such as
  // on a slow disk. A terminal UI's registration is removed only once it is gone, so a kept
  // directory's next runtime never starts while it can still write to pi-sessions.
  let running = killed.filter(({ pid }) => !unsignalled.includes(pid));
  const confirmBy = Date.now() + TERMINAL_KILL_CONFIRM_MS;
  for (;;) {
    const still: RegisteredTerminal[] = [];
    for (const terminal of running) if (await stillRunning(terminal)) still.push(terminal);
    running = still;
    if (running.length === 0 || Date.now() >= confirmBy) break;
    await sleep(50);
  }
  return [...unsignalled, ...running.map(({ pid }) => pid)];
}

/**
 * Whether a terminal UI is still running: its PID is alive, isn't a zombie, and isn't held by
 * a later process. An identity that can't be read counts as running, so stop keeps it.
 */
async function stillRunning({ pid, identity }: RegisteredTerminal): Promise<boolean> {
  if (!alive(pid)) return false;
  const current = await lookupIdentity(pid);
  if (current !== undefined && comparableIdentities(current, identity) && current !== identity) return false;
  return !(await zombie(pid));
}

/** Whether a process has exited and waits for its parent to collect it, so it runs no code. */
async function zombie(pid: number): Promise<boolean> {
  try {
    const stat = await readFile(`/proc/${pid}/stat`, "utf8");
    return stat.slice(stat.lastIndexOf(")") + 2).startsWith("Z");
  } catch {
    // No /proc: ask ps.
  }
  try {
    const { stdout } = await execFileAsync("ps", ["-o", "stat=", "-p", String(pid)], { encoding: "utf8" });
    return stdout.trim().startsWith("Z");
  } catch {
    return false;
  }
}

/** Whether two identities come from the same source (/proc or ps), so comparing them means something. */
function comparableIdentities(a: string, b: string): boolean {
  const kind = (identity: string) => identity.slice(0, identity.indexOf(":") + 1);
  return kind(a).length > 0 && kind(a) === kind(b);
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** How stop looks up a process's identity; tests replace it to simulate a failing lookup. */
let lookupIdentity: (pid: number) => Promise<string | undefined> = (pid) => processIdentity(pid);

/** Replace the identity lookup stop uses, for tests; returns a function that restores it. */
export function replaceIdentityLookupForTesting(
  lookup: (pid: number) => Promise<string | undefined>,
): () => void {
  const previous = lookupIdentity;
  lookupIdentity = lookup;
  return () => {
    lookupIdentity = previous;
  };
}

/**
 * A process's identity: its start time, which tells a terminal UI from a later process
 * that reuses its PID. It is `proc:<clock ticks since boot>` from /proc/<pid>/stat on
 * Linux, otherwise `ps:<lstart>` from ps, and undefined when neither is available. The
 * generated supervisor extension records the same value for itself.
 */
export async function processIdentity(pid: number): Promise<string | undefined> {
  try {
    const stat = await readFile(`/proc/${pid}/stat`, "utf8");
    // Fields after the parenthesized command name; starttime is field 22, the 20th of these.
    const start = stat.slice(stat.lastIndexOf(")") + 2).split(" ")[19];
    if (start !== undefined && /^\d+$/u.test(start)) return `proc:${start}`;
  } catch {
    // No /proc: ask ps.
  }
  try {
    // lstart follows TZ and the locale; fix both so it matches what the supervisor recorded.
    const { stdout } = await execFileAsync("ps", ["-o", "lstart=", "-p", String(pid)], {
      encoding: "utf8",
      env: { ...process.env, TZ: "UTC", LC_ALL: "C" },
    });
    const start = stdout.trim().replace(/\s+/gu, " ");
    if (start.length > 0) return `ps:${start}`;
  } catch {
    // No ps, or no such process.
  }
  return undefined;
}

/**
 * Registered terminal UIs that still run, decided by process identity alone. A
 * registration counts while the identity the terminal UI recorded matches the process
 * under its PID, whatever its heartbeat says (a suspended terminal UI stops heartbeating);
 * a mismatch means another process reuses the PID. A registration whose identity can't
 * be read or compared is unverified: it isn't signalled, since that could hit an
 * unrelated process, and it is kept for a retried stop to verify.
 */
async function liveTerminals(clients: string): Promise<{ live: RegisteredTerminal[]; unverified: number[] }> {
  let entries: string[];
  try {
    entries = await readdir(clients);
  } catch (error) {
    // Only a missing registry is an empty one; one that can't be read may hide terminal UIs.
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return { live: [], unverified: [] };
    throw new LifecycleError("pi_interface_cleanup_incomplete", "Pi's terminal UI registrations couldn't be read", {
      metadata: { cause: (error as NodeJS.ErrnoException).code ?? "error" },
    });
  }
  const live: RegisteredTerminal[] = [];
  const unverified: number[] = [];
  for (const name of entries) {
    const path = join(clients, name);
    const pid = Number(name);
    if (!Number.isSafeInteger(pid) || pid <= 1 || !alive(pid)) {
      // Not a registration (such as a staging file), or its process is gone. Best effort:
      // a leftover that can't be removed doesn't stop the live terminal UIs from closing.
      await rm(path, { recursive: true, force: true }).catch(() => undefined);
      continue;
    }
    let recorded: string;
    try {
      recorded = (await readFile(path, "utf8")).trim();
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") continue; // That terminal UI exited.
      // Unreadable while its PID lives: keep it for a retry, don't signal it.
      unverified.push(pid);
      continue;
    }
    const current = recorded.length > 0 ? await lookupIdentity(pid) : undefined;
    if (current !== undefined && comparableIdentities(current, recorded)) {
      // The recorded identity decides, fresh or not: a match is this terminal UI, even
      // suspended; a mismatch is a later process reusing the PID of one that died.
      if (current === recorded) live.push({ pid, identity: recorded });
      else await rm(path, { force: true });
      continue;
    }
    // Unverifiable, fresh heartbeat or not (its PID may have been reused since): don't
    // signal what could be another process, and keep the registration so a retried stop
    // can verify it.
    unverified.push(pid);
  }
  return { live, unverified };
}

/**
 * Retire the terminal interface that a runtime which ended without stop left in a kept
 * state folder, as the Hermes adapter removes its stale interface files: remove its
 * attachment file so its launcher refuses to run, close its terminal UIs so they stop
 * writing to the folder before this runtime uses it, and remove its files.
 */
export async function retireStaleTerminal(directory: string): Promise<void> {
  const interfaces = join(directory, "interfaces");
  try {
    // A runtime killed without stop leaves its environment socket's directory behind.
    let staleSocket: unknown;
    try {
      staleSocket = (JSON.parse(await readFile(join(interfaces, "tui.json"), "utf8")) as Record<string, unknown>).env_socket;
    } catch {
      // No attachment file, or an unreadable one: nothing to remove.
    }
    await rm(join(interfaces, "tui.json"), { force: true });
    await removeSocketDirectory(staleSocket);
    await closeTerminals(join(interfaces, "tui.clients"));
    for (const name of ["terminal", "fabric-terminal.ts", "fabric-tools.ts"]) {
      await rm(join(interfaces, name), { force: true });
    }
  } catch (error) {
    throw new LifecycleError("pi_interface_cleanup_failed", "Pi's stale terminal interface files could not be removed", {
      metadata: { cause: error instanceof Error ? error.message : String(error) },
    });
  }
}

function alive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return (error as NodeJS.ErrnoException).code === "EPERM";
  }
}

/**
 * Signal each terminal UI's process group, or only the process when that fails:
 * OpenShell denies group signals (EPERM), and a terminal UI that doesn't lead its
 * own group has none under its PID (ESRCH).
 */
async function signal(terminals: readonly RegisteredTerminal[], name: NodeJS.Signals,
  options: { groupOnly?: boolean } = {}): Promise<number[]> {
  const unreadable: number[] = [];
  for (const { pid, identity } of terminals) {
    // The PID is verified before any signal. While it runs, it must still be this terminal
    // UI; if another process now holds it, the kernel reused it, which it does only once no
    // group uses it as an ID either, so this terminal UI's whole group is gone: signal
    // nothing. If no process holds it, a group signal reaches only this terminal UI's own
    // remaining group, such as its tools' processes.
    const running = alive(pid);
    if (running) {
      const current = await lookupIdentity(pid);
      if (current === undefined || !comparableIdentities(current, identity)) {
        // Can't tell whether it is still this terminal UI: don't signal, report it.
        unreadable.push(pid);
        continue;
      }
      if (current !== identity) continue;
    }
    try {
      process.kill(-pid, name);
      continue;
    } catch {
      // Not a group leader, or group signals are denied (OpenShell): signal the process.
    }
    // Never a terminal UI already seen to exit.
    if (options.groupOnly === true || !running) continue;
    try {
      process.kill(pid, name);
    } catch (error) {
      // ESRCH: it has exited. Anything else (EPERM) left a live terminal UI unsignalled.
      if ((error as NodeJS.ErrnoException).code !== "ESRCH" && alive(pid)) unreadable.push(pid);
    }
  }
  return unreadable;
}

/** Withdraws the terminal interface before the embedded session stops. */
export class PiTerminalSessionHandle implements PiSessionHandle {
  private readonly inner: PiSessionHandle;
  private readonly terminal: PiTerminal;

  constructor(inner: PiSessionHandle, terminal: PiTerminal) {
    this.inner = inner;
    this.terminal = terminal;
  }

  get relay() {
    return this.inner.relay;
  }

  get turnCount() {
    return this.inner.turnCount;
  }

  get configuration() {
    return this.inner.configuration;
  }

  prompt(text: string): Promise<PiPromptOutcome> {
    return this.inner.prompt(text);
  }

  async check(level: CheckLevel): Promise<AdapterCheckResult> {
    // As for Hermes's native interfaces, the interface must still be offered. Open
    // terminal TUIs are separate clients and don't change the outcome, but their turns
    // aren't observed, so a passing result reports activity as unknown.
    if (level !== "live" && !(await this.terminal.available())) {
      return {
        outcome: "failed",
        reason_code: "endpoint_unavailable",
        activity: "unknown",
        source: level === "active" ? "fabric.adapter.interface" : "fabric.adapter.readiness",
        observed_at: new Date().toISOString(),
      };
    }
    const result = await this.inner.check(level);
    return result.outcome === "passed" ? { ...result, activity: "unknown" } : result;
  }

  async stop(): Promise<void> {
    let failure: unknown;
    try {
      await this.terminal.withdraw();
    } catch (error) {
      failure = error instanceof LifecycleError
        ? error
        : new LifecycleError("pi_interface_cleanup_failed", "Pi's terminal interface could not be withdrawn", {
          metadata: error instanceof AggregateError
            // Every cause, each by its lifecycle code or error code where it has one.
            ? { causes: error.errors.map(describeCleanupError) }
            : { cause: describeCleanupError(error) },
        });
    }
    try {
      await this.inner.stop();
    } catch (error) {
      failure = failure === undefined
        ? error
        : new AggregateError([failure, error], "Pi terminal interface and session cleanup failed");
    }
    await removeTerminalMcpConfiguration(this.inner.configuration);
    if (failure !== undefined) throw failure;
  }
}

function describeCleanupError(error: unknown): string {
  if (error instanceof LifecycleError) return error.code;
  const code = (error as NodeJS.ErrnoException | undefined)?.code;
  if (typeof code === "string") return code;
  return error instanceof Error ? error.message : String(error);
}

/**
 * Remove mcp.json, which only running terminal UIs read and which can hold literal MCP
 * stdio env values. A kept directory gets a fresh one at the next start.
 */
async function removeTerminalMcpConfiguration(configuration: PiNativeConfiguration | undefined): Promise<void> {
  if (configuration === undefined) return;
  await rm(join(configuration.agentDir, "mcp.json"), { force: true }).catch(() => {
    process.stderr.write("Pi terminal MCP configuration cleanup failed\n");
  });
}

/**
 * Add Pi's terminal interface to a runtime, as the runtime composes other native
 * processes (Hermes's InterfaceChildren, Pi's Relay gateway). Without
 * interfaces.terminal, the SDK factory starts the runtime. With it, the native-only
 * factory does, since a runtime with the terminal interface runs no SDK session;
 * this then writes the launcher and descriptor from the runtime's configuration,
 * and withdraws them before the runtime stops.
 */
export function withTerminalInterface(
  sdk: PiSessionFactory,
  nativeOnly: PiSessionFactory = new PiNativeOnlySessionFactory(),
): PiSessionFactory {
  return new PiTerminalInterface(sdk, nativeOnly);
}

class PiTerminalInterface implements PiSessionFactory {
  private readonly sdk: PiSessionFactory;
  private readonly nativeOnly: PiSessionFactory;

  constructor(sdk: PiSessionFactory, nativeOnly: PiSessionFactory) {
    this.sdk = sdk;
    this.nativeOnly = nativeOnly;
  }

  async create(input: AdapterStartInput): Promise<PiSessionHandle> {
    // Malformed settings, and a runtime with both execution paths, fail here, before the session starts.
    const { terminal } = executionPaths(input.config);
    // An earlier runtime of the agent may have ended without stop, with or without this interface.
    if (keepsState(input)) await retireStaleTerminal(runtimeDirectory(input));
    if (!terminal) {
      return this.sdk.create(input);
    }
    let handle: PiSessionHandle;
    try {
      handle = await this.nativeOnly.create(input);
    } catch (error) {
      // A start that fails after writing Pi's files mustn't leave mcp.json, which can hold
      // literal MCP stdio env values, in the kept runtime directory.
      await rm(join(agentDirectory(runtimeDirectory(input)), "mcp.json"), { force: true }).catch(() => undefined);
      throw error;
    }
    let interfaceHandle: PiTerminal | undefined;
    try {
      if (handle.configuration === undefined) {
        throw new LifecycleError(
          "pi_terminal_unavailable",
          "The Pi session did not report the configuration its terminal UI needs",
        );
      }
      const cli = await resolvePiCli();
      try {
        interfaceHandle = await PiTerminal.prepare(handle.configuration, handle.configuration.runtimeDir,
          input.runtimeContext.runtime_id, process.execPath, cli,
          terminalEnvironment(input, handle.configuration.apiKeyEnv), handle.relay);
        await interfaceHandle.publish();
      } catch (error) {
        if (error instanceof LifecycleError) throw error;
        throw new LifecycleError("pi_terminal_unavailable", "Pi's terminal interface files could not be written", {
          metadata: { cause: error instanceof Error ? error.message : String(error) },
        });
      }
      return new PiTerminalSessionHandle(handle, interfaceHandle);
    } catch (error) {
      await interfaceHandle?.withdraw().catch(() => {
        process.stderr.write("Pi terminal interface cleanup failed after adapter startup error\n");
      });
      await handle.stop().catch(() => {
        process.stderr.write("Pi session cleanup failed after adapter startup error\n");
      });
      await handle.relay?.stop().catch(() => {
        process.stderr.write("NeMo Relay cleanup failed after adapter startup error\n");
      });
      await removeTerminalMcpConfiguration(handle.configuration);
      throw error;
    }
  }
}
