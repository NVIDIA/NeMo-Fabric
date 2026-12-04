// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Durable Pi native sessions. Fabric supplies an agent state folder and holds
// its writer lock; this module keeps Pi's native JSONL sessions inside it, maps
// native identities to session files through a private index, validates a
// selected file strictly before Pi loads it, and records turn boundaries so a
// replacement runtime can tell whether an earlier turn finished.

import { constants } from "node:fs";
import { lstat, mkdir, open, readFile, realpath, rename, rm } from "node:fs/promises";
import { basename, dirname, join, relative, sep, isAbsolute } from "node:path";
import { createHash, randomUUID } from "node:crypto";

import type { SessionEntry, SessionHeader, SessionManager } from "@earendil-works/pi-coding-agent";
import type { JsonObject } from "nemo-fabric-adapter-contract";
import { LifecycleError, type AdapterRecoveryWarning } from "nemo-fabric-adapters-common";

export const PI_ADAPTER_ID = "nvidia.fabric.pi";
/** Pi 1.0.3 session file format accepted for explicit resume. */
export const PI_SESSION_FORMAT_VERSION = 3;

const INDEX_FORMAT = "nemo-fabric.pi-session-index/v1";
const TURN_FORMAT = "nemo-fabric.pi-turn/v1";
const SESSIONS_FOLDER = "pi-sessions";
const INDEX_FILE = "session-index.json";
const TURNS_FOLDER = ".fabric-turns";
// Matches Pi's assertValidSessionId(); the identifier also names files below.
const NATIVE_ID = /^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$/u;
const SESSION_FILE = /^[A-Za-z0-9][A-Za-z0-9._-]*\.jsonl$/u;
const POSIX = process.platform !== "win32";
const MAX_INDEX_BYTES = 4 * 1024 * 1024;
const MAX_RECORD_BYTES = 64 * 1024;

const ENTRY_TYPES = new Set([
  "message",
  "thinking_level_change",
  "model_change",
  "usage",
  "compaction",
  "branch_summary",
  "custom",
  "custom_message",
  "context_edit",
  "label",
  "session_info",
]);
const MESSAGE_ROLES = new Set([
  "system",
  "user",
  "assistant",
  "toolResult",
  "custom",
  "bashExecution",
  "branchSummary",
  "compactionSummary",
]);
// After Pi's run settles, these stop reasons end the turn.
const SETTLED_STOP_REASONS = new Set(["stop", "length", "error", "aborted"]);
// From history alone, Pi may still retry an error or recover from a length stop
// by compacting and continuing, so only these prove the turn ended.
const RECOVERED_STOP_REASONS = new Set(["stop", "aborted"]);

type SessionManagerClass = typeof SessionManager;

function sessionError(code: string, message: string, metadata?: JsonObject): LifecycleError {
  return new LifecycleError(code, message, metadata === undefined ? {} : { metadata });
}

function incompatible(message: string): LifecycleError {
  return sessionError("session_incompatible", message);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function errorCode(error: unknown): string | undefined {
  return isRecord(error) && typeof error.code === "string" ? error.code : undefined;
}

function contained(root: string, candidate: string): boolean {
  const path = relative(root, candidate);
  return path !== "" && !path.startsWith(`..${sep}`) && path !== ".." && !isAbsolute(path);
}

/** Flush a file's data to stable storage. */
export async function syncFile(path: string): Promise<void> {
  const handle = await open(path, POSIX ? constants.O_RDONLY | constants.O_NOFOLLOW : "r+");
  try {
    await handle.sync();
  } finally {
    await handle.close();
  }
}

/** Flush a directory entry change, where the platform supports it. */
async function syncDirectory(path: string): Promise<void> {
  if (!POSIX) {
    return;
  }
  const handle = await open(path, constants.O_RDONLY | constants.O_DIRECTORY | constants.O_NOFOLLOW);
  try {
    await handle.sync();
  } finally {
    await handle.close();
  }
}

/** Write a private file atomically: temporary file, fsync, rename, then fsync the folder. */
async function writePrivateAtomically(path: string, contents: string): Promise<void> {
  const folder = dirname(path);
  const temporary = join(folder, `.${basename(path)}.${randomUUID()}.tmp`);
  const handle = await open(temporary, "wx", 0o600);
  try {
    await handle.writeFile(contents, "utf8");
    await handle.sync();
  } catch (error) {
    await handle.close().catch(() => undefined);
    await rm(temporary, { force: true });
    throw error;
  }
  await handle.close();
  try {
    await rename(temporary, path);
  } catch (error) {
    await rm(temporary, { force: true });
    throw error;
  }
  await syncDirectory(folder);
}

/** Read a bounded private file without following a final symbolic link. */
async function readPrivateFile(path: string, limit: number): Promise<string | undefined> {
  let handle;
  try {
    // O_NONBLOCK keeps a named pipe from waiting for a writer; the type check below rejects it.
    handle = await open(path, POSIX ? constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK : "r");
  } catch (error) {
    if (errorCode(error) === "ENOENT") {
      return undefined;
    }
    throw incompatible("Pi session state is not a readable regular file");
  }
  try {
    const info = await handle.stat();
    if (!info.isFile() || info.size > limit) {
      throw incompatible("Pi session state is not a readable regular file");
    }
    return await handle.readFile("utf8");
  } finally {
    await handle.close();
  }
}

/**
 * Create or confirm one private, non-symlinked folder.
 *
 * With `tighten` false the folder is only inspected, so validating a selected
 * conversation changes nothing on disk.
 */
async function privateFolder(path: string, create: boolean, tighten = true): Promise<void> {
  if (create) {
    let made = false;
    try {
      await mkdir(path, { mode: 0o700 });
      made = true;
    } catch (error) {
      if (errorCode(error) !== "EEXIST") {
        throw incompatible("Pi session storage could not be created");
      }
    }
    if (made) {
      await syncDirectory(dirname(path));
    }
  }
  let info;
  try {
    info = await lstat(path);
  } catch {
    throw sessionError("session_not_found", "Pi session storage was not found in the retained state");
  }
  if (info.isSymbolicLink() || !info.isDirectory()) {
    throw incompatible("Pi session storage must be a real folder");
  }
  if (tighten && POSIX && (info.mode & 0o077) !== 0) {
    const handle = await open(path, constants.O_RDONLY | constants.O_DIRECTORY | constants.O_NOFOLLOW);
    try {
      await handle.chmod(0o700);
      if (((await handle.stat()).mode & 0o077) !== 0) {
        throw incompatible("Pi session storage permissions could not be made private");
      }
    } finally {
      await handle.close();
    }
  }
}

/** Paths of the adapter-owned stores inside one Fabric agent state folder. */
export interface PiSessionStore {
  readonly stateDir: string;
  readonly sessionsDir: string;
  readonly indexPath: string;
  readonly turnsDir: string;
}

/**
 * Resolve the native stores in a Fabric-supplied state folder.
 *
 * Fabric already resolved the folder inside the caller's artifact root and holds
 * its writer lock. A new conversation creates a missing session folder; a selected
 * conversation requires it to exist. Existing folders stay unchanged until startup
 * succeeds and {@link prepareStore} runs.
 */
export async function sessionStore(stateDir: string, create: boolean): Promise<PiSessionStore> {
  if (!isAbsolute(stateDir)) {
    throw sessionError("session_storage_required", "Durable Pi sessions require an absolute state folder");
  }
  if (create) {
    // A new conversation may be the agent's first use of its state folder.
    await mkdir(stateDir, { recursive: true, mode: 0o700 }).catch(() => undefined);
  }
  let root: string;
  try {
    root = await realpath(stateDir);
  } catch {
    throw sessionError("session_storage_required", "Durable Pi sessions require retained storage");
  }
  const info = await lstat(root);
  if (!info.isDirectory()) {
    throw sessionError("session_storage_required", "Durable Pi sessions require retained storage");
  }
  const store = {
    stateDir: root,
    sessionsDir: join(root, SESSIONS_FOLDER),
    indexPath: join(root, INDEX_FILE),
    turnsDir: join(root, TURNS_FOLDER),
  };
  // Existing folders keep their modes until prepareStore, whose undo covers them.
  await privateFolder(store.sessionsDir, create, false);
  let turns;
  try {
    turns = await lstat(store.turnsDir);
  } catch (error) {
    if (errorCode(error) !== "ENOENT") throw incompatible("Pi turn records are unreadable");
  }
  if (turns !== undefined && (turns.isSymbolicLink() || !turns.isDirectory())) {
    throw incompatible("Pi turn records must be a real folder");
  }
  return store;
}

/** Undo of {@link prepareStore}, for a start that fails after preparing the store. */
export interface StorePreparation {
  restore(): Promise<void>;
}

/** Current permission bits of a path, or undefined when it does not exist. */
async function modeOf(path: string): Promise<number | undefined> {
  try {
    return (await lstat(path)).mode & 0o777;
  } catch (error) {
    if (errorCode(error) === "ENOENT") return undefined;
    throw error;
  }
}

/** Set permission bits on an existing regular file or folder without following links. */
async function setMode(path: string, mode: number, folder: boolean): Promise<void> {
  const flags = constants.O_RDONLY | constants.O_NOFOLLOW | (folder ? constants.O_DIRECTORY : 0);
  const handle = await open(path, flags);
  try {
    await handle.chmod(mode);
    if (((await handle.stat()).mode & 0o077) !== (mode & 0o077)) {
      throw incompatible("Pi session storage permissions could not be set");
    }
  } finally {
    await handle.close();
  }
}

/**
 * Make the stores private and ready for turn records once startup has succeeded.
 *
 * Folders become mode 0700 and the index and selected session file mode 0600. The
 * returned preparation restores the previous modes and removes a turn folder this
 * call created, so a start that fails later leaves retained state as it found it.
 */
export async function prepareStore(store: PiSessionStore, session: ValidatedSession): Promise<StorePreparation> {
  const turnsExisted = (await modeOf(store.turnsDir)) !== undefined;
  const previous: Array<[string, number, boolean]> = [];
  const preparation: StorePreparation = {
    async restore() {
      // Attempt every undo, then report the first failure.
      let failure: unknown;
      if (!turnsExisted) {
        try {
          await rm(store.turnsDir, { recursive: true, force: true });
          await syncDirectory(store.stateDir);
        } catch (error) {
          failure ??= error;
        }
      }
      for (const [path, mode, folder] of previous) {
        try {
          if ((await modeOf(path)) !== undefined) await setMode(path, mode, folder);
        } catch (error) {
          failure ??= error;
        }
      }
      if (failure !== undefined) throw failure;
    },
  };
  try {
    if (POSIX) {
      for (const [path, mode, folder] of [
        [store.sessionsDir, 0o700, true],
        [store.turnsDir, 0o700, true],
        [store.indexPath, 0o600, false],
        [session.file, 0o600, false],
      ] as const) {
        const before = await modeOf(path);
        if (before !== undefined && (before & 0o077) !== 0) {
          // Record first: a failed check after chmod still changed the mode.
          previous.push([path, before, folder]);
          await setMode(path, mode, folder);
        }
      }
    }
    await privateFolder(store.turnsDir, true);
  } catch (error) {
    // Undo a partial preparation so a failed start leaves the store as it was.
    try {
      await preparation.restore();
    } catch {
      // The store may keep this start's changes; report that, with the original cause.
      throw sessionError("cleanup_unconfirmed", "Pi session storage could not be restored after a failed start",
        error instanceof LifecycleError ? { start_error_code: error.code } : undefined);
    }
    throw error;
  }
  return preparation;
}

/** Read the private native-identity-to-file index. Missing means empty. */
async function readIndex(store: PiSessionStore): Promise<Map<string, string>> {
  const contents = await readPrivateFile(store.indexPath, MAX_INDEX_BYTES);
  const index = new Map<string, string>();
  if (contents === undefined) {
    return index;
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(contents);
  } catch {
    throw incompatible("Pi session index is invalid");
  }
  if (!isRecord(parsed) || parsed.format !== INDEX_FORMAT || !isRecord(parsed.sessions)) {
    throw incompatible("Pi session index is invalid");
  }
  // The adapter writes one canonical form. Anything else, including a duplicate
  // identity key that JSON.parse would silently collapse, is not trusted.
  if (contents !== `${JSON.stringify(parsed)}\n`) {
    throw incompatible("Pi session index is not in its expected form or contains a duplicate mapping");
  }
  const files = new Set<string>();
  for (const [id, file] of Object.entries(parsed.sessions)) {
    if (!NATIVE_ID.test(id) || typeof file !== "string" || !SESSION_FILE.test(file) || files.has(file)) {
      throw incompatible("Pi session index contains an invalid or duplicate mapping");
    }
    files.add(file);
    index.set(id, file);
  }
  return index;
}

function serializeIndex(index: Map<string, string>): string {
  const sessions = Object.fromEntries([...index.entries()].sort(([left], [right]) => left.localeCompare(right)));
  return `${JSON.stringify({ format: INDEX_FORMAT, sessions })}\n`;
}

async function writeIndex(store: PiSessionStore, index: Map<string, string>): Promise<void> {
  const contents = serializeIndex(index);
  // Never publish an index that readIndex would refuse, which would strand every mapping.
  if (Buffer.byteLength(contents, "utf8") > MAX_INDEX_BYTES) {
    throw incompatible("The Pi session index has no room for another conversation");
  }
  await writePrivateAtomically(store.indexPath, contents);
}

/** One structurally validated Pi session file. */
export interface ValidatedSession {
  readonly sessionId: string;
  readonly file: string;
  /** Length and SHA-256 of the file as validated, used to undo a failed startup's appends. */
  readonly original: { size: number; sha256: string };
}

function sha256(bytes: Buffer): string {
  return createHash("sha256").update(bytes).digest("hex");
}

/**
 * Validate a complete Pi JSONL session before Pi's loader can touch it.
 *
 * Pi 1.0.3 initializes a missing or empty file, skips malformed lines, and
 * repairs a missing final newline. Explicit resume rejects each of those states
 * instead, so the selected file is never rewritten by a failed resume.
 */
export function validateSessionText(text: string, expectedId: string): SessionEntry[] {
  if (text.length === 0) {
    throw incompatible("The selected Pi session file is empty");
  }
  if (!text.endsWith("\n")) {
    throw incompatible("The selected Pi session file is truncated");
  }
  const lines = text.slice(0, -1).split("\n");
  const records: Record<string, unknown>[] = [];
  for (const line of lines) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(line);
    } catch {
      throw incompatible("The selected Pi session file contains a malformed record");
    }
    if (!isRecord(parsed)) {
      throw incompatible("The selected Pi session file contains a malformed record");
    }
    records.push(parsed);
  }
  const [header, ...entries] = records;
  if (
    header === undefined ||
    header.type !== "session" ||
    typeof header.id !== "string" ||
    typeof header.timestamp !== "string" ||
    typeof header.cwd !== "string"
  ) {
    throw incompatible("The selected Pi session file has no valid session header");
  }
  if (header.version !== PI_SESSION_FORMAT_VERSION) {
    throw incompatible(`The selected Pi session uses an unsupported format; supported version: ${PI_SESSION_FORMAT_VERSION}`);
  }
  if (header.id !== expectedId) {
    throw incompatible("The selected Pi session file belongs to another native session");
  }
  const seen = new Set<string>();
  const parents = new Map<string, string | null>();
  const known = (id: unknown) => typeof id === "string" && seen.has(id);
  // Pi looks for a compaction's first kept entry only among the compaction's ancestors.
  const ancestor = (target: unknown, from: unknown): boolean => {
    let current = typeof from === "string" ? from : null;
    while (current !== null) {
      if (current === target) return true;
      current = parents.get(current) ?? null;
    }
    return false;
  };
  const replacementValid = (value: unknown) =>
    value === null || (isRecord(value) && (typeof value.content === "string" || Array.isArray(value.content)));
  for (const entry of entries) {
    const { type, id, parentId } = entry;
    if (
      typeof type !== "string" ||
      !ENTRY_TYPES.has(type) ||
      typeof id !== "string" ||
      id.length === 0 ||
      seen.has(id) ||
      typeof entry.timestamp !== "string" ||
      (parentId !== null && !known(parentId))
    ) {
      throw incompatible("The selected Pi session file contains an invalid history entry");
    }
    const message = entry.message;
    const related =
      type === "message"
        ? isRecord(message) && typeof message.role === "string" && MESSAGE_ROLES.has(message.role)
        : type === "compaction"
          ? // Pi points a compaction that keeps no earlier entry at itself.
            typeof entry.summary === "string" &&
            (entry.firstKeptEntryId === id || ancestor(entry.firstKeptEntryId, parentId))
          : type === "branch_summary"
            ? // Pi records "root" when it summarizes a branch left from before the first entry.
              typeof entry.summary === "string" && (known(entry.fromId) || entry.fromId === "root")
            : type === "context_edit"
              ? // Pi reads replacement.content when it projects the edited entry.
                known(entry.targetId) && replacementValid(entry.replacement)
              : type === "label"
                ? known(entry.targetId)
                : true;
    if (!related) {
      throw incompatible("The selected Pi session file contains an invalid history entry");
    }
    seen.add(id);
    parents.set(id, parentId as string | null);
  }
  return entries as unknown as SessionEntry[];
}

/** Resolve and strictly validate the file for a selected native identity. */
export async function selectSession(store: PiSessionStore, sessionId: string): Promise<ValidatedSession> {
  if (!NATIVE_ID.test(sessionId)) {
    throw sessionError("session_not_found", "The selected Pi session was not found in retained storage");
  }
  const file = (await readIndex(store)).get(sessionId);
  if (file === undefined) {
    throw sessionError("session_not_found", "The selected Pi session was not found in retained storage");
  }
  const path = join(store.sessionsDir, file);
  let info;
  try {
    info = await lstat(path);
  } catch {
    throw sessionError("session_not_found", "The selected Pi session file is missing");
  }
  if (info.isSymbolicLink() || !info.isFile()) {
    throw incompatible("The selected Pi session file is not a regular file");
  }
  // Defense in depth: the file-name pattern and the symlink check above already
  // keep the path inside the session folder.
  if (!contained(store.sessionsDir, await realpath(path))) {
    throw incompatible("The selected Pi session file leaves its session folder");
  }
  let bytes: Buffer;
  try {
    bytes = await readFile(path, { flag: POSIX ? constants.O_RDONLY | constants.O_NOFOLLOW : "r" });
  } catch {
    throw incompatible("The selected Pi session file is unreadable");
  }
  let text: string;
  try {
    // Keep a byte-order mark so validation rejects the header Pi itself could not parse.
    text = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes);
  } catch {
    throw incompatible("The selected Pi session file is not valid UTF-8");
  }
  validateSessionText(text, sessionId);
  return { sessionId, file: path, original: { size: bytes.length, sha256: sha256(bytes) } };
}

/**
 * Undo native writes from a startup that failed after Pi opened a session.
 *
 * Pi appends setup entries when it opens a session with no messages, and
 * extensions may append during startup. A selected file is truncated back to
 * its validated contents when Pi only appended; a conversation created by this
 * startup is removed from the index and deleted, since no reference names it.
 *
 * @returns false when the original contents could not be restored.
 */
export async function rollbackSession(
  store: PiSessionStore,
  session: ValidatedSession,
  created: boolean,
): Promise<boolean> {
  if (created) {
    const index = await readIndex(store);
    if (index.get(session.sessionId) === basename(session.file)) {
      index.delete(session.sessionId);
      await writeIndex(store, index);
    }
    await rm(session.file, { force: true });
    await syncDirectory(store.sessionsDir);
    return true;
  }
  const handle = await open(session.file, POSIX ? constants.O_RDWR | constants.O_NOFOLLOW : "r+");
  try {
    const { size } = await handle.stat();
    if (size < session.original.size) {
      return false;
    }
    const prefix = Buffer.alloc(session.original.size);
    await handle.read(prefix, 0, prefix.length, 0);
    if (sha256(prefix) !== session.original.sha256) {
      return false;
    }
    if (size > session.original.size) {
      await handle.truncate(session.original.size);
    }
    // Sync even when the size already matches: a retry may follow an unsynced truncate.
    await handle.sync();
    return true;
  } finally {
    await handle.close();
  }
}

/**
 * Create a new durable Pi conversation and publish it in the private index.
 *
 * Pi delays writing a new session file until it has a conversation message, so
 * a reference returned before the first prompt would name no file. Write Pi's
 * own header exclusively instead, make it durable, then publish the index.
 */
export async function createSession(
  store: PiSessionStore,
  workspace: string,
  sessionManager: SessionManagerClass,
): Promise<ValidatedSession> {
  const draft = sessionManager.create(workspace, store.sessionsDir);
  const header: SessionHeader | null = draft.getHeader();
  const file = draft.getSessionFile();
  if (
    header === null ||
    header.version !== PI_SESSION_FORMAT_VERSION ||
    !NATIVE_ID.test(header.id) ||
    header.id !== draft.getSessionId() ||
    file === undefined ||
    dirname(file) !== store.sessionsDir ||
    !SESSION_FILE.test(basename(file))
  ) {
    throw sessionError("session_resume_unconfirmed", "Pi did not provide a usable new session identity");
  }
  const index = await readIndex(store);
  if (index.has(header.id)) {
    throw incompatible("A new Pi session identity is already indexed");
  }
  const previous = new Map(index);
  index.set(header.id, basename(file));
  if (Buffer.byteLength(serializeIndex(index), "utf8") > MAX_INDEX_BYTES) {
    throw incompatible("The Pi session index has no room for another conversation");
  }
  const written = Buffer.from(`${JSON.stringify(header)}\n`, "utf8");
  const handle = await open(file, "wx", 0o600);
  try {
    try {
      await handle.writeFile(written);
      await handle.sync();
    } finally {
      await handle.close();
    }
    await syncDirectory(store.sessionsDir);
    await writeIndex(store, index);
  } catch (error) {
    // The file is ours alone until the index names it; leave nothing unindexed behind,
    // and restore the previous index in case the rename landed before a failed folder sync.
    try {
      await writeIndex(store, previous).catch(() => undefined);
      await rm(file, { force: true });
      await syncDirectory(store.sessionsDir);
    } catch {
      // The original failure explains the failed start; keep it.
    }
    throw error;
  }
  return { sessionId: header.id, file, original: { size: written.length, sha256: sha256(written) } };
}

/** Open a validated file with Pi, using the current workspace as its cwd. */
export function openSession(
  sessionManager: SessionManagerClass,
  store: PiSessionStore,
  selected: ValidatedSession,
  workspace: string,
): SessionManager {
  const manager = sessionManager.open(selected.file, store.sessionsDir, workspace);
  if (manager.getSessionId() !== selected.sessionId || manager.getSessionFile() !== selected.file) {
    throw sessionError("session_resume_unconfirmed", "Pi opened another native session");
  }
  return manager;
}

/** Durable boundary of one turn, written before Pi starts native work. */
export interface TurnRecord {
  format: typeof TURN_FORMAT;
  session_id: string;
  state: "running" | "complete";
  leaf_id: string | null;
  entry_count: number;
  request_id?: string;
  invocation_id?: string;
}

function turnPath(store: PiSessionStore, sessionId: string): string {
  return join(store.turnsDir, `${sessionId}.json`);
}

/** Read a turn record; `null` marks a record that exists but cannot be trusted. */
/** A turn record's optional request identifiers are copied into warnings, so they must be well-formed. */
function optionalId(value: unknown): boolean {
  return value === undefined || (typeof value === "string" && !LONE_SURROGATE.test(value));
}

const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;

async function readTurnRecord(store: PiSessionStore, sessionId: string): Promise<TurnRecord | null | undefined> {
  let contents: string | undefined;
  try {
    contents = await readPrivateFile(turnPath(store, sessionId), MAX_RECORD_BYTES);
  } catch {
    return null;
  }
  if (contents === undefined) {
    return undefined;
  }
  try {
    const parsed: unknown = JSON.parse(contents);
    if (
      isRecord(parsed) &&
      parsed.format === TURN_FORMAT &&
      parsed.session_id === sessionId &&
      (parsed.state === "running" || parsed.state === "complete") &&
      (parsed.leaf_id === null || typeof parsed.leaf_id === "string") &&
      Number.isSafeInteger(parsed.entry_count) &&
      (parsed.entry_count as number) >= 0 &&
      optionalId(parsed.request_id) &&
      optionalId(parsed.invocation_id)
    ) {
      return parsed as unknown as TurnRecord;
    }
  } catch {
    // Fall through: an unreadable record leaves completion uncertain.
  }
  return null;
}

/** Native evidence about the turn that follows a recorded history position. */
export interface TurnAnalysis {
  complete: boolean;
  pendingToolCallIds: string[];
}

/**
 * Decide from native history whether the turn after `record` finished.
 *
 * Every executed tool call must have a result. With `settled`, Pi's prompt has
 * returned, so a final assistant response with any ending stop reason, or a
 * final tool result from a batch that ended the run, completes the turn. Without
 * it (after a crash), only a final assistant response that stopped normally or
 * was aborted does: Pi may still have been retrying an error or recovering from
 * a length stop. A turn that added no messages is complete. A lost Fabric reply
 * alone therefore does not make a durably completed turn uncertain.
 */
export function analyzeTurn(
  manager: Pick<SessionManager, "getBranch" | "getEntryCount">,
  record: (Pick<TurnRecord, "leaf_id" | "entry_count"> & Partial<Pick<TurnRecord, "state">>) | undefined,
  settled = false,
): TurnAnalysis {
  const branch = manager.getBranch();
  let start = 0;
  if (record !== undefined) {
    if (manager.getEntryCount() < record.entry_count) {
      return { complete: false, pendingToolCallIds: [] };
    }
    if (record.leaf_id !== null) {
      const position = branch.findIndex((entry) => entry.id === record.leaf_id);
      if (position >= record.entry_count) {
        // A leaf past the recorded count means the record is damaged.
        return { complete: false, pendingToolCallIds: [] };
      }
      if (position >= 0) {
        start = position + 1;
      } else if (record.state === "complete") {
        // The adapter's own turn finished, and the conversation then moved to
        // another branch outside this adapter (Pi's terminal UI can navigate its
        // tree). Judge the active branch's latest turn instead.
        start = branch.length;
        for (let index = branch.length - 1; index >= 0; index -= 1) {
          const message = branch[index]?.type === "message" ? (branch[index] as { message?: unknown }).message : undefined;
          if (isRecord(message) && message.role === "user") {
            start = index;
            break;
          }
        }
      } else {
        return { complete: false, pendingToolCallIds: [] };
      }
    }
  }
  const pending = new Map<string, true>();
  let last: Record<string, unknown> | undefined;
  for (const entry of branch.slice(start)) {
    if (entry.type !== "message" || !isRecord(entry.message)) {
      continue;
    }
    const message = entry.message as Record<string, unknown>;
    if (message.role === "assistant") {
      // Pi does not execute tool calls from an aborted or failed response.
      if (message.stopReason !== "aborted" && message.stopReason !== "error" && Array.isArray(message.content)) {
        for (const block of message.content) {
          if (isRecord(block) && block.type === "toolCall" && typeof block.id === "string") {
            pending.set(block.id, true);
          }
        }
      }
      last = message;
    } else if (message.role === "toolResult") {
      if (typeof message.toolCallId === "string") {
        pending.delete(message.toolCallId);
      }
      last = message;
    } else if (message.role === "user") {
      last = message;
    }
  }
  // Warning metadata must stay well-formed text; report only identifiers that are.
  // The completion check below still counts every pending call.
  const pendingToolCallIds = [...pending.keys()].filter((id) => !LONE_SURROGATE.test(id));
  const ending = settled ? SETTLED_STOP_REASONS : RECOVERED_STOP_REASONS;
  // After a crash, a running turn with no native messages is uncertain: Pi runs
  // extension hooks before it records the prompt. A live prompt that returned is settled.
  const complete =
    last === undefined
      ? settled || record?.state !== "running"
      : pending.size === 0 &&
        ((last.role === "assistant" && typeof last.stopReason === "string" && ending.has(last.stopReason)) ||
          (settled && last.role === "toolResult"));
  return { complete, pendingToolCallIds };
}

/** Identifiers of the request whose native work a turn record covers. */
export interface TurnIdentity {
  requestId?: string;
  invocationId?: string;
}

/**
 * Track durable turn boundaries for one open native session.
 *
 * A running record is synced before Pi can do native work. After Pi returns, the
 * session file is synced before the record is marked complete. When completion
 * cannot be confirmed, ordinary requests stay blocked until the caller explicitly
 * acknowledges recovery; acknowledgment never replays the earlier request.
 */
export class PiTurnTracker {
  readonly sessionId: string;
  readonly file: string;
  readonly warnings: AdapterRecoveryWarning[];
  private readonly store: PiSessionStore;
  private readonly manager: SessionManager;
  private record?: TurnRecord;
  private recoveryRequired: boolean;

  private constructor(
    store: PiSessionStore,
    selected: ValidatedSession,
    manager: SessionManager,
    record: TurnRecord | undefined,
    warnings: AdapterRecoveryWarning[],
  ) {
    this.store = store;
    this.sessionId = selected.sessionId;
    this.file = selected.file;
    this.manager = manager;
    this.record = record;
    this.warnings = warnings;
    this.recoveryRequired = warnings.length > 0;
  }

  /** Inspect the last recorded turn of a freshly opened session. */
  static async open(store: PiSessionStore, selected: ValidatedSession, manager: SessionManager): Promise<PiTurnTracker> {
    const record = await readTurnRecord(store, selected.sessionId);
    const analysis = analyzeTurn(manager, record ?? undefined);
    const warnings: AdapterRecoveryWarning[] = [];
    if (record === null || !analysis.complete) {
      const metadata: JsonObject = {
        external_effects: "unknown",
        pending_tool_call_ids: analysis.pendingToolCallIds,
        turn_record_valid: record !== null,
      };
      if (record?.request_id !== undefined) metadata.request_id = record.request_id;
      if (record?.invocation_id !== undefined) metadata.invocation_id = record.invocation_id;
      warnings.push({
        stage: "start",
        code: "session_recovery_required",
        message:
          "Session restored. Earlier turn completion is uncertain. Inspect native and external state before explicitly continuing. No request was replayed.",
        retryable: false,
        metadata,
      });
    }
    return new PiTurnTracker(store, selected, manager, record ?? undefined, warnings);
  }

  get recoveryPending(): boolean {
    return this.recoveryRequired;
  }

  /** Confirm Pi still writes the selected native session. */
  confirmIdentity(sessionId: string): void {
    if (
      sessionId !== this.sessionId ||
      this.manager.getSessionId() !== this.sessionId ||
      this.manager.getSessionFile() !== this.file
    ) {
      throw sessionError("session_identity_changed", "Pi no longer confirms the selected native session");
    }
  }

  /**
   * Durably record a new turn before native work starts.
   *
   * @returns false when an uncertain earlier turn still needs acknowledgment.
   */
  async begin(identity: TurnIdentity, acknowledgeRecovery: boolean): Promise<boolean> {
    if (this.recoveryRequired && !acknowledgeRecovery) {
      return false;
    }
    // Read the position first, so it names only history the sync below covers.
    const leafId = this.manager.getLeafId();
    const entryCount = this.manager.getEntryCount();
    await this.sync();
    const record: TurnRecord = {
      format: TURN_FORMAT,
      session_id: this.sessionId,
      state: "running",
      leaf_id: leafId,
      entry_count: entryCount,
      ...(identity.requestId === undefined ? {} : { request_id: identity.requestId }),
      ...(identity.invocationId === undefined ? {} : { invocation_id: identity.invocationId }),
    };
    await writePrivateAtomically(turnPath(this.store, this.sessionId), `${JSON.stringify(record)}\n`);
    this.record = record;
    this.recoveryRequired = false;
    return true;
  }

  /** Mark the current turn uncertain after Pi failed without confirmed completion. */
  markUncertain(): void {
    this.recoveryRequired = true;
  }

  /**
   * Confirm and persist completion of the current turn.
   *
   * @returns false, leaving the running record and the recovery gate in place,
   *   when native history does not show a terminal response or completion
   *   cannot be made durable.
   */
  async finish(): Promise<boolean> {
    const record = this.record;
    // Closed until completion is durable, so a failed sync or write keeps the gate.
    this.recoveryRequired = true;
    if (record === undefined || record.state !== "running") {
      return false;
    }
    // Record the position the analysis covered; later entries stay after it for a reopen.
    const leafId = this.manager.getLeafId();
    const entryCount = this.manager.getEntryCount();
    if (!analyzeTurn(this.manager, record, true).complete) {
      return false;
    }
    const complete: TurnRecord = { ...record, state: "complete", leaf_id: leafId, entry_count: entryCount };
    try {
      await this.sync();
      await writePrivateAtomically(turnPath(this.store, this.sessionId), `${JSON.stringify(complete)}\n`);
    } catch {
      // The caller gets a recovery result and the runtime stays usable for an acknowledged request.
      return false;
    }
    this.record = complete;
    this.recoveryRequired = false;
    return true;
  }

  /** Flush Pi's appended native history. */
  async sync(): Promise<void> {
    await syncFile(this.file);
  }
}
