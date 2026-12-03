// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Relay configuration owned by the Pi adapter. The Fabric runtime supplies a
// JSON plugin document; this module validates its observability boundary,
// normalizes local artifact paths, and writes the explicit TOML files consumed
// by the Relay gateway.

import type { Dirent } from "node:fs";
import { mkdir, readFile, readdir, realpath, stat, writeFile } from "node:fs/promises";
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";

import type { AdapterStartInput } from "nemo-fabric-adapters-common";

export type RelayPluginConfig = Record<string, unknown>;

export interface RelayConfigPaths {
  configPath: string;
  pluginConfigPath: string;
}

export type RelayArtifact =
  | { kind: "atof" | "atif"; path: string }
  | { kind: "otlp"; path: string; format: "json_lines" | "proto" };

export interface RelayAtifMatcher {
  directory: string;
  local: boolean;
  pattern: RegExp;
  recursive: boolean;
  template: string;
}

type ReadDirectory = (directory: string, options: { withFileTypes: true }) => Promise<Dirent[]>;

const OTEL_ENDPOINT_TYPES = new Set(["full", "gen_ai", "openinference"]);
const TOML_INTEGER_MIN = -(1n << 63n);
const TOML_INTEGER_MAX = (1n << 63n) - 1n;
const LEGACY_FLAT_OTEL_FIELDS = new Set([
  "attribute_mappings",
  "capture_content",
  "endpoint",
  "header_env",
  "headers",
  "instrumentation_scope",
  "mark_exclude_names",
  "mark_projection",
  "resource_attributes",
  "semantic_selector",
  "service_name",
  "service_namespace",
  "service_version",
  "timeout_millis",
  "transport",
]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function components(pluginConfig: RelayPluginConfig): unknown[] {
  const value = pluginConfig.components;
  if (value === undefined || value === null) {
    return [];
  }
  if (!Array.isArray(value)) {
    throw new Error("NeMo Relay plugin components must be a list");
  }
  return value;
}

/** The names of the enabled ATOF stream sinks in a Relay plugin configuration. */
export function atofStreamSinkNames(pluginConfig: RelayPluginConfig): string[] {
  const names: string[] = [];
  for (const component of components(pluginConfig)) {
    if (!isRecord(component) || component.kind !== "observability" || component.enabled === false) continue;
    const atof = isRecord(component.config) ? component.config.atof : undefined;
    if (!isRecord(atof) || atof.enabled !== true || !Array.isArray(atof.sinks)) continue;
    for (const sink of atof.sinks) {
      if (isRecord(sink) && sink.type === "stream" && typeof sink.name === "string") names.push(sink.name);
    }
  }
  return names;
}

function relayModelName(input: AdapterStartInput): string {
  const models = input.config.models ?? {};
  const entries = Object.values(models);
  const selected = models.default ?? (entries.length === 1 ? entries[0] : undefined);
  return selected?.model || "unknown";
}

export function hasRelayAtifOverrides(pluginConfig: RelayPluginConfig): boolean {
  return components(pluginConfig).some((component) => {
    if (!isRecord(component) || component.kind !== "observability" || component.enabled === false) {
      return false;
    }
    const config = component.config;
    const atif = isRecord(config) ? config.atif : undefined;
    return (
      isRecord(atif) &&
      atif.enabled === true &&
      (typeof atif.include_observed_events === "boolean" || typeof atif.include_llm_requests === "boolean")
    );
  });
}

export function validateRelayObservability(pluginConfig: RelayPluginConfig): void {
  for (const component of components(pluginConfig)) {
    if (!isRecord(component) || component.enabled === false) {
      continue;
    }
    const kind = component.kind;
    if (kind !== "observability") {
      continue;
    }
    const config = component.config;
    if (!isRecord(config)) {
      throw new Error("NeMo Relay observability component config must be an object");
    }
    if ("version" in config && config.version !== 4) {
      throw new Error(
        `unsupported NeMo Relay observability config version ${JSON.stringify(config.version)}; expected version 4`,
      );
    }
    if ("openinference" in config) {
      throw new Error(
        "NeMo Relay observability config version 3 removed the standalone openinference section; " +
          "use an opentelemetry endpoint with type 'openinference'",
      );
    }
    if (!("opentelemetry" in config)) {
      continue;
    }
    const opentelemetry = config.opentelemetry;
    if (!isRecord(opentelemetry)) {
      throw new Error("NeMo Relay opentelemetry config must be an object");
    }
    const legacyFields = Object.keys(opentelemetry)
      .filter((field) => LEGACY_FLAT_OTEL_FIELDS.has(field))
      .sort();
    if (legacyFields.length > 0) {
      throw new Error(
        "NeMo Relay observability config version 4 requires exporter fields inside " +
          `opentelemetry.endpoints: ${legacyFields.join(", ")}`,
      );
    }
    const enabled = opentelemetry.enabled ?? false;
    if (typeof enabled !== "boolean") {
      throw new Error("NeMo Relay opentelemetry.enabled must be a boolean");
    }
    const endpoints = opentelemetry.endpoints;
    if (endpoints !== undefined && !Array.isArray(endpoints)) {
      throw new Error("NeMo Relay opentelemetry.endpoints must be a list");
    }
    const fileSinks = opentelemetry.file_sinks;
    if (fileSinks !== undefined && !Array.isArray(fileSinks)) {
      throw new Error("NeMo Relay opentelemetry.file_sinks must be a list");
    }
    if (enabled && !endpoints?.length && !fileSinks?.length) {
      throw new Error("enabled NeMo Relay OpenTelemetry requires at least one endpoint or file sink");
    }
    for (const [index, endpoint] of (endpoints ?? []).entries()) {
      if (!isRecord(endpoint)) {
        throw new Error(`NeMo Relay OpenTelemetry endpoint must be an object for opentelemetry.endpoints[${index}]`);
      }
      if (typeof endpoint.type !== "string" || !OTEL_ENDPOINT_TYPES.has(endpoint.type)) {
        throw new Error(
          "NeMo Relay OpenTelemetry endpoint type must be one of 'full', 'gen_ai', or " +
            `'openinference' for opentelemetry.endpoints[${index}].type`,
        );
      }
      if (typeof endpoint.endpoint !== "string" || endpoint.endpoint.trim().length === 0) {
        throw new Error(
          `NeMo Relay OpenTelemetry endpoint must be a non-empty string for opentelemetry.endpoints[${index}]`,
        );
      }
    }
  }
}

function validateUniqueRelayComponentKinds(pluginConfig: RelayPluginConfig): void {
  const seenKinds = new Set<string>();
  for (const component of components(pluginConfig)) {
    if (!isRecord(component)) {
      continue;
    }
    const kind = component.kind;
    if (typeof kind !== "string") {
      continue;
    }
    if (seenKinds.has(kind)) {
      throw new Error(`duplicate NeMo Relay plugin component kind ${pythonStringRepr(kind)}`);
    }
    seenKinds.add(kind);
  }
}

function pythonStringRepr(value: string): string {
  const quote = value.includes("'") && !value.includes('"') ? '"' : "'";
  let escaped = "";
  for (const character of value) {
    const codePoint = character.codePointAt(0);
    if (character === "\\") {
      escaped += "\\\\";
    } else if (character === "\t") {
      escaped += "\\t";
    } else if (character === "\n") {
      escaped += "\\n";
    } else if (character === "\r") {
      escaped += "\\r";
    } else if (character === quote) {
      escaped += `\\${character}`;
    } else if (codePoint !== undefined && (codePoint < 0x20 || (codePoint >= 0x7f && codePoint <= 0x9f))) {
      escaped += `\\x${codePoint.toString(16).padStart(2, "0")}`;
    } else {
      escaped += character;
    }
  }
  return `${quote}${escaped}${quote}`;
}

function normalizeRelayOutputDirectory(
  config: Record<string, unknown>,
  section: string,
  base: string,
  runtimeId: string,
): string {
  // Relay sees only the rewritten path, so reject an invalid directory here
  // instead of replacing it with the default.
  const configured = config.output_directory ?? join("artifacts", "relay");
  if (typeof configured !== "string" || configured.trim().length === 0) {
    throw new Error(`NeMo Relay ${section}.output_directory must be a non-empty string`);
  }
  const outputDirectory = join(resolve(base, configured), runtimeId);
  config.output_directory = outputDirectory;
  return outputDirectory;
}

export async function normalizeRelayOutputDirs(
  pluginConfig: RelayPluginConfig,
  input: AdapterStartInput,
): Promise<void> {
  validateRelayObservability(pluginConfig);
  const base = resolve(input.baseDir);
  const runtimeId = input.runtimeContext.runtime_id;

  for (const component of components(pluginConfig)) {
    if (
      !isRecord(component) ||
      component.kind !== "observability" ||
      component.enabled === false ||
      !isRecord(component.config)
    ) {
      continue;
    }
    const config = component.config;
    const atof = config.atof;
    if (isRecord(atof) && atof.enabled === true && Array.isArray(atof.sinks)) {
      for (const [index, sink] of atof.sinks.entries()) {
        if (!isRecord(sink) || sink.type !== "file") {
          continue;
        }
        await mkdir(normalizeRelayOutputDirectory(sink, `atof.sinks[${index}]`, base, runtimeId), { recursive: true });
        sink.filename ??= "events.atof.jsonl";
        sink.mode ??= "overwrite";
      }
    }

    const opentelemetry = config.opentelemetry;
    if (isRecord(opentelemetry) && Array.isArray(opentelemetry.file_sinks)) {
      // Relay validates file sinks even in a disabled section and creates the directory
      // when it opens a sink. A runtime may reopen Relay, so sinks append to keep its
      // earlier spans.
      for (const [index, sink] of opentelemetry.file_sinks.entries()) {
        if (isRecord(sink)) {
          normalizeRelayOutputDirectory(sink, `opentelemetry.file_sinks[${index}]`, base, runtimeId);
          sink.mode ??= "append";
        }
      }
    }

    const atif = config.atif;
    if (!isRecord(atif) || atif.enabled !== true) {
      continue;
    }
    await mkdir(normalizeRelayOutputDirectory(atif, "atif", base, runtimeId), { recursive: true });
    atif.filename_template ??= "trajectory-{session_id}.atif.json";
    atif.agent_name ??= input.agentName;
    atif.model_name ??= relayModelName(input);
  }
}

export async function readRelayPluginConfig(): Promise<RelayPluginConfig> {
  const configPath = process.env.FABRIC_RELAY_CONFIG_PATH;
  if (!configPath) {
    throw new Error("FABRIC_RELAY_CONFIG_PATH is required when Relay is enabled");
  }
  const wrapper: unknown = JSON.parse(await readFile(configPath, "utf8"), (_key: string, value: unknown) => {
    if (typeof value === "number" && Number.isInteger(value) && !Number.isSafeInteger(value)) {
      throw new Error(
        "NeMo Fabric Relay runtime configuration contains an integer outside JavaScript's safe integer range",
      );
    }
    return value;
  });
  if (!isRecord(wrapper)) {
    throw new Error("NeMo Fabric Relay runtime configuration must be an object");
  }
  const relay = wrapper.relay;
  if (relay !== undefined && !isRecord(relay)) {
    throw new Error("NeMo Fabric Relay runtime configuration must contain a relay object");
  }
  const raw = isRecord(relay) ? relay.config : undefined;
  if (raw !== undefined && raw !== null && !isRecord(raw)) {
    throw new Error("NeMo Fabric Relay plugin configuration must be an object");
  }
  let pluginConfig: RelayPluginConfig = raw ?? {};
  if (!("components" in pluginConfig)) {
    pluginConfig = {
      version: 1,
      components:
        Object.keys(pluginConfig).length === 0 ? [] : [{ kind: "observability", enabled: true, config: pluginConfig }],
    };
  }
  pluginConfig.version ??= 1;
  pluginConfig.components ??= [];
  return pluginConfig;
}

function tomlKey(value: string): string {
  return /^[A-Za-z0-9_-]+$/.test(value) ? value : JSON.stringify(value);
}

function tomlPath(parts: string[]): string {
  return parts.map(tomlKey).join(".");
}

function tomlScalar(value: unknown): string {
  if (typeof value === "string") {
    return JSON.stringify(value);
  }
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  if (typeof value === "number" && Number.isFinite(value)) {
    if (Object.is(value, -0)) {
      return "-0.0";
    }
    if (Number.isInteger(value)) {
      const integer = BigInt(value);
      if (integer < TOML_INTEGER_MIN || integer > TOML_INTEGER_MAX) {
        throw new Error("NeMo Relay configuration contains an integer outside TOML's signed 64-bit range");
      }
      return integer.toString();
    }
    return String(value);
  }
  if (Array.isArray(value) && value.every((item) => !isRecord(item))) {
    return `[${value.map(tomlScalar).join(", ")}]`;
  }
  throw new Error("NeMo Relay configuration contains a value unsupported by the local TOML encoder");
}

function isScalar(value: unknown): boolean {
  return (
    typeof value === "string" ||
    typeof value === "boolean" ||
    (typeof value === "number" && Number.isFinite(value)) ||
    (Array.isArray(value) && (value.length === 0 || value.every((item) => !isRecord(item))))
  );
}

function emitTomlTable(lines: string[], value: Record<string, unknown>, path: string[]): void {
  for (const [key, item] of Object.entries(value)) {
    if (isScalar(item)) {
      lines.push(`${tomlKey(key)} = ${tomlScalar(item)}`);
    }
  }
  for (const [key, item] of Object.entries(value)) {
    if (item === null || item === undefined) {
      throw new Error("NeMo Relay configuration contains a value unsupported by the local TOML encoder");
    }
    if (isScalar(item)) {
      continue;
    }
    if (isRecord(item)) {
      lines.push("", `[${tomlPath([...path, key])}]`);
      emitTomlTable(lines, item, [...path, key]);
      continue;
    }
    if (Array.isArray(item) && item.length > 0 && item.every(isRecord)) {
      for (const entry of item) {
        lines.push("", `[[${tomlPath([...path, key])}]]`);
        emitTomlTable(lines, entry, [...path, key]);
      }
      continue;
    }
    throw new Error("NeMo Relay configuration contains a value unsupported by the local TOML encoder");
  }
}

export function encodeToml(value: Record<string, unknown>): string {
  const lines: string[] = [];
  emitTomlTable(lines, value, []);
  return `${lines
    .join("\n")
    .replace(/^\n+/, "")
    .replace(/\n{3,}/g, "\n\n")}\n`;
}

export async function writeRelayConfigs(
  pluginConfig: RelayPluginConfig,
  gatewayConfig: Record<string, unknown> = {},
): Promise<RelayConfigPaths> {
  const runtimeConfigPath = process.env.FABRIC_RELAY_CONFIG_PATH;
  if (!runtimeConfigPath) {
    throw new Error("FABRIC_RELAY_CONFIG_PATH is required when Relay is enabled");
  }
  const enabledPluginConfig = {
    ...pluginConfig,
    components: components(pluginConfig).filter(
      (component) => !isRecord(component) || component.enabled !== false,
    ),
  };
  validateRelayObservability(enabledPluginConfig);
  validateUniqueRelayComponentKinds(enabledPluginConfig);
  const configDir = join(dirname(runtimeConfigPath), "relay-config");
  const configPath = join(configDir, "config.toml");
  const pluginConfigPath = join(configDir, "plugins.toml");
  await mkdir(configDir, { recursive: true });
  await Promise.all([
    writeFile(configPath, encodeToml(gatewayConfig), "utf8"),
    writeFile(pluginConfigPath, encodeToml(enabledPluginConfig), "utf8"),
  ]);
  return { configPath, pluginConfigPath };
}

async function artifactDirectory(value: unknown): Promise<string | undefined> {
  if (typeof value !== "string" || value.length === 0) {
    return undefined;
  }
  try {
    const directory = await realpath(value);
    return (await stat(directory)).isDirectory() ? directory : undefined;
  } catch {
    return undefined;
  }
}

async function artifactFile(path: string, directory: string): Promise<string | undefined> {
  try {
    const candidate = await realpath(path);
    const pathFromDirectory = relative(directory, candidate);
    if (
      pathFromDirectory !== ".." &&
      !pathFromDirectory.startsWith(`..${sep}`) &&
      !isAbsolute(pathFromDirectory) &&
      (await stat(candidate)).isFile()
    ) {
      return candidate;
    }
  } catch {
    // Missing or malformed artifact paths are not invocation failures.
  }
  return undefined;
}

async function existingLocalFile(directory: string, filename: unknown): Promise<string | undefined> {
  if (typeof filename !== "string" || filename.length === 0 || basename(filename) !== filename) {
    return undefined;
  }
  return artifactFile(join(directory, filename), directory);
}

async function directoryEntries(directory: string): Promise<string[]> {
  try {
    return await readdir(directory);
  } catch {
    return [];
  }
}

function escapePattern(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function placeholderPattern(placeholder: string): { pattern: string; recursive: boolean } {
  const expression = placeholder.slice(1, -1);
  const fallbackIndex = expression.indexOf(":-");
  if (fallbackIndex < 0) {
    return { pattern: "[^/]+", recursive: false };
  }
  const fallback = expression.slice(fallbackIndex + 2).replaceAll("\\", "/");
  const recursive = fallback.includes("/");
  return {
    pattern: recursive ? `(?:[^/]+|${escapePattern(fallback)})` : "[^/]+",
    recursive,
  };
}

function templatePattern(template: string): { pattern: RegExp; recursive: boolean } {
  const normalized = template.replaceAll("\\", "/");
  const parts = normalized.split(/(\{[^{}]+\})/u);
  let recursive = normalized.includes("/");
  const pattern = parts
    .map((part) => {
      if (!/^\{[^{}]+\}$/u.test(part)) {
        return escapePattern(part);
      }
      const placeholder = placeholderPattern(part);
      recursive ||= placeholder.recursive;
      return placeholder.pattern;
    })
    .join("");
  return { pattern: new RegExp(`^${pattern}$`, "u"), recursive };
}

export function matchesRelayAtifPath(matcher: RelayAtifMatcher, path: string): boolean {
  const name = relative(matcher.directory, path).split(sep).join("/");
  return name !== ".." && !name.startsWith("../") && !isAbsolute(name) && matcher.pattern.test(name);
}

export async function prepareRelayAtifMatchers(pluginConfig: RelayPluginConfig): Promise<RelayAtifMatcher[]> {
  const matchers: RelayAtifMatcher[] = [];
  for (const component of components(pluginConfig)) {
    if (
      !isRecord(component) ||
      component.kind !== "observability" ||
      component.enabled === false ||
      !isRecord(component.config)
    ) {
      continue;
    }
    const atif = component.config.atif;
    if (!isRecord(atif) || atif.enabled !== true) {
      continue;
    }
    const template = atif.filename_template;
    if (typeof template !== "string" || template.length === 0) {
      continue;
    }
    const directory = await artifactDirectory(atif.output_directory);
    if (directory === undefined) {
      throw new Error("NeMo Relay ATIF output directory could not be prepared");
    }
    const { pattern, recursive } = templatePattern(template);
    matchers.push({
      directory,
      local: !Array.isArray(atif.storage) || atif.storage.length === 0,
      pattern,
      recursive,
      template,
    });
  }
  return matchers;
}

async function matchingAtifFiles(
  matcher: RelayAtifMatcher,
  strict = false,
  readDirectory: ReadDirectory = readdir,
): Promise<string[]> {
  const files: string[] = [];
  const visit = async (directory: string, root: boolean): Promise<void> => {
    let entries;
    try {
      entries = await readDirectory(directory, { withFileTypes: true });
    } catch (error) {
      if (strict && root) {
        throw error;
      }
      return;
    }
    for (const entry of entries) {
      const path = join(directory, entry.name);
      if (entry.isDirectory()) {
        if (matcher.recursive) {
          await visit(path, false);
        }
        continue;
      }
      if (matchesRelayAtifPath(matcher, path)) {
        const artifact = await artifactFile(path, matcher.directory);
        if (artifact !== undefined) {
          files.push(artifact);
        }
      }
    }
  };
  await visit(matcher.directory, true);
  return files;
}

export async function collectAtifArtifacts(
  matchers: RelayAtifMatcher[],
  options: { localOnly?: boolean; readDirectory?: ReadDirectory; strict?: boolean } = {},
): Promise<RelayArtifact[]> {
  const artifacts: RelayArtifact[] = [];
  for (const matcher of matchers) {
    if (options.localOnly === true && !matcher.local) {
      continue;
    }
    for (const path of await matchingAtifFiles(matcher, options.strict, options.readDirectory)) {
      artifacts.push({ kind: "atif", path });
    }
  }
  return artifacts.sort((left, right) => left.path.localeCompare(right.path));
}

async function relaySinkFiles(
  sink: Record<string, unknown>,
  isDefaultName: (entry: string) => boolean,
): Promise<string[]> {
  const directory = await artifactDirectory(sink.output_directory);
  if (directory === undefined) {
    return [];
  }
  const filenames =
    sink.filename === undefined ? (await directoryEntries(directory)).filter(isDefaultName) : [sink.filename];
  const paths: string[] = [];
  for (const filename of filenames) {
    const path = await existingLocalFile(directory, filename);
    if (path !== undefined) {
      paths.push(path);
    }
  }
  return paths;
}

export async function collectRelayArtifacts(
  pluginConfig: RelayPluginConfig,
  atifMatchers?: RelayAtifMatcher[],
): Promise<RelayArtifact[]> {
  const artifacts: RelayArtifact[] = [];
  for (const component of components(pluginConfig)) {
    if (
      !isRecord(component) ||
      component.kind !== "observability" ||
      component.enabled === false ||
      !isRecord(component.config)
    ) {
      continue;
    }
    const atof = component.config.atof;
    if (isRecord(atof) && atof.enabled === true && Array.isArray(atof.sinks)) {
      for (const sink of atof.sinks) {
        if (!isRecord(sink) || sink.type !== "file") {
          continue;
        }
        for (const path of await relaySinkFiles(sink, (entry) => entry.endsWith(".jsonl"))) {
          artifacts.push({ kind: "atof", path });
        }
      }
    }
    const opentelemetry = component.config.opentelemetry;
    if (isRecord(opentelemetry) && opentelemetry.enabled === true && Array.isArray(opentelemetry.file_sinks)) {
      for (const sink of opentelemetry.file_sinks) {
        if (!isRecord(sink)) {
          continue;
        }
        // Relay's defaults: JSON lines in nemo-relay-otlp-<timestamp> files.
        const format = sink.format === "proto" ? "proto" : "json_lines";
        const extension = format === "proto" ? ".otlp.pb" : ".jsonl";
        const isDefaultName = (entry: string) => entry.startsWith("nemo-relay-otlp-") && entry.endsWith(extension);
        for (const path of await relaySinkFiles(sink, isDefaultName)) {
          artifacts.push({ kind: "otlp", path, format });
        }
      }
    }
  }
  const matchers = atifMatchers ?? (await prepareRelayAtifMatchers(pluginConfig).catch(() => []));
  artifacts.push(...(await collectAtifArtifacts(matchers)));
  return artifacts.sort((left, right) => left.path.localeCompare(right.path));
}
