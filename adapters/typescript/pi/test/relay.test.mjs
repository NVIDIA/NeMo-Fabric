// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { mkdir, mkdtemp, readFile, readdir, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import {
  collectAtifArtifacts,
  collectRelayArtifacts,
  encodeToml,
  readRelayPluginConfig,
  normalizeRelayOutputDirs,
  prepareRelayAtifMatchers,
  validateRelayObservability,
  writeRelayConfigs,
} from "../dist/relay-config.js";
import {
  relayCliContract,
  startRelayGateway,
  stopRelayGateway,
  waitForRelayGateway,
} from "../dist/relay-gateway.js";
import { PiRelayFactory, resolveRelayExtensionPath } from "../dist/relay.js";

function startInput(baseDir, options = {}) {
  return {
    agentName: "pi-relay-test",
    baseDir,
    config: {
      harness: {
        settings: {
          ...(options.extensionPath === undefined ? {} : { relay_extension_path: options.extensionPath }),
        },
      },
      models: options.models ?? {
        default: {
          api_key_env: "TEST_API_KEY",
          model: "gpt-4.1-mini",
          provider: "openai",
        },
      },
    },
    runtimeContext: {
      artifacts: {},
      environment: {
        control_location: "external_control",
        environment_id: "environment-1",
        ownership: "caller_owned",
        provider: "local",
        workspace: options.workspace ?? baseDir,
      },
      invocation_id: "start",
      request_id: "request-start",
      runtime_id: "runtime-1",
      ...(options.relay === false ? {} : { telemetry: { relay_enabled: true } }),
    },
  };
}

async function loadRelayPluginConfig(input) {
  const config = await readRelayPluginConfig();
  await normalizeRelayOutputDirs(config, input);
  return config;
}

function observability(config) {
  return {
    version: 1,
    components: [
      {
        kind: "observability",
        enabled: true,
        config: { version: 4, ...config },
      },
    ],
  };
}

class MockChild extends EventEmitter {
  exitCode = null;
  signalCode = null;
  signals = [];

  kill(signal) {
    this.signals.push(signal);
    return true;
  }
}

test("accepts only stable NeMo Relay 0.9 through 0.11 CLI versions", async () => {
  for (const version of ["0.9.0", "0.9.4", "0.10.0", "0.11.0", "0.11.7", "0.11.0+build.4"]) {
    const contract = await relayCliContract("nemo-relay", async () => ({
      stdout: `nemo-relay ${version}\n`,
      exitCode: 0,
    }));
    const [, minor, patch] = version.split("+")[0].split(".").map(Number);
    assert.deepEqual(contract.version, [0, minor, patch]);
  }
  for (const version of ["0.8.9", "0.9.0-alpha.1", "0.10.0-rc.1", "0.12.0", "1.0.0", "0.11.0-rc.3"]) {
    await assert.rejects(
      relayCliContract("nemo-relay", async () => ({
        stdout: `nemo-relay ${version}\n`,
        exitCode: 0,
      })),
      />=0\.9\.0,<0\.12\.0/,
    );
  }
  await assert.rejects(
    relayCliContract("nemo-relay", async () => ({
      stdout: "unknown\n",
      exitCode: 0,
    })),
    /version could not be determined/,
  );
});

test("normalizes a core-authored Relay plugin document without mutating a stream sink", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-relay-config-")));
  const previousConfigPath = process.env.FABRIC_RELAY_CONFIG_PATH;
  try {
    const runtimeConfigPath = join(root, "relay-config.json");
    const corePluginConfig = JSON.parse(
      await readFile(new URL("../../../../tests/fixtures/pi-relay-core-plugin.json", import.meta.url), "utf8"),
    );
    const streamSink = structuredClone(corePluginConfig.components[0].config.atof.sinks[1]);
    await writeFile(
      runtimeConfigPath,
      JSON.stringify({
        relay: {
          config: corePluginConfig,
        },
      }),
      "utf8",
    );
    process.env.FABRIC_RELAY_CONFIG_PATH = runtimeConfigPath;

    const pluginConfig = await loadRelayPluginConfig(startInput(root));
    const config = pluginConfig.components[0].config;
    assert.deepEqual(config.atof.sinks[1], streamSink);
    assert.equal(config.atof.sinks[0].output_directory, join(root, "relay-atof", "runtime-1"));
    assert.deepEqual(await readdir(join(root, "relay-atof")), ["runtime-1"]);
    assert.deepEqual(await readdir(join(root, "artifacts", "relay")), ["runtime-1"]);
    assert.equal(config.atof.sinks[0].filename, "events.atof.jsonl");
    assert.equal(config.atif.output_directory, join(root, "artifacts", "relay", "runtime-1"));
    assert.equal(config.opentelemetry.file_sinks[0].output_directory, join(root, "relay-otlp", "runtime-1"));
    assert.deepEqual(
      config.opentelemetry.file_sinks.map((sink) => sink.mode),
      ["append", "overwrite"],
    );
    assert.equal(config.atif.filename_template, "nemo-relay-atif-{session_id}.json");
    assert.equal(config.atif.agent_name, "NeMo Relay");
    assert.equal(config.atif.model_name, "gpt-4.1-mini");

    const paths = await writeRelayConfigs(pluginConfig);
    assert.equal(paths.configPath, join(root, "relay-config", "config.toml"));
    assert.equal(paths.pluginConfigPath, join(root, "relay-config", "plugins.toml"));
    const toml = await readFile(paths.pluginConfigPath, "utf8");
    assert.match(toml, /\[\[components\.config\.atof\.sinks\]\]\ntype = "stream"/);
    assert.match(toml, /\[components\.config\.atof\.sinks\.header_env\]\nauthorization = "RELAY_AUTHORIZATION"/);
    assert.equal(await readFile(paths.configPath, "utf8"), "\n");
  } finally {
    if (previousConfigPath === undefined) {
      delete process.env.FABRIC_RELAY_CONFIG_PATH;
    } else {
      process.env.FABRIC_RELAY_CONFIG_PATH = previousConfigPath;
    }
    await rm(root, { recursive: true, force: true });
  }
});

test("defaults an omitted ATIF model name consistently with Python adapters", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-relay-model-name-")));
  try {
    const cases = [
      {
        models: {
          default: { provider: "openai", model: "gpt-4.1-mini", api_key_env: "TEST_API_KEY" },
        },
        expected: "gpt-4.1-mini",
      },
      {
        models: {
          review: { provider: "openai", model: "openai/gpt-5-codex", api_key_env: "TEST_API_KEY" },
        },
        expected: "openai/gpt-5-codex",
      },
      {
        models: {
          review: { provider: "openai", model: "review-model", api_key_env: "TEST_API_KEY" },
          writer: { provider: "openai", model: "writer-model", api_key_env: "TEST_API_KEY" },
        },
        expected: "unknown",
      },
      {
        models: {
          default: { provider: "openai", model: "gpt-4.1-mini", api_key_env: "TEST_API_KEY" },
        },
        configured: "trajectory-model",
        expected: "trajectory-model",
      },
    ];
    for (const { models, configured, expected } of cases) {
      const pluginConfig = observability({
        atif: { enabled: true, ...(configured === undefined ? {} : { model_name: configured }) },
      });
      await normalizeRelayOutputDirs(pluginConfig, startInput(root, { models }));
      assert.equal(pluginConfig.components[0].config.atif.model_name, expected);
    }
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test("rejects unsafe integers while loading Relay plugin configuration", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-relay-unsafe-integer-")));
  const previousConfigPath = process.env.FABRIC_RELAY_CONFIG_PATH;
  try {
    const runtimeConfigPath = join(root, "relay-config.json");
    await writeFile(
      runtimeConfigPath,
      '{"relay":{"config":{"version":1,"policy":{"sequence":9007199254740993},"components":[]}}}',
      "utf8",
    );
    process.env.FABRIC_RELAY_CONFIG_PATH = runtimeConfigPath;

    await assert.rejects(
      loadRelayPluginConfig(startInput(root)),
      /integer outside JavaScript's safe integer range/,
    );
  } finally {
    if (previousConfigPath === undefined) {
      delete process.env.FABRIC_RELAY_CONFIG_PATH;
    } else {
      process.env.FABRIC_RELAY_CONFIG_PATH = previousConfigPath;
    }
    await rm(root, { recursive: true, force: true });
  }
});

test("encodes ATOF, ATIF, OTEL, and OpenInference Relay plugin snapshots", () => {
  const snapshots = [
    [
      {
        atof: {
          enabled: true,
          sinks: [
            {
              type: "file",
              output_directory: "/tmp/atof",
              filename: "events.atof.jsonl",
            },
          ],
        },
      },
      `version = 1

[[components]]
kind = "observability"
enabled = true

[components.config]
version = 4

[components.config.atof]
enabled = true

[[components.config.atof.sinks]]
type = "file"
output_directory = "/tmp/atof"
filename = "events.atof.jsonl"
`,
    ],
    [
      {
        atif: {
          enabled: true,
          output_directory: "/tmp/atif",
          filename_template: "trajectory-{session_id}.atif.json",
        },
      },
      `version = 1

[[components]]
kind = "observability"
enabled = true

[components.config]
version = 4

[components.config.atif]
enabled = true
output_directory = "/tmp/atif"
filename_template = "trajectory-{session_id}.atif.json"
`,
    ],
    [
      {
        opentelemetry: {
          enabled: true,
          endpoints: [{ type: "full", endpoint: "http://127.0.0.1:4318/v1/traces" }],
        },
      },
      `version = 1

[[components]]
kind = "observability"
enabled = true

[components.config]
version = 4

[components.config.opentelemetry]
enabled = true

[[components.config.opentelemetry.endpoints]]
type = "full"
endpoint = "http://127.0.0.1:4318/v1/traces"
`,
    ],
    [
      {
        opentelemetry: {
          enabled: true,
          endpoints: [
            {
              type: "openinference",
              endpoint: "http://127.0.0.1:4320/v1/traces",
            },
          ],
        },
      },
      `version = 1

[[components]]
kind = "observability"
enabled = true

[components.config]
version = 4

[components.config.opentelemetry]
enabled = true

[[components.config.opentelemetry.endpoints]]
type = "openinference"
endpoint = "http://127.0.0.1:4320/v1/traces"
`,
    ],
  ];

  for (const [config, expected] of snapshots) {
    assert.equal(encodeToml(observability(config)), expected);
  }
  assert.equal(encodeToml({ sample_rate: 0.5 }), "sample_rate = 0.5\n");
  assert.equal(encodeToml({ negative_zero: -0 }), "negative_zero = -0.0\n");
  assert.equal(
    encodeToml({ ten_quadrillion: 1e16, exact_integer: 2 ** 53, power_of_two: 2 ** 60 }),
    "ten_quadrillion = 10000000000000000\n" +
      "exact_integer = 9007199254740992\n" +
      "power_of_two = 1152921504606846976\n",
  );
  assert.equal(encodeToml({ minimum_i64: -(2 ** 63) }), "minimum_i64 = -9223372036854775808\n");
  for (const value of [1e20, 2 ** 63]) {
    assert.throws(() => encodeToml({ out_of_range: value }), /outside TOML's signed 64-bit range/);
  }
  assert.throws(() => encodeToml({ unsupported: null }), /unsupported by the local TOML encoder/);
});

test("rejects removed and malformed Relay OpenTelemetry shapes", () => {
  assert.throws(
    () => validateRelayObservability(observability({ openinference: {} })),
    /removed the standalone openinference section/,
  );
  assert.throws(
    () => validateRelayObservability(observability({ opentelemetry: { enabled: true } })),
    /requires at least one endpoint/,
  );
  assert.throws(
    () => validateRelayObservability(observability({ opentelemetry: { enabled: true, file_sinks: [] } })),
    /requires at least one endpoint or file sink/,
  );
  assert.throws(
    () => validateRelayObservability(observability({ opentelemetry: { enabled: true, file_sinks: null } })),
    /file_sinks must be a list/,
  );
  assert.throws(
    () =>
      validateRelayObservability(
        observability({
          opentelemetry: {
            enabled: true,
            endpoints: [{ type: "full", endpoint: "" }],
          },
        }),
      ),
    /non-empty string/,
  );
});

test("checks duplicate enabled Relay component kinds only when writing plugin configuration", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-duplicate-kind-")));
  const pluginConfig = observability({});
  pluginConfig.components.push({
    kind: "observability",
    enabled: true,
    config: { version: 4 },
  });

  validateRelayObservability(pluginConfig);

  const previous = process.env.FABRIC_RELAY_CONFIG_PATH;
  process.env.FABRIC_RELAY_CONFIG_PATH = join(root, "relay.json");
  try {
    await assert.rejects(
      writeRelayConfigs(pluginConfig),
      /duplicate NeMo Relay plugin component kind 'observability'/,
    );

    pluginConfig.components[0].config.version = 2;
    assert.throws(
      () => validateRelayObservability(pluginConfig),
      /unsupported NeMo Relay observability config version 2/,
    );
    await assert.rejects(
      writeRelayConfigs(pluginConfig),
      /unsupported NeMo Relay observability config version 2/,
    );

    for (const [kind, expected] of [
      ["my_worker", "'my_worker'"],
      ["my'worker", '"my\'worker"'],
      ['my"worker', `'my"worker'`],
      [`my'"worker`, `'my\\'"worker'`],
      ["my\\worker", "'my\\\\worker'"],
      ["my\nworker", "'my\\nworker'"],
    ]) {
      await assert.rejects(
        writeRelayConfigs({ version: 1, components: [{ kind }, { kind }] }),
        (error) => error.message === `duplicate NeMo Relay plugin component kind ${expected}`,
      );
    }
    await assert.rejects(readdir(join(root, "relay-config")), (error) => error.code === "ENOENT");
  } finally {
    if (previous === undefined) {
      delete process.env.FABRIC_RELAY_CONFIG_PATH;
    } else {
      process.env.FABRIC_RELAY_CONFIG_PATH = previous;
    }
    await rm(root, { recursive: true, force: true });
  }
});

test("collects Relay artifact files", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-relay-artifacts-")));
  try {
    const atifDir = join(root, "atif");
    const atofDir = join(root, "atof");
    await mkdir(atifDir);
    await mkdir(atofDir);
    await writeFile(join(atofDir, "events.atof.jsonl"), "{}\n", "utf8");
    await writeFile(join(atofDir, "nemo-relay-otlp-1.jsonl"), "{}\n", "utf8");
    await writeFile(join(atofDir, "nemo-relay-otlp-1.otlp.pb"), "", "utf8");
    const pluginConfig = observability({
      atof: {
        enabled: true,
        sinks: [
          {
            type: "file",
            output_directory: atofDir,
            filename: "events.atof.jsonl",
          },
        ],
      },
      atif: {
        enabled: true,
        output_directory: atifDir,
        filename_template: "trajectory-{session_id}.atif.json",
      },
      opentelemetry: {
        enabled: true,
        file_sinks: [
          { type: "full", output_directory: atofDir },
          { type: "full", output_directory: atofDir, format: "proto" },
        ],
      },
    });
    const path = join(atifDir, "trajectory-session-1.atif.json");
    await writeFile(path, '{"session_id":"session-1"}', "utf8");
    assert.deepEqual(await collectRelayArtifacts(pluginConfig), [
      { kind: "atif", path },
      { kind: "atof", path: join(atofDir, "events.atof.jsonl") },
      { kind: "otlp", path: join(atofDir, "nemo-relay-otlp-1.jsonl"), format: "json_lines" },
      { kind: "otlp", path: join(atofDir, "nemo-relay-otlp-1.otlp.pb"), format: "proto" },
    ]);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test("collects ATIF templates with directory, metadata, or no placeholders", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-relay-atif-templates-")));
  try {
    const cases = [
      ["nested/trajectory-{session_id}.json", "nested/trajectory-s1.json", true],
      ["{metadata.workflow_id}-trajectory-{session_id}.json", "wf1-trajectory-s1.json", false],
      ["{metadata.run:-a/b}.json", "a/b.json", true],
      ["{metadata.run:-a/b}/{session_id}.atif.json", "a/b/sess-1.atif.json", true],
      ["fixed.atif.json", "fixed.atif.json", false],
    ];
    for (const [template, filename, recursive] of cases) {
      const directory = join(root, template.replaceAll(/[^A-Za-z0-9]/g, "-"));
      const path = join(directory, filename);
      await mkdir(join(path, ".."), { recursive: true });
      await writeFile(path, "{}\n", "utf8");
      const pluginConfig = observability({
        atif: { enabled: true, output_directory: directory, filename_template: template },
      });
      const matchers = await prepareRelayAtifMatchers(pluginConfig);
      assert.equal(matchers[0].recursive, recursive);
      assert.deepEqual(await collectRelayArtifacts(pluginConfig, matchers), [{ kind: "atif", path }]);
    }
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test("ignores disabled ATIF components when using prepared matchers", async () => {
  const pluginConfig = observability({
    atif: {
      enabled: true,
      output_directory: "/directory-that-must-not-be-resolved",
      filename_template: "trajectory-{session_id}.atif.json",
    },
  });
  pluginConfig.components[0].enabled = false;

  const matchers = await prepareRelayAtifMatchers(pluginConfig);
  assert.deepEqual(matchers, []);
});

test("skips disabled components during output normalization and artifact collection", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-relay-disabled-")));
  const previousConfigPath = process.env.FABRIC_RELAY_CONFIG_PATH;
  try {
    const disabledConfig = observability({
      atof: { enabled: true, sinks: [{ type: "file" }] },
      atif: { enabled: true },
    });
    disabledConfig.components[0].enabled = false;
    const before = structuredClone(disabledConfig);
    await normalizeRelayOutputDirs(disabledConfig, startInput(root));
    assert.deepEqual(disabledConfig, before);
    // A disabled section's sinks get a directory path, but no directory or artifacts.
    const disabledSection = observability({ opentelemetry: { enabled: false, file_sinks: [{ type: "full" }] } });
    await normalizeRelayOutputDirs(disabledSection, startInput(root));
    const outputDirectory = join(root, "artifacts", "relay", "runtime-1");
    assert.equal(disabledSection.components[0].config.opentelemetry.file_sinks[0].output_directory, outputDirectory);
    assert.deepEqual(await readdir(root), []);
    await mkdir(outputDirectory, { recursive: true });
    await writeFile(join(outputDirectory, "nemo-relay-otlp-1.jsonl"), "{}\n", "utf8");
    assert.deepEqual(await collectRelayArtifacts(disabledSection), []);

    const path = join(root, "events.atof.jsonl");
    await writeFile(path, "{}\n", "utf8");
    const pluginConfig = observability({
      atof: { enabled: true, sinks: [{ type: "file", output_directory: root, filename: "events.atof.jsonl" }] },
    });
    pluginConfig.components.push({
      kind: "observability",
      enabled: false,
      config: structuredClone(pluginConfig.components[0].config),
    });

    assert.deepEqual(await collectRelayArtifacts(pluginConfig), [{ kind: "atof", path }]);
    process.env.FABRIC_RELAY_CONFIG_PATH = join(root, "runtime.json");
    const { pluginConfigPath } = await writeRelayConfigs(pluginConfig);
    const toml = await readFile(pluginConfigPath, "utf8");
    assert.equal(toml.match(/\[\[components\]\]/gu)?.length, 1);
    assert.doesNotMatch(toml, /enabled = false/u);
  } finally {
    if (previousConfigPath === undefined) {
      delete process.env.FABRIC_RELAY_CONFIG_PATH;
    } else {
      process.env.FABRIC_RELAY_CONFIG_PATH = previousConfigPath;
    }
    await rm(root, { recursive: true, force: true });
  }
});

test("rejects an invalid Relay output directory and defaults omitted or null fields", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-relay-output-directory-")));
  try {
    for (const [config, section] of [
      [
        {
          atof: {
            enabled: true,
            sinks: [
              { type: "stream", url: "https://example.test/events" },
              { type: "file", output_directory: 42 },
            ],
          },
        },
        "atof.sinks[1]",
      ],
      [{ opentelemetry: { file_sinks: [{ type: "full", output_directory: "" }] } }, "opentelemetry.file_sinks[0]"],
      [{ atif: { enabled: true, output_directory: " " } }, "atif"],
    ]) {
      await assert.rejects(normalizeRelayOutputDirs(observability(config), startInput(root)), {
        message: `NeMo Relay ${section}.output_directory must be a non-empty string`,
      });
    }

    const directory = join(root, "artifacts", "relay", "runtime-1");
    for (const nullFields of [false, true]) {
      const fields = (...names) => (nullFields ? Object.fromEntries(names.map((name) => [name, null])) : {});
      const pluginConfig = observability({
        atof: { enabled: true, sinks: [{ type: "file", ...fields("output_directory", "filename", "mode") }] },
        opentelemetry: { file_sinks: [{ type: "full", ...fields("output_directory", "mode") }] },
        atif: { enabled: true, ...fields("output_directory", "filename_template", "agent_name", "model_name") },
      });
      await normalizeRelayOutputDirs(pluginConfig, startInput(root));
      assert.deepEqual(pluginConfig.components[0].config, {
        version: 4,
        atof: {
          enabled: true,
          sinks: [{ type: "file", output_directory: directory, filename: "events.atof.jsonl", mode: "overwrite" }],
        },
        opentelemetry: { file_sinks: [{ type: "full", output_directory: directory, mode: "append" }] },
        atif: {
          enabled: true,
          output_directory: directory,
          filename_template: "trajectory-{session_id}.atif.json",
          agent_name: "pi-relay-test",
          model_name: "gpt-4.1-mini",
        },
      });
    }
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test("ignores disabled observability validation shapes at load time", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-relay-disabled-validation-")));
  const previousConfigPath = process.env.FABRIC_RELAY_CONFIG_PATH;
  try {
    const configPath = join(root, "runtime.json");
    process.env.FABRIC_RELAY_CONFIG_PATH = configPath;
    for (const component of [
      { kind: "observability", enabled: false },
      { kind: "observability", enabled: false, config: { version: 2 } },
      {
        kind: "observability",
        enabled: false,
        config: { version: 4, opentelemetry: { endpoint: "http://localhost:4318/v1/traces" } },
      },
      { kind: "observability", enabled: false, config: { version: 4, openinference: {} } },
    ]) {
      const expected = { version: 1, components: [component] };
      await writeFile(configPath, JSON.stringify({ relay: { config: expected } }), "utf8");
      assert.deepEqual(await loadRelayPluginConfig(startInput(root)), expected);
    }
  } finally {
    if (previousConfigPath === undefined) {
      delete process.env.FABRIC_RELAY_CONFIG_PATH;
    } else {
      process.env.FABRIC_RELAY_CONFIG_PATH = previousConfigPath;
    }
    await rm(root, { recursive: true, force: true });
  }
});

test("writes the complete enabled Relay plugin document without mutation", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-relay-write-config-")));
  const previousConfigPath = process.env.FABRIC_RELAY_CONFIG_PATH;
  try {
    process.env.FABRIC_RELAY_CONFIG_PATH = join(root, "runtime.json");
    const pluginConfig = {
      version: 1,
      policy: { unknown_component: "warn" },
      components: [
        {
          kind: "observability",
          enabled: true,
          config: { version: 4, atif: { enabled: false } },
        },
        {
          kind: "model_pricing",
          enabled: true,
          config: { version: 2, currency: "USD" },
        },
      ],
    };
    const original = structuredClone(pluginConfig);

    const { pluginConfigPath } = await writeRelayConfigs(pluginConfig);
    const toml = await readFile(pluginConfigPath, "utf8");

    assert.match(toml, /\[policy\]\nunknown_component = "warn"/u);
    assert.equal(toml.match(/\[\[components\]\]/gu)?.length, 2);
    assert.match(toml, /kind = "model_pricing"/u);
    assert.match(toml, /currency = "USD"/u);
    assert.deepEqual(pluginConfig, original);
  } finally {
    if (previousConfigPath === undefined) {
      delete process.env.FABRIC_RELAY_CONFIG_PATH;
    } else {
      process.env.FABRIC_RELAY_CONFIG_PATH = previousConfigPath;
    }
    await rm(root, { recursive: true, force: true });
  }
});

test("does not make nested ATIF directory races strict", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-relay-atif-nested-")));
  const nested = join(root, "nested");
  const blocked = join(nested, "blocked");
  try {
    await mkdir(blocked, { recursive: true });
    const pluginConfig = observability({
      atif: { enabled: true, output_directory: root, filename_template: "nested/{session_id}.json" },
    });
    const matchers = await prepareRelayAtifMatchers(pluginConfig);
    let injected = false;
    const readDirectory = async (directory, options) => {
      if (directory === blocked) {
        injected = true;
        throw Object.assign(new Error("injected nested readdir failure"), { code: "EACCES" });
      }
      return readdir(directory, options);
    };

    assert.deepEqual(await collectAtifArtifacts(matchers, { readDirectory, strict: true }), []);
    assert.equal(injected, true);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test("collects default ATOF files and tolerates disappearing artifact directories", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-relay-atof-")));
  try {
    await writeFile(join(root, "first.jsonl"), "{}\n", "utf8");
    await writeFile(join(root, "ignored.json"), "{}\n", "utf8");
    const pluginConfig = observability({
      atof: { enabled: true, sinks: [{ type: "file", output_directory: root }] },
    });
    assert.deepEqual(await collectRelayArtifacts(pluginConfig), [
      { kind: "atof", path: join(root, "first.jsonl") },
    ]);

    await rm(root, { recursive: true, force: true });
    assert.deepEqual(await collectRelayArtifacts(pluginConfig), []);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test("launches a foreground-group gateway with an isolated log and exact upstream arguments", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-relay-gateway-")));
  try {
    const configPath = join(root, "config.toml");
    const logPath = join(root, "gateway.log");
    await writeFile(configPath, "\n", "utf8");
    const mockChild = new MockChild();
    let spawnCall;
    let healthUrl;
    let healthOptions;
    let bodyCancelled = false;
    const child = await startRelayGateway(
      {
        executable: "/opt/bin/nemo-relay",
        configPath,
        bind: "127.0.0.1:41000",
        url: "http://127.0.0.1:41000",
        logPath,
        openaiBaseUrl: "https://api.openai.com/v1",
      },
      root,
      {
        spawn(command, args, options) {
          spawnCall = { command, args, options };
          queueMicrotask(() => mockChild.emit("spawn"));
          return mockChild;
        },
        async fetch(url, options) {
          healthUrl = url;
          healthOptions = options;
          return {
            ok: true,
            body: {
              async cancel() {
                bodyCancelled = true;
              },
            },
          };
        },
      },
    );

    assert.equal(child, mockChild);
    assert.equal(healthUrl, "http://127.0.0.1:41000/healthz");
    assert.equal(healthOptions.method, "HEAD");
    assert.equal(bodyCancelled, true);
    assert.equal(spawnCall.command, "/opt/bin/nemo-relay");
    assert.deepEqual(spawnCall.args, [
      "--config",
      configPath,
      "--bind",
      "127.0.0.1:41000",
      "--openai-base-url",
      "https://api.openai.com/v1",
    ]);
    assert.equal(spawnCall.options.cwd, root);
    assert.equal(spawnCall.options.detached, undefined);
    assert.equal(spawnCall.options.stdio[0], "ignore");
    assert.equal(spawnCall.options.stdio[1], spawnCall.options.stdio[2]);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test("drains unsuccessful and successful Relay health responses", async () => {
  const child = new MockChild();
  const cancelled = [];
  const methods = [];
  let attempts = 0;
  await waitForRelayGateway(child, "http://127.0.0.1:41000/healthz", {
    pollIntervalMs: 1,
    timeoutMs: 100,
    async fetch(_url, options) {
      methods.push(options.method);
      const current = attempts++;
      return {
        ok: current > 0,
        body: {
          async cancel() {
            cancelled.push(current);
          },
        },
      };
    },
  });
  assert.deepEqual(methods, ["HEAD", "HEAD"]);
  assert.deepEqual(cancelled, [0, 1]);
});

test("rejects a gateway exit during a successful health probe", async (t) => {
  for (const boundary of ["fetch", "body cancellation"]) {
    await t.test(boundary, async () => {
      const child = new MockChild();
      await assert.rejects(
        waitForRelayGateway(child, "http://127.0.0.1:41000/healthz", {
          async fetch() {
            if (boundary === "fetch") child.exitCode = 17;
            return {
              ok: true,
              body: {
                async cancel() {
                  if (boundary === "body cancellation") child.exitCode = 17;
                },
              },
            };
          },
        }),
        /exited with status 17 before becoming ready/u,
      );
    });
  }
});

test("rejects a successful health probe at the readiness deadline", async (t) => {
  for (const boundary of ["fetch", "body cancellation"]) {
    await t.test(boundary, async (subtest) => {
      let now = 0;
      subtest.mock.method(performance, "now", () => now);
      await assert.rejects(
        waitForRelayGateway(new MockChild(), "http://127.0.0.1:41000/healthz", {
          timeoutMs: 25,
          async fetch() {
            if (boundary === "fetch") now = 25;
            return {
              ok: true,
              body: {
                async cancel() {
                  if (boundary === "body cancellation") now = 25;
                },
              },
            };
          },
        }),
        /did not become ready/u,
      );
    });
  }
});

test("limits a health probe to the remaining readiness budget", async (t) => {
  let now = 0;
  t.mock.method(performance, "now", () => now);
  const timeouts = [];
  t.mock.method(AbortSignal, "timeout", (milliseconds) => {
    timeouts.push(milliseconds);
    return new AbortController().signal;
  });
  await assert.rejects(
    waitForRelayGateway(new MockChild(), "http://127.0.0.1:41000/healthz", {
      timeoutMs: 25,
      async fetch() {
        now = 25;
        throw new Error("still initializing");
      },
    }),
    /did not become ready/u,
  );
  assert.deepEqual(timeouts, [25]);
});

test("escalates gateway shutdown from terminate to kill and is safe after exit", async () => {
  const mockChild = new MockChild();
  mockChild.kill = function (signal) {
    this.signals.push(signal);
    if (signal === "SIGKILL") {
      this.signalCode = signal;
      this.emit("exit", null, signal);
    }
    return true;
  };

  await stopRelayGateway(mockChild, 1);
  assert.deepEqual(mockChild.signals, ["SIGTERM", "SIGKILL"]);
  await stopRelayGateway(mockChild, 1);
  assert.deepEqual(mockChild.signals, ["SIGTERM", "SIGKILL"]);
});

test("resolves relative Relay extension paths from the workspace without containment", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-relay-extension-")));
  try {
    const workspace = join(root, "workspace");
    const relativeExtension = join(workspace, "vendor", "relay-extension");
    const extensionDir = join(root, "outside-workspace", "nemo-relay");
    await mkdir(relativeExtension, { recursive: true });
    await mkdir(extensionDir, { recursive: true });
    assert.equal(await resolveRelayExtensionPath(startInput(root, { extensionPath: extensionDir })), extensionDir);
    assert.equal(
      await resolveRelayExtensionPath(
        startInput(root, { extensionPath: "vendor/relay-extension", workspace }),
      ),
      relativeExtension,
    );
    await assert.rejects(
      resolveRelayExtensionPath(startInput(root, { extensionPath: "missing", workspace })),
      (error) =>
        error.code === "pi_relay_extension_not_found" &&
        error.message.includes("relay_extension_path") &&
        error.metadata.relay_error.includes("ENOENT"),
    );
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test("reserves process-wide Relay state before asynchronous setup can interleave", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-relay-interleaved-start-")));
  const extensionPath = join(root, "relay-extension.js");
  await writeFile(extensionPath, "export default function () {}\n", "utf8");
  let continueFirstResolve;
  const firstResolveBlocked = new Promise((resolve) => {
    continueFirstResolve = resolve;
  });
  let firstResolveEntered;
  const firstResolveStarted = new Promise((resolve) => {
    firstResolveEntered = resolve;
  });
  let resolveAttempts = 0;
  let stopAttempts = 0;
  const factory = new PiRelayFactory({
    async resolveCommand() {
      resolveAttempts += 1;
      if (resolveAttempts === 1) {
        firstResolveEntered();
        await firstResolveBlocked;
      }
      return "/opt/bin/nemo-relay";
    },
    async checkContract() {
      return { version: [0, 10, 0] };
    },
    async loadPluginConfig() {
      return { version: 1, components: [] };
    },
    async writeConfigs() {
      return {
        configPath: join(root, "relay-config", "config.toml"),
        pluginConfigPath: join(root, "relay-config", "plugins.toml"),
      };
    },
    async findPort() {
      return 41001;
    },
    async startGateway() {
      return new MockChild();
    },
    async stopGateway() {
      stopAttempts += 1;
    },
  });
  const input = startInput(root, { extensionPath });
  const model = {
    api: "openai-responses",
    baseUrl: "https://api.openai.com/v1",
  };
  const settle = (promise) =>
    promise.then(
      (runtime) => ({ runtime }),
      (error) => ({ error }),
    );
  const firstOutcomePromise = settle(factory.start(input, model));
  try {
    await firstResolveStarted;
    const secondOutcome = await settle(factory.start(input, model));
    continueFirstResolve();
    const firstOutcome = await firstOutcomePromise;
    try {
      assert.equal(firstOutcome.error, undefined);
      assert.equal(secondOutcome.runtime, undefined);
      assert.equal(secondOutcome.error.code, "pi_relay_runtime_conflict");
      assert.equal(resolveAttempts, 1);
    } finally {
      await firstOutcome.runtime?.stop();
      await secondOutcome.runtime?.stop();
    }
    assert.equal(stopAttempts, 1);
  } finally {
    continueFirstResolve();
    await rm(root, { recursive: true, force: true });
  }
});

async function checkRelayCommandOwnership(ambientCommand) {
  const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-relay-runtime-")));
  const extensionPath = join(root, "relay-extension.js");
  await writeFile(extensionPath, "export default function () {}\n", "utf8");
  const previous = {
    gateway: process.env.NEMO_RELAY_PI_GATEWAY_URL,
    openai: process.env.NEMO_RELAY_PI_OPENAI_UPSTREAM,
    anthropic: process.env.NEMO_RELAY_PI_ANTHROPIC_UPSTREAM,
    relayCommand: process.env.FABRIC_NEMO_RELAY_COMMAND,
    extensionCommand: process.env.NEMO_RELAY_PI_COMMAND,
    testRelayCommand: process.env.FABRIC_TEST_NEMO_RELAY_COMMAND,
  };
  if (ambientCommand === undefined) {
    delete process.env.NEMO_RELAY_PI_COMMAND;
  } else {
    process.env.NEMO_RELAY_PI_COMMAND = ambientCommand;
  }
  const resolvedCommand = join(root, "Relay tools", "nemo-relay");
  const runtimes = [];
  process.env.NEMO_RELAY_PI_GATEWAY_URL = "http://ambient.invalid";
  process.env.NEMO_RELAY_PI_ANTHROPIC_UPSTREAM = "https://ambient.invalid";
  process.env.FABRIC_NEMO_RELAY_COMMAND = "/opt/relay-0.11/bin/nemo-relay";
  process.env.FABRIC_TEST_NEMO_RELAY_COMMAND = "/opt/test/bin/nemo-relay";
  try {
    const unexpected = () => {
      throw new Error("Relay dependency called for non-Relay start");
    };
    const inert = new PiRelayFactory({ resolveCommand: unexpected });
    assert.equal(
      await inert.start(startInput(root, { relay: false }), {
        api: "openai-responses",
        baseUrl: "https://api.openai.com/v1",
      }),
      undefined,
    );
    assert.equal(process.env.NEMO_RELAY_PI_GATEWAY_URL, "http://ambient.invalid");
    assert.equal(process.env.NEMO_RELAY_PI_COMMAND, ambientCommand);

    const mockChild = new MockChild();
    let startAttempts = 0;
    let stopAttempts = 0;
    const factory = new PiRelayFactory({
      async resolveCommand(baseDir, command) {
        assert.equal(baseDir, root);
        assert.equal(command, "/opt/relay-0.11/bin/nemo-relay");
        return resolvedCommand;
      },
      async checkContract(executable) {
        assert.equal(executable, resolvedCommand);
        return { version: [0, 10, 0] };
      },
      async loadPluginConfig() {
        return { version: 1, components: [] };
      },
      async writeConfigs() {
        return {
          configPath: join(root, "relay-config", "config.toml"),
          pluginConfigPath: join(root, "relay-config", "plugins.toml"),
        };
      },
      async findPort() {
        return 41001;
      },
      async startGateway(launch) {
        assert.equal(launch.executable, resolvedCommand);
        startAttempts += 1;
        return mockChild;
      },
      async stopGateway(child) {
        assert.equal(child, mockChild);
        stopAttempts += 1;
        if (stopAttempts === 1) {
          throw new Error("gateway still running");
        }
      },
    });
    const input = startInput(root, { extensionPath });
    const model = {
      api: "openai-responses",
      baseUrl: "https://api.openai.com/v1",
    };
    const runtime = await factory.start(input, model);
    runtimes.push(runtime);
    assert.equal(process.env.NEMO_RELAY_PI_GATEWAY_URL, "http://127.0.0.1:41001");
    assert.equal(process.env.NEMO_RELAY_PI_COMMAND, resolvedCommand);
    assert.equal(process.env.NEMO_RELAY_PI_OPENAI_UPSTREAM, "https://api.openai.com/v1");
    assert.equal(process.env.NEMO_RELAY_PI_ANTHROPIC_UPSTREAM, undefined);
    await assert.rejects(
      factory.start(input, model),
      (error) =>
        error.code === "pi_relay_runtime_conflict" &&
        error.message.includes("Only one Relay-enabled Pi runtime"),
    );
    assert.equal(startAttempts, 1);
    await assert.rejects(
      runtime.stop(),
      (error) => error.code === "pi_relay_stop_failed" && error.metadata.relay_error === "gateway still running",
    );
    assert.equal(stopAttempts, 1);
    assert.equal(process.env.NEMO_RELAY_PI_GATEWAY_URL, "http://127.0.0.1:41001");
    assert.equal(process.env.NEMO_RELAY_PI_COMMAND, resolvedCommand);
    await runtime.stop();
    await runtime.stop();
    assert.equal(stopAttempts, 2);
    assert.equal(process.env.NEMO_RELAY_PI_GATEWAY_URL, "http://ambient.invalid");
    assert.equal(process.env.NEMO_RELAY_PI_COMMAND, ambientCommand);
    assert.equal(process.env.NEMO_RELAY_PI_OPENAI_UPSTREAM, undefined);
    assert.equal(process.env.NEMO_RELAY_PI_ANTHROPIC_UPSTREAM, "https://ambient.invalid");

    const restarted = await factory.start(input, model);
    runtimes.push(restarted);
    assert.equal(startAttempts, 2);
    await restarted.stop();
    assert.equal(stopAttempts, 3);
    assert.equal(process.env.NEMO_RELAY_PI_GATEWAY_URL, "http://ambient.invalid");
    assert.equal(process.env.NEMO_RELAY_PI_COMMAND, ambientCommand);
  } finally {
    try {
      for (const runtime of runtimes.reverse()) {
        await runtime.stop().catch(() => runtime.stop());
      }
    } finally {
      for (const [name, value] of [
        ["NEMO_RELAY_PI_GATEWAY_URL", previous.gateway],
        ["NEMO_RELAY_PI_OPENAI_UPSTREAM", previous.openai],
        ["NEMO_RELAY_PI_ANTHROPIC_UPSTREAM", previous.anthropic],
        ["FABRIC_NEMO_RELAY_COMMAND", previous.relayCommand],
        ["NEMO_RELAY_PI_COMMAND", previous.extensionCommand],
        ["FABRIC_TEST_NEMO_RELAY_COMMAND", previous.testRelayCommand],
      ]) {
        if (value === undefined) {
          delete process.env[name];
        } else {
          process.env[name] = value;
        }
      }
      await rm(root, { recursive: true, force: true });
    }
  }
}

for (const ambientCommand of [undefined, "/ambient/bin/nemo-relay"]) {
  test(`keeps Relay command ownership and cleanup with ${ambientCommand === undefined ? "no" : "an"} ambient command`, async () => {
    await checkRelayCommandOwnership(ambientCommand);
  });
}

test("maps Relay setup failures to stable Pi adapter errors", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-relay-errors-")));
  const previousCommand = process.env.NEMO_RELAY_PI_COMMAND;
  const extensionPath = join(root, "relay-extension.js");
  await writeFile(extensionPath, "export default function () {}\n", "utf8");
  try {
    const input = startInput(root, { extensionPath });
    const model = {
      api: "openai-responses",
      baseUrl: "https://api.openai.com/v1",
    };
    await assert.rejects(
      new PiRelayFactory().start(startInput(root, { extensionPath: "missing" }), model),
      (error) => error.code === "pi_relay_extension_not_found",
    );
    await assert.rejects(
      new PiRelayFactory({
        async resolveCommand() {
          throw new Error("missing");
        },
      }).start(input, model),
      (error) =>
        error.code === "pi_relay_unavailable" &&
        error.message.includes('Install "nemo-relay-cli-bin>=0.9.0,<0.12.0"') &&
        error.metadata.relay_error === "missing",
    );
    await assert.rejects(
      new PiRelayFactory({
        async resolveCommand() {
          return "/opt/bin/nemo-relay";
        },
        async checkContract() {
          throw new Error("old");
        },
      }).start(input, model),
      (error) => error.code === "pi_relay_incompatible" && error.metadata.relay_error === "old",
    );
    await assert.rejects(
      new PiRelayFactory({
        async resolveCommand() {
          return "/opt/bin/nemo-relay";
        },
        async checkContract() {
          return { version: [0, 10, 0] };
        },
        async loadPluginConfig() {
          return observability({
            atif: { enabled: true, include_llm_requests: false, output_directory: join(root, "atif") },
          });
        },
      }).start(input, model),
      (error) =>
        error.code === "pi_relay_atif_options_unsupported" &&
        error.message.includes("selected CLI is 0.10.0"),
    );
    assert.ok(!(await readdir(root)).includes("atif"));
    await assert.rejects(
      new PiRelayFactory({
        async resolveCommand() {
          return "/opt/bin/nemo-relay";
        },
        async checkContract() {
          return { version: [0, 10, 0] };
        },
        async loadPluginConfig() {
          throw new Error("unsupported NeMo Relay observability config version 2; expected version 4");
        },
      }).start(input, model),
      (error) =>
        error.code === "pi_relay_configuration_failed" &&
        error.message === "NeMo Relay runtime configuration could not be prepared" &&
        error.metadata.relay_error.includes("version 2"),
    );
    await assert.rejects(
      new PiRelayFactory({
        async resolveCommand() {
          return "/opt/bin/nemo-relay";
        },
        async checkContract() {
          return { version: [0, 10, 0] };
        },
        async loadPluginConfig() {
          return { version: 1, components: [] };
        },
        async writeConfigs() {
          return {
            configPath: join(root, "relay-config", "config.toml"),
            pluginConfigPath: join(root, "relay-config", "plugins.toml"),
          };
        },
        async findPort() {
          return 41002;
        },
        async startGateway() {
          throw new Error("not ready");
        },
      }).start(input, model),
      (error) =>
        error.code === "pi_relay_start_failed" &&
        error.metadata.gateway_log_path.endsWith("gateway.log") &&
        error.metadata.relay_error === "not ready",
    );
    await assert.rejects(
      new PiRelayFactory({
        async resolveCommand() {
          return "/opt/bin/nemo-relay";
        },
        async checkContract() {
          return { version: [0, 10, 0] };
        },
        async loadPluginConfig() {
          return { version: 1, components: [] };
        },
        async writeConfigs() {
          return {
            configPath: join(root, "relay-config", "config.toml"),
            pluginConfigPath: join(root, "relay-config", "plugins.toml"),
          };
        },
        async findPort() {
          throw new Error("cannot bind");
        },
      }).start(input, model),
      (error) =>
        error.code === "pi_relay_start_failed" &&
        error.metadata.gateway_log_path.endsWith("gateway.log") &&
        error.metadata.relay_error === "cannot bind",
    );
    assert.equal(process.env.NEMO_RELAY_PI_COMMAND, previousCommand);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});
