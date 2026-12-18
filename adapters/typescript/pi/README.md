<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NVIDIA NeMo Fabric Pi Adapter

This package provides the Pi adapter for NVIDIA NeMo Fabric. A runtime either embeds one Pi SDK session in the adapter's Node.js process or offers Pi's terminal UI through a generated launcher. SDK conversations are in memory unless `runtime.keep_state` enables [cold resume](#cold-resume). Refer to [Terminal TUI](#terminal-tui) for interactive execution.

The adapter supports:

- One explicit selected model from the `default` role or the sole configured
  role: either a model Pi already ships, or a model served by an
  OpenAI-compatible gateway Pi does not ship (set its wire protocol with the
  model's `api` field)
- Runtime API-key credentials named by `models.<role>.api_key_env`
- Optional `models.<role>.base_url` (the gateway endpoint, or an endpoint
  override for a Pi-known model)
- Optional Pi-specific model metadata set directly on the model
  (`api`, `context_window`, `max_tokens`, `cost`, `reasoning`, `input`, `name`);
  a field you set overrides, a field you omit keeps a Pi-known model's existing
  value. The adapter adds no defaults: a gateway model Pi does not ship must
  supply `api`, `base_url`, `context_window`, `max_tokens`, `input`, and `cost`. Adapter startup rejects missing required metadata before invoking the model.
- Optional replacement system instructions
- Tool allow and block policy
- NeMo Fabric custom tools loaded through normalized `tools.definitions`
- Explicit normalized `skills.paths`
- Native stdio and streamable HTTP MCP servers with per-server tool filters
- Explicit local `.ts` or `.js` extension files contained by the NeMo Fabric
  workspace
- Slash commands registered by those explicit extensions
- NeMo Relay 0.9–0.11 telemetry through a runtime-owned gateway and an explicitly
  configured Relay Pi extension
- Live model-turn ATOF records for successful Relay redirects through the
  default embedded NeMo Fabric collector. Startup `model_redirect` marks remain
  in the configured Relay ATOF artifacts and are not included in per-invocation
  `invoke_stream()` records
- Ordered plain-text invocations with a `{ "response": "..." }` terminal
  output, Relay runtime details, and collected ATOF and OTLP artifacts
- Durable native sessions with `runtime.keep_state` and explicit `SessionRef`
  cold resume

Ambient Pi settings, context files, packages, extensions, skills, prompts, themes, model files, credentials, and session files are disabled. The adapter loads explicitly configured resources and writes Pi's configuration to its [agent directory](#agent-directory). SDK conversations are saved only with `runtime.keep_state`. Terminal conversations are written to `pi-sessions` even without retained state; enable `runtime.keep_state` to reuse that store across runtimes.

Explicitly configured extensions are trusted code. The adapter raises the compaction reserve toward the selected model's maximum output while retaining at least half of the context window for input.

Planning validates supplied model metadata against the descriptor. Startup checks catalog membership and rejects an unknown model without the required gateway metadata listed above. Planning success does not establish runtime health.

## Install the Adapter

Pi 1.0 requires Node.js 22.19.0 or newer.

### Install for Consumers

Install the adapter in the project that owns the NeMo Fabric configuration,
then install the supported Pi SDK package set:

```bash
npm install nemo-fabric-adapters-pi
npm install --save-exact @earendil-works/pi-ai@1.0.3 @earendil-works/pi-coding-agent@1.0.3 @earendil-works/pi-mcp@1.0.3 @earendil-works/pi-codemode@1.0.3
```

The adapter declares the Pi packages as optional peers. Installing the adapter
alone does not install a harness, and starting it without compatible Pi packages
returns `pi_harness_unavailable`.

The supported SDK packages are pinned together at 1.0.3. The coding-agent
package otherwise permits newer `pi-codemode` versions with incompatible exports;
installing all four packages keeps fresh installs on the tested combination.

### Install for Source Development

For focused Pi development in the NeMo Fabric source tree, install the Pi
adapter workspace and its pinned harness from the repository root:

```bash
just install-typescript-pi
```

To install and build all maintained TypeScript workspaces instead, run:

```bash
just build-typescript
```

The full build installs the required dependencies.

### Install NeMo Relay

For Relay-enabled Pi runs, install the NeMo Relay 0.11 command-line tool:

```bash
pip install "nemo-relay-cli-bin>=0.11.0,<0.12.0"
```

The adapter finds `nemo-relay` on `PATH` by default. To select a specific executable, set `FABRIC_NEMO_RELAY_COMMAND` to its absolute path:

```bash
FABRIC_NEMO_RELAY_COMMAND="/absolute/path/to/nemo-relay" uv run python your_app.py
```

The adapter uses the selected executable to start the Relay gateway. With Relay 0.11, the Pi extension also uses that executable to forward hook events. The adapter also supports Relay 0.9 and 0.10; their extensions send hook events directly over HTTP. When the runtime stops, the adapter restores the extension's previous command setting.

Use the [Pi extension](https://github.com/NVIDIA/NeMo-Relay/tree/0.11.0/crates/cli/assets/pi-extension) from the same Relay release as the command-line tool. Configure the extension path as shown in [Configure NeMo Relay](#configure-nemo-relay).

## Configure the Adapter

The npm package includes its adapter descriptor as `pi.fabric-adapter.json`.
NeMo Fabric descriptor discovery is path-based. Point discovery at the installed
descriptor and select the Pi adapter with the Python SDK:

```python
from nemo_fabric import DiscoveryConfig, HarnessConfig

discovery = DiscoveryConfig(
    local_paths=[
        "./node_modules/nemo-fabric-adapters-pi/pi.fabric-adapter.json"
    ]
)
harness = HarnessConfig(adapter_id="nvidia.fabric.pi")
```

For a source build, set `discovery.local_paths` to
`adapters/typescript/pi/pi.fabric-adapter.json` instead.

## Configure NeMo Relay

Enable Relay with the standard NeMo Fabric configuration and provide the Relay
Pi extension as an adapter setting:

```python
config.runtime.artifacts = "./artifacts/pi"
config.enable_relay(output_dir="./artifacts/relay")
config.harness.settings["relay_extension_path"] = (
    "/path/to/NeMo-Relay/crates/cli/assets/pi-extension"
)
```

Relay requires `runtime.artifacts` so NeMo Fabric can create the runtime-owned
configuration passed to the adapter. The extension path can be absolute or
relative to `environment.workspace`. It can identify a JavaScript or TypeScript
file or a Pi extension package directory. Unlike user-configured Pi extensions,
the Relay extension does not need to remain inside `environment.workspace` when
an absolute path is used.

When the runtime starts, the adapter validates the Relay CLI version, writes an
explicit `plugins.toml`, starts a loopback gateway, and loads the extension into
the isolated Pi session. The result includes `relay_runtime` and
`relay_artifacts` in `output`. The gateway can produce ATOF, ATIF,
OpenTelemetry, and OpenInference output from the Relay observability
configuration.

The adapter supports one Relay-enabled Pi runtime per adapter process because
the Relay Pi extension receives its gateway and upstream configuration through
process environment variables. NeMo Fabric starts each runtime in a separate
adapter process, so concurrent NeMo Fabric runtimes remain isolated. Direct
embedders must likewise place concurrent Relay-enabled Pi runtimes in separate
processes.

Local ATIF trajectories are finalized only after the Pi session closes and are
therefore not included in `relay_artifacts`. The adapter does not wait for local
ATIF during invocation; it collects per-invocation artifacts such as ATOF and
returns the result. After runtime shutdown, retrieve the finalized file directly
from the ATIF output directory. For the configuration above and the default
filename template, it is written to
`./artifacts/relay/<runtime_id>/trajectory-<session_id>.atif.json`. Invocation
results do not prevent subsequent turns.

Session, turn, and tool telemetry does not depend on model redirection. Model
telemetry is available only when Relay supports the selected model API and the
gateway upstream matches the model endpoint. Relay records a skipped redirect
as a `model_redirect` mark with the reason in configured ATOF artifacts. Pi
emits its startup redirect marks before NeMo Fabric registers an invocation, so
they are not included in the per-invocation records from `invoke_stream()`.

Install the matching collector for the embedded streaming path:

```bash
pip install "nemo-fabric[streaming]"
```

Start the runtime with streaming enabled to consume live model-turn ATOF
records for successful Relay redirects in one Pi invocation:

```python
from nemo_fabric import Fabric

async with await Fabric().start_runtime(config, streaming=True) as runtime:
    stream = runtime.invoke_stream(input="Review the latest patch")
    async for record in stream:
        print(record)
    result = await stream.result()
```

The terminal `RunResult` remains separate from the ATOF records. Fully consume
each stream, or call `await stream.aclose()` if iteration stops early, before
starting another invocation; the same runtime can then alternate
`invoke_stream()` and `invoke()` calls. The embedded collector serializes both
methods behind one Pi invocation lease. Streaming capture begins at the first
Pi `turn_start` and closes at `agent_settled`. If Relay output is interrupted or
late, the collector waits for a bounded interval, then admits the next native
invocation and uses Pi's cumulative turn count to discard ambiguous delayed
records until a higher `turn_start` arrives. This can thin the ATOF stream but
does not block later invocations. Increase `completion_wait_timeout` from its
one-second default when Relay delivery can take longer. Use the default embedded
collector for Pi streaming. The Pi extension does not attach NeMo Fabric
request IDs, so
`start_runtime(..., streaming=True, launch_collector=False)` cannot correlate
its records through an externally managed collector.

This Relay-backed path runs the adapter's ordinary `invoke` operation. It is
independent of native OpenAI streaming, so the adapter descriptor's
`capabilities.streaming` value remains `false`.

## Custom Tool Modules

The adapter accepts custom tools with `kind: "module"`. The `ref` is a
workspace-relative JavaScript or TypeScript file with an optional named export,
for example `tools/review.ts#createTool`. Without a fragment, the adapter uses
the default export.

The export is called with `{ name, settings, workspace }` and must return a Pi
`ToolDefinition` whose name matches the normalized `tools.definitions` key.
Tool modules are trusted executable code. Their real paths must remain inside the NeMo Fabric workspace, and their names cannot replace Pi built-in tools. The SDK session also rejects names shared with explicit extension tools. In the terminal TUI, Pi reports such a collision as a diagnostic and resolves it by load order. The following configuration registers a custom tool module:

```json
{
  "tools": {
    "definitions": {
      "review_context": {
        "kind": "module",
        "ref": "tools/review-context.ts#createTool",
        "settings": {"format": "brief"}
      }
    },
    "enabled": ["read", "review_context"]
  }
}
```

## Configure MCP Servers

The adapter maps normalized stdio and streamable HTTP servers to Pi's native MCP extension. Stdio servers can define `args` and `env`, but not HTTP headers. Streamable HTTP servers can define `custom_headers`, but not process arguments or environment variables. Remote endpoints require HTTPS, except for loopback development endpoints.

Header values can reference `${NAME}`. For the SDK session, resolution checks the NeMo Fabric runtime environment first and then the adapter process environment. The terminal UI resolves them the same way: its launcher fetches their values from the running runtime (see [Open the Terminal TUI](#open-the-terminal-tui)). The adapter maps `allowed_tools` and `blocked_tools` to Pi's per-server tool exposure. Normalized MCP authentication and MCP extensions are not supported.

Only servers supplied by NeMo Fabric are loaded. Ambient Pi MCP configuration remains disabled.

## Run the Code-Review Example

The maintained code-review example exercises the Pi adapter with an explicit
NeMo Fabric skill and an example-specific tool policy. After building the
TypeScript packages, inspect the plan from the repository root:

```bash
.venv/bin/python -m examples.code_review_agent --variant pi --plan
```

Refer to the
[code-review example](../../../examples/code_review_agent/README.md) for the
live NVIDIA-backed run command. For a Relay-enabled Pi run, pass the extension
path explicitly:

```bash
.venv/bin/python -m examples.code_review_agent \
  --variant pi \
  --relay \
  --stream \
  --pi-relay-extension-path /path/to/NeMo-Relay/crates/cli/assets/pi-extension \
  --input "Review calculator.py"
```

The command collects per-invocation model-turn ATOF records for successful Relay
redirects, then prints one JSON document containing `atof_records` and the
separate terminal `result`. Redirect-decision marks remain in configured Relay
ATOF artifacts; Pi's startup marks are not included in `atof_records`.

## Invocation Usage

Each invocation reads only new entries from Pi's raw session ledger, including
retained failed attempts, compaction and branch summaries, nested tool usage,
and auxiliary usage records. Automatic cache warming is disabled so background
refresh calls cannot escape the invocation boundary. Session history and previous invocations are not
counted again. Input totals include cache reads and cache writes; output totals
already include reasoning tokens. Available breakdowns are returned through
`nemo_fabric.detailed_token_usage.v1`.

Missing or inconsistent usage leaves the complete counters unknown. Pi 1.0.3
initializes unreported provider usage to zero, so an all-zero record also remains
unknown. A failed or retried summary can omit attempt usage from the ledger;
complete counters remain unknown in that case. Nonzero records can retain real
zero input, output, or cache dimensions. Configured-rate SDK cost estimates are
not published as provider-reported `cost_usd`.

## Agent Directory

Each runtime writes Pi's own configuration files to a `pi-agent` directory,
and its Pi SDK session, or each terminal UI, loads them from there. Its location depends on the execution path and whether state is retained:

- **With `runtime.keep_state`, on either path:** `<artifact root>/.fabric/state/nvidia.fabric.pi/<agent name>/pi-agent` (refer to [Keep State Across Runtimes](#keep-state-across-runtimes)).
- **Terminal TUI without `runtime.keep_state`:** `<artifact root>/.fabric/pi/runtimes/<runtime-id>/pi-agent`. The directory stays after the runtime stops.
- **Otherwise:** a private temporary directory that `stop` removes.

| File | Contents |
| --- | --- |
| `models.json` | The selected model's definition and endpoint, with `apiKey` set to `${<api_key_env>}` |
| `settings.json` | Startup model, compaction reserve, cache warming off, project trust `never`, install telemetry off |
| `SYSTEM.md` | The configured system instruction, when one is set |
| `mcp.json` | The configured MCP servers, written only with the terminal interface |

The SDK session keeps the model key in memory, and `models.json` names its environment variable. With the terminal interface enabled, `api_key_env` must be a valid variable name and must not be reserved by the launcher or terminal, such as `PI_OFFLINE` or `TERM`. Invalid or reserved names fail startup with `pi_api_key_env_invalid`.

With the terminal interface or `runtime.keep_state`, which keep the endpoint on
disk, startup refuses a `base_url` that carries a user name or password
(`pi_base_url_credentials_unsupported`) or doesn't parse (`pi_base_url_invalid`).

Only the terminal UI reads `mcp.json`; the session receives its MCP servers in
memory. `mcp.json` holds the configured MCP servers as `FabricConfig` gives
them, including any literal stdio `env` values:

- Every file and directory is readable only by its owner, and `stop`, or a
  failed start, removes `mcp.json`.
- Values are escaped for Pi's configuration syntax, so the terminal UI reads the
  same values as the session and never runs one as a shell command.
- Header `${NAME}` references stay references; the terminal UI resolves them
  from the runtime's environment (see
  [Open the Terminal TUI](#open-the-terminal-tui)). A reference to a variable
  whose value is empty is resolved in the file instead, because Pi would treat
  an empty value as missing and an empty value holds no secret.

Each start removes an `APPEND_SYSTEM.md` from the directory, and the session
doesn't load one, because `FabricConfig` never configures an appended system
prompt. Pi can add its own cache files, such as `models-store.json`. A
directory that can't be written fails startup with
`pi_runtime_directory_unavailable`.

## Keep State Across Runtimes

The adapter accepts `runtime.keep_state`. With it, the Pi directory is the
agent's state folder, `<artifact root>/.fabric/state/nvidia.fabric.pi/<agent name>`,
instead of `<artifact root>/.fabric/pi/runtimes/<runtime-id>`, so every runtime
of the agent uses the same `pi-agent`, `pi-sessions`, and `interfaces`
directories, as the Hermes adapter uses the state folder as its Hermes home:

- **Conversations are kept, in one session store.** Conversations in
  `pi-sessions` survive a new runtime of the agent, whether an SDK runtime or a
  terminal TUI wrote them. An SDK runtime starts a new conversation unless it
  is given a saved `session_ref` (see [Cold Resume](#cold-resume)), and each
  terminal TUI launch starts a new one. A terminal TUI can open an earlier
  conversation, including one an SDK runtime of the agent wrote, explicitly
  with `--resume`, `/resume`, or `--session <path|id>`.
- **`--continue` opens the most recent conversation in `pi-sessions`.** That
  can be the conversation another terminal TUI is still writing. Pi doesn't lock conversation files, so two writers on one
  conversation interleave their entries. To choose a conversation, use
  `--resume` or `/resume`.
- **Configuration is regenerated.** Each start rewrites `settings.json` and
  `models.json` from `FabricConfig`, writes or removes `SYSTEM.md` and
  `mcp.json` to match it, and removes `APPEND_SYSTEM.md`, so changes made from
  Pi, such as `/settings`, don't survive a new runtime.
- **Logins Pi saved itself are kept, except the configured provider's.**
  `pi-agent/auth.json` is written by `/login` or a key saved in the terminal UI.
  Pi's terminal UI prefers a login saved there to the key `models.json` names,
  so each start removes the configured provider's login, and the runtime's key
  applies. Logins for other providers survive, as do Pi's own cache files. A
  file Pi can't parse is left as it is, because Pi ignores it too.
- **Interfaces belong to the running runtime.** A runtime that ended without
  `stop`, for example because its host was killed, can leave its
  `interfaces/tui.json` attachment file and open terminal UIs behind. The next
  start stops them as `stop` would: it removes `tui.json`, sends SIGTERM to
  each registered terminal UI's process group, sends SIGKILL after 5 seconds,
  and removes the launcher and its generated extensions before it writes its
  own. A removal failure stops startup with
  `pi_interface_cleanup_failed`.

NeMo Fabric lets only one runtime of the agent use the folder at a time. A
terminal UI runs outside the adapter host's process tree, so it doesn't hold
the folder's lock: if the host is killed, its open terminal UIs keep writing to
`pi-sessions` until they close or the agent's next runtime starts and closes
them.

## Cold Resume

Enable `runtime.keep_state` and set an artifact directory to save SDK conversations in the agent's `pi-sessions` folder. An SDK runtime started without a reference creates a new conversation and returns a durable `Runtime.session_ref` before the first prompt. Without retained state, the SDK session is in memory and returns no reference. Terminal runtimes choose conversations through Pi's own controls; refer to [Choose a Conversation](#choose-a-conversation).

```yaml
runtime:
  keep_state: true
  artifacts: ./artifacts
```

Save `Runtime.session_ref.to_mapping()` in caller-owned storage. Pass
`session_ref=SessionRef.from_mapping(saved_reference)` to
`Fabric.start_runtime()` to reopen that exact conversation. The caller must also
retain the full artifact state tree, including NeMo Fabric's private relative
bindings in `.fabric/state/nvidia.fabric.pi/.sessions`, and the workspace. A
corrected agent name can select the same reference. A different adapter cannot.
Omitting `session_ref` always starts a fresh conversation. A runtime that runs
Pi's terminal interface instead of the SDK session
(`harness.settings.sdk.enabled: false`) fails with `session_resume_unsupported`
when given a `session_ref`.

The replacement runtime has a new runtime ID and the same Pi session ID.
`RunResult.session_ref` confirms the selected conversation. The adapter
validates the complete session file before Pi loads it and accepts Pi 1.0.3
session format version 3. A missing, empty, malformed, truncated, symlinked, or
identity-mismatched file fails with `session_not_found` or
`session_incompatible` and is never rewritten or replaced by a fresh
conversation. A file left incomplete by a power loss also fails this way. A
damaged session index fails with `session_incompatible` even without
`session_ref`, so a fresh start never overwrites mappings it cannot read.

Validation changes nothing on disk. If startup fails after validation, in the
adapter or in the lifecycle host, the adapter removes entries Pi appended during
that startup, restores the earlier permissions, and removes a new conversation
that failed to start. When the adapter cannot restore the conversation, the start
fails with `cleanup_unconfirmed` and the retained conversation can keep that
startup's changes. A failure that NeMo Fabric
detects only after the adapter reported a successful start ends the adapter
process without this rollback. Pi
rebuilds the active history, including tool results and compaction; branch
selection and session switching are not supported.

Resume restores conversation history only. The model, credentials, system
instruction, tool policy, skills, extensions, MCP servers, and Relay setup come
from the current configuration, and the current workspace becomes the session's
working directory. Absolute paths inside earlier messages are not rewritten.
Pi also restores the conversation's thinking level when its history records one.
Retain externally installed extension and skill files separately.

Before each turn, the adapter durably records the turn's start, and after Pi
finishes it durably records completion. If a runtime stops between those two
records, resume reads native history: unless it ends with an assistant response
that stopped normally or was aborted, with a result for every tool call, resume
returns a `session_recovery_required` startup warning and the adapter blocks
ordinary invocations before any model call. A turn that left no native messages
gets the same warning, because Pi runs extension hooks before it records the
prompt, and so does an unreadable turn record. A response that ended in an error
or at the output limit counts as uncertain here, because Pi may still have been
retrying or compacting. Within a running runtime, the same gate closes after a
turn ends without confirmed completion, including when the completion record
cannot be saved; the runtime stays usable for an acknowledged request. Inspect the
native history and external effects, then send a new `RunRequest` with
`acknowledge_recovery=True`. Acknowledgment sends only the new request. It does
not replay or undo the earlier request, and the model can still act on
unfinished history.

The gate covers turns the adapter starts. Configured Pi extensions run with full
authority: model work an extension starts from a startup hook, and external work
it does in hooks after Pi records the final response, are outside the gate, and
a crash during such hooks is not detected. Use only extensions you trust with
retained conversations.

The NeMo Fabric state lock allows one writer for the retained state. After a failed start, ownership remains held while adapter-process or host-file cleanup is unconfirmed. Retry cleanup before starting a replacement. The adapter syncs native
history before stop completes. On POSIX systems it keeps its folders mode `0700`
and its files mode `0600`, tightening a resumed conversation's files once startup
succeeds.

## Terminal TUI

The adapter offers two execution paths, and a runtime runs one of them:

- **SDK:** NeMo Fabric invocations run in the embedded Pi session and return
  normalized results.
- **Terminal TUI:** a person runs Pi's own terminal UI on the runtime's
  configuration, in its own conversation by default.

The SDK session and terminal UIs keep separate conversations, and NeMo Fabric's
stream collector can't tell their Relay records apart, so the schema and startup
refuse a runtime with both (`pi_execution_path_conflict`). Use separate runtimes
when you need both paths.

Unlike the Hermes adapter's terminal TUI, Pi's has no backend service to attach
to: each terminal TUI is its own Pi process, so the interface takes no port.

**Experimental terminal interface:** The `interfaces.terminal` configuration,
the launcher, the `interfaces/tui.json` attachment file, and the
`interfaces/tui.clients` registrations may change as NeMo Fabric adopts the
[launcher contract in #579](https://github.com/NVIDIA/NeMo-Fabric/issues/579).
Compatibility across releases is not guaranteed for these surfaces.

### Enable the Terminal TUI

Set `harness.settings.sdk.enabled` to `false` and enable the terminal interface
for a runtime that configures Pi for its terminal TUI:

```python
config.harness.settings["sdk"] = {"enabled": False}
config.harness.settings["interfaces"] = {"terminal": {}}
```

The runtime still resolves `FabricConfig`, writes the agent directory, checks
that the selected model resolves, and publishes the launcher, but it creates no
embedded session:

- Your application can still start, check, and stop it through the NeMo Fabric
  SDK. Invocation returns a failed `RunResult` with `pi_sdk_disabled`.
- Startup fails with `pi_no_execution_path` when neither path is enabled, and
  with `pi_execution_path_conflict` when both are.
- Startup checks the configured module tool definitions and paths without
  importing the modules. Each terminal UI loads them in its own process, so a
  tool's setup runs once for each terminal UI.
- With NeMo Relay telemetry enabled, the runtime still runs its Relay gateway,
  for terminal TUI turns.

The same config works on both paths: the terminal TUI reads everything else
from the agent directory, the launcher, and the runtime's environment socket. A
configured setting that only the SDK honors doesn't fail startup; the adapter
writes a `Pi warning:` line to stderr for each one instead. Today that is only
the Relay ATOF sink `nemo-fabric-stream` that `start_runtime(..., streaming=True)`
adds: terminal UI records can reach it, but without the SDK no invocation
delivers them through `invoke_stream()`.

### Open the Terminal TUI

After startup, the runtime publishes an executable launcher at `<artifact root>/.fabric/pi/runtimes/<runtime-id>/interfaces/terminal`, or `<state folder>/interfaces/terminal` with `runtime.keep_state`. Run it from an interactive terminal as the user that runs the runtime:

```bash
/path/to/interfaces/terminal
```

Replace the path with your runtime's launcher. In an OpenShell sandbox, run it with a TTY:

```bash
openshell sandbox exec -n SANDBOX --tty -- /path/to/interfaces/terminal
```

Replace `SANDBOX` and the launcher path with your runtime's values. On a `noexec` mount, run the launcher with `sh /path/to/interfaces/terminal`.

- The launcher runs the `pi` CLI from the Pi package the adapter uses, so the
  terminal UI runs the Pi version an SDK runtime uses; `pi` needn't be on `PATH`.
- It turns off what an SDK session also turns off: project files, ambient
  extensions, skills, prompt templates, themes, and context files such as
  `AGENTS.md`. It passes the configured extensions, skills, and tool policy as
  flags, and loads NeMo Fabric module tools through a generated extension.
- The agent runs as the same user and can modify the launcher.
- Pi's terminal UI asks no approvals; tools run as configured.
- Pi runs offline: it doesn't download `fd` or `ripgrep`. Install them in the
  environment to use the tools that need them.

### Choose a Conversation

Each launch starts a new conversation, stored under
`<runtime directory>/pi-sessions`; to continue a saved one, pass Pi's
`--continue`, `--session <path|id>` or `--resume` to the launcher, or use
`/resume`. With `runtime.keep_state`, the store also holds conversations from
earlier runtimes of the agent, including SDK runtimes (see
[Keep State Across Runtimes](#keep-state-across-runtimes)).

### Runtime Environment and Credentials

The launcher fetches `environment.env`, the model key, and referenced MCP header values from the running runtime over an owner-only Unix socket. It stores paths and switches, never secrets, and starts Pi with the returned environment. You do not need to export the key again in the terminal that runs the launcher.

- The runtime's values win for their names, except the variables the launcher
  sets itself (`PI_CODING_AGENT_DIR`, `PI_CODING_AGENT_SESSION_DIR`, the
  offline and telemetry switches, and the Relay variables) and the ones that
  describe the person's terminal (`TERM`, `COLORTERM`, `COLUMNS`, `LINES`,
  `TERM_PROGRAM`, `TERM_PROGRAM_VERSION`). Everything else, such as proxy or
  certificate variables the model endpoint needs that aren't in
  `environment.env`, comes from the environment that runs the launcher.
- Variables that MCP header `${NAME}` references name are resolved as the SDK
  session resolves them: from `environment.env`, then from the adapter's own
  environment. With the terminal interface enabled, startup refuses a header
  that references a variable the launcher sets itself or one that describes
  the person's terminal (`pi_mcp_header_variable_reserved`), because the
  terminal UI couldn't resolve it the way the SDK session does.
- Node reads startup variables such as `NODE_OPTIONS` and
  `NODE_EXTRA_CA_CERTS` from that environment, as it does for the SDK session.
- The values travel from the runtime's memory to the terminal UI's process and
  are never written to disk. The socket lives in a private temporary directory
  while the runtime runs. `stop` closes it right after it removes `tui.json`
  and before it closes terminal UIs, so only a launch that read `tui.json`
  before then can still fetch the environment, and that terminal UI is
  closed with the rest. Anyone who can
  run the launcher runs as the same user as the adapter host.

### Attachment Files

After the runtime starts, the adapter publishes an owner-only attachment
file, `interfaces/tui.json`. Like the Hermes adapter's, it carries
`version`, `mode`, and `workspace`. Pi's has no backend port or token, so its
`mode` is `launcher`, and it adds `launcher`, `runtime_id`, `agent_dir`,
`session_dir`, and `env_socket` in place of Hermes's `port` and `token_file`.
The launcher refuses to start without it. Each launcher passes its runtime's
ID to the launch helper, which refuses a `tui.json` that names another
runtime: with `runtime.keep_state`, a later runtime of the agent publishes
`tui.json` at the same path, and an older launcher must not start Pi with its
own arguments under that runtime.

### Relay Capture

With NeMo Relay telemetry enabled, the launcher also loads the configured
Relay Pi extension and sets its variables: the runtime's loopback gateway
URL, the Relay command, and the model's upstream URL. Terminal UI model
requests go through the runtime's gateway, and each terminal UI is its own
Relay session, with its own ATIF trajectory under the runtime's Relay output.
The gateway stops with the runtime, after open terminal UIs close.

### Stop Terminal UIs

Each terminal UI registers its process ID and process identity (its start time,
from `/proc` or `ps`) under `interfaces/tui.clients` before it fetches the
runtime's environment, and rewrites the registration with a heartbeat. A
terminal UI that can't identify or register itself closes instead of running
unmanaged, and the terminal interface needs `/proc` or `ps` on the host
(`pi_terminal_unsupported_platform`).

Its supervisor checks `tui.json` every 500 ms. After the file is gone or names
another runtime, it asks Pi to shut down, and sends the terminal UI SIGTERM 2
seconds later if Pi has deferred the shutdown, as it does while a command runs.

`stop` stops terminal UIs as the Hermes adapter stops its interfaces:

1. It removes `tui.json` and closes the environment socket.
2. It sends SIGTERM to each registered terminal UI's process group, waits up to
   5 seconds, then sends SIGKILL.

`stop` handles the following cases:

- **Identity:** The recorded identity alone decides which processes `stop`
  signals, and `stop` checks it again before each signal: a suspended terminal
  UI is still stopped, whatever its heartbeat says, and a process that later
  reused a closed terminal UI's PID isn't signalled.
- **Unverified or surviving terminal UIs:** If a registration can't be verified
  (it can't be read, its identity can't be looked up, or it was recorded by
  `ps` where the runtime reads `/proc`), or a signal is denied, `stop` keeps
  that registration, doesn't signal it, and fails with
  `pi_interface_cleanup_incomplete`, so a retried stop can verify it. A
  terminal UI that still runs 2 seconds after SIGKILL, for example while it
  waits on a slow disk, keeps its registration and fails `stop` the same way.
- **Attachment file:** If `tui.json` can't be removed, `stop` fails with
  `pi_interface_cleanup_failed`. When closing terminal UIs fails too, the error
  lists both causes.
- **OpenShell:** OpenShell denies process-group signals, so in a sandbox only
  the terminal UI's own process is signalled, and processes its tools started
  can outlive the runtime.
- **Killed host:** If the adapter host is killed, `tui.json` can remain until
  the sandbox is replaced or, with `runtime.keep_state`, until the agent's next
  runtime starts.

### Terminal TUI Limitations

- **Credentials typed into the terminal UI are stored in the agent directory.**
  Pi creates an empty `pi-agent/auth.json` when the terminal UI starts. Signing
  in with `/login`, or saving a key from the terminal UI, writes that credential
  there, readable only by its owner, and the agent directory stays after the
  runtime stops; with `runtime.keep_state`, later runtimes of the agent use it,
  except a login for the configured provider, which the next start removes.
  Supply keys through the runtime's environment instead.
- Changes made from the terminal UI, such as `/settings` or a model switch saved
  as the default, write to the runtime's agent directory. Other open terminal
  UIs loaded the files at start and don't see them, and a new runtime writes its
  own directory from `FabricConfig`, or rewrites the kept one.
- Terminal UI turns produce no NeMo Fabric run results or usage. With NeMo
  Relay telemetry enabled, Relay captures them as described in
  [Relay Capture](#relay-capture), but they
  aren't in any invocation's `relay_artifacts`.
- Open terminal UIs don't change the runtime's health, and their turns aren't
  observed, so a passing check reports activity as `unknown`.

## Runtime Health

Local SDK callers can use `Fabric.check()` with the runtime's environment and
exact runtime ID. The embedded SDK session supports three ordered health levels:

| Level | Evidence |
| --- | --- |
| `live` | Completed initialization, unchanged session identity, and a fresh native `extensionRunner.createContext().isIdle()` response. Both idle and busy responses pass. |
| `active` | Liveness plus completed extension binding and an available request interface. |
| `ready` | Earlier levels plus the selected model remaining configured, required tools remaining active or callable through other tools, and required MCP transports having no observed error or closure. |

For a terminal TUI runtime, `live` passes while the runtime has not stopped. The `active` and `ready` checks also require the launcher and `interfaces/tui.json`. The `ready` check loads the current `models.json` and requires the selected model to resolve, without checking credentials or making a network request. Passing checks report `unknown` activity because terminal turns are not observed. Open terminal clients do not establish readiness or idleness.

Health probes use an authenticated channel during invocations. MCP failures and closures remain observable after startup. Stop and ownership changes invalidate observations collected in flight.

## Dependency Rationale

`@earendil-works/pi-coding-agent` provides the native Pi session, resources,
skills, extensions, and tools. Using the SDK keeps these integration points in
process; maintaining a second JSON-RPC translation was rejected for the bundled
adapter. `@earendil-works/pi-ai` supplies Pi's model catalog and credential
store, which the coding-agent SDK expects. Both packages are optional peer
dependencies so deployments control the compatible harness version. Exact
1.0.3 development dependencies keep repository builds and tests reproducible.

`jiti` loads explicitly configured, trusted JavaScript and TypeScript tool
modules. Native Node.js loading cannot execute TypeScript modules, while a
custom transpiler would duplicate this focused loader. The adapter contract
package supplies normalized types, and `nemo-fabric-adapters-common` supplies
the shared lifecycle host; copying either surface into the Pi package would
create divergent implementations.

`typescript` and `@types/node` are exact-pinned build inputs and are absent from
the published production dependency graph.


## Credential-Free HTTP Model Gateways

For Relay-enabled runs, set `harness.settings.insecure_http_model_hosts` to the exact bare DNS hostnames or IP addresses of trusted inference gateways. This requires NeMo Relay CLI 0.11.x.

Remote HTTP model endpoints require `openai-completions`, `openai-responses`, or `anthropic-messages`. Other Pi model APIs, including `mistral-conversations`, require HTTPS or loopback HTTP because their requests bypass Relay's gateway. NeMo Fabric rejects unsupported remote HTTP APIs before session startup, including hosts listed in `insecure_http_model_hosts`.

```python
config.harness.settings["insecure_http_model_hosts"] = ["inference.internal", "10.0.0.10"]
```

Entries have no scheme, port, path, wildcard, brackets, or IPv6 zone identifier. DNS matching ignores case and a trailing dot. Each listed host may use custom ports and paths. NeMo Fabric writes explicit `[]` to revoke inherited trust and preserves omission when the setting is absent. System Relay configuration has higher priority and can enforce an empty list.

Relay strips authorization, API-key, cookie, custom credential headers, and middleware-added credentials before forwarding remote HTTP model requests, including model credentials supplied to Pi. Relay rejects conflicting upstream authorization configuration. Prompts and responses remain unencrypted. HTTPS is the default; this opt-in does not authorize MCP or observability endpoints, caller-selected destinations, or remote HTTP WebSockets.

## Tool guard

Pi advertises the versioned `tool_guard` descriptor profile and accepts normalized `tools.guard`. Initial coverage is local buffered SDK execution with explicit read/write tools and allow/block/trip verdicts. Unsupported modes, custom tools, user extensions and MCP are rejected. See the [public-report example](../../../examples/decision_models/tool_guard/README.md).

Trip is qualified for a dedicated local buffered Pi SDK runtime without retained native sessions. It blocks and latches tool admission, signals the owner, and stops the runtime; it does not guarantee termination of detached work. The terminal error preserves `tool_guard_trip` and confirmed or unknown shutdown evidence.
