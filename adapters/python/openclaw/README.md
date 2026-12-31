<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NVIDIA NeMo Fabric OpenClaw Adapter

This adapter supports two lifecycle shapes:

- Managed runtime: Each NeMo Fabric runtime owns an isolated local OpenClaw
  Gateway. Use this shape for evaluation, benchmark runs using the Harbor framework, and other bounded jobs.
  The Gateway can also host the runtime's chat channels.
- Service: One prepared or attached Gateway serves multiple independent NeMo
  Fabric runtimes. OpenClaw chat channels run beside the NeMo Fabric runtime API and keep
  their own OpenClaw sessions.

NeMo Fabric-originated invocations use the Gateway's OpenAI-compatible Chat
Completions endpoint. Telegram and other channels connect directly to OpenClaw;
they do not pass through a NeMo Fabric runtime.

The following diagram shows multiple NeMo Fabric runtimes sharing one OpenClaw
Gateway while Telegram uses a separate channel path:

![OpenClaw service architecture with multiple NeMo Fabric runtimes and Telegram channels](../../../assets/OpenClaw%20Chat%20Channels.png)

## Install

Install the adapter in every NeMo Fabric environment:

```bash
pip install "nemo-fabric[openclaw]"
```

Install OpenClaw 2026.12.24 for managed runtimes and NeMo Fabric-owned services:

```bash
# Requires Node.js >=24.22.1 <25 or >=26.12.1, and npm 11.16+.
npm install --global openclaw@2026.12.24 --allow-scripts=openclaw
```

An attachment to a caller-owned Gateway does not require a local OpenClaw
executable. OpenClaw is not a Python dependency of the adapter. For managed or
prepared use, if `openclaw` is not in `PATH`, set
`harness.settings.openclaw_command` to the absolute path of the executable. A
bare command is resolved through `PATH`; a relative path containing a directory
is resolved from the NeMo Fabric base directory.

Managed runtimes and NeMo Fabric-owned services use temporary state by default. Set `runtime.keep_state=true` to retain the native Gateway home across restarts.

## Configuration

### Supported Normalized Configuration

The adapter supports normalized model configuration, replacement system
instructions, workspace, skills, tool policy, and MCP servers. Refer to the
[OpenClaw adapter descriptor](./openclaw.fabric-adapter.json) for the
authoritative field-level contract.

The adapter maps these fields into a generated `openclaw.json` before starting
the Gateway. A non-empty `tools.enabled` list maps to `tools.allow`, an empty
list maps to a wildcard `tools.deny` policy, and `tools.blocked` maps to
`tools.deny`. It uses a generated one-time token, loopback binding, and an
isolated OpenClaw state directory. Managed-runtime shutdown stops the Gateway and removes its temporary configuration. Retained native state remains available when `runtime.keep_state=true`.

OpenClaw connects MCP servers per session when a run starts. A server that
cannot be reached is skipped and the run continues with the tools of the
remaining servers; OpenClaw retries the server on a later run. After each
invocation of a managed runtime, the adapter reads OpenClaw's `tools.effective`
inventory for the session and reports the servers OpenClaw could not use under
`output.mcp.unavailable_servers` (`name`, `transport`, and a `reason` of
`failed` or `timed_out`). The adapter writes a warning to standard error the
first time a server is reported unavailable in a runtime. Error messages are
omitted because they can carry credentials, and OpenClaw does not expose an
error type. The report reflects the latest attempt, so a recovered server
disappears from later results. Reading the inventory runs one OpenClaw CLI command per invocation
when MCP servers are configured. Runtimes that connect to a prepared service
do not report MCP availability.

For custom providers, set `models.<role>.base_url`; the adapter generates an
OpenClaw custom provider using the `openai-completions` API adapter, or the
OpenClaw request adapter named by `models.<role>.api`, such as
`anthropic-messages`. Set `api_key_env` when that provider requires an API
key. `api` requires `base_url` and is unavailable when attaching to a
deployment-owned service.

Set `models.<role>.model` to the exact model ID the endpoint expects. Include the provider name if the name is part of the model ID. For example, with provider `nvidia`, use `nvidia/nemotron-3-ultra-550b-a55b` if the endpoint expects that ID. The adapter adds the configured provider when building OpenClaw's `agents.defaults.model.primary`.

If you added a provider prefix for NeMo Fabric to strip, remove that extra prefix from `models.<role>.model`. For example, with provider `openai` and an endpoint that serves `gpt-5.5`, change `openai/gpt-5.5` to `gpt-5.5`. Keeping the extra prefix can cause `openclaw_invalid_response`.

If that endpoint supports `stream_options.include_usage`, set
`models.<role>.settings.supports_usage_in_streaming` to `true`. This maps to
the model's native `compat.supportsUsageInStreaming` setting; it requests
usage from the model endpoint, separately from the Gateway's trailing usage
chunk. Set it to `false` for endpoints that reject streaming usage, or omit
it to retain OpenClaw's endpoint capability detection. This setting requires
`base_url` and is unavailable when attaching to a deployment-owned service.

OpenClaw 2026.9.4's Chat Completions Gateway can return aggregate usage or
fall back to the last model call, and synthesizes zero counters when usage
is missing. The response does not identify which source it used. The adapter
therefore leaves standard complete usage counters unknown and preserves the
reported counters under
`usage.extensions["nvidia.fabric.openclaw.usage_evidence.v1"].observed`, with
`scope_unverified` in `gaps`. Missing usage adds `missing_usage`; all-zero
observations add `zero_unverified`. These observations do not establish
complete accounting for retries, compaction, child agents, or background work.

### Skills

The adapter supports `skills.paths`, `skills.directories`, `skills.bundled`,
and `skills.duplicates`. `skills.paths` is unchanged: each path must be a
folder that holds `SKILL.md`, and is passed, resolved, to
`skills.load.extraDirs`. The mount, not NeMo Fabric, makes a skill read-only.
Each comment in this example names one setup; the whole list is the mixed
setup:

```yaml
skills:
  directories:
    # A folder, read-only: mount it read-only; every skill in it loads.
    - folder: /mnt/team-skills
    # Chosen skills, read-only: mount each skill read-only, one skill entry each.
    - skill: /mnt/release-review
    - skill: /mnt/incident-triage
    # A folder, read-write: skills written into it load at the next start.
    - folder: /mnt/agent-skills
  # Mixed: one list holds any of these; last_wins lets a later entry win.
  duplicates: last_wins
  bundled:
    include: [github, weather]
```

Skills the agent installs through OpenClaw itself don't go to a `directories`
folder, and are lost at stop until state is kept across restarts
([#578](https://github.com/NVIDIA/NeMo-Fabric/issues/578)); the
[OpenClaw guide](../../../docs/integrations/harness/openclaw/openclaw.mdx#skills)
says where they go.

At start, the adapter reads each skill's front matter with OpenClaw's own
parser, through the `node` that runs OpenClaw, and runs
`openclaw skills list` to confirm what loads.
[Configure Skills](../../../docs/integrations/harness/skills.mdx) describes
the fields, the common setups, start checks, the run report, and how OpenClaw
differs from other harnesses. The
[OpenClaw guide](../../../docs/integrations/harness/openclaw/openclaw.mdx#skills)
covers OpenClaw's skip reasons, what happens when the parser can't run,
precedence, and bundled-skill handling.

### Harness Settings

Only OpenClaw's default `openclaw` agent runtime is supported.
The following settings are specific to the OpenClaw adapter:

| Setting | Default | Description |
| --- | --- | --- |
| `openclaw_command` | `openclaw` | Executable name or path. |
| `agent_id` | `default` | Selected agent for SDK and managed native clients. |
| `channel_config` | None | OpenClaw-native `channels` and `bindings` for the Gateway of a managed runtime or a prepared service; refer to [Configure Chat Channels](#configure-chat-channels). Every binding must target `agent_id`. |
| `port_range` | Random available range | Inclusive consumer-allocated range with `start` and `end` fields; it must span at least 111 ports. |
| `interfaces.dashboard` | None | Serve the Control UI on a managed runtime, with an exact `port`, optional `enabled`, and `public_origins`; refer to the [dashboard guide](../../../docs/integrations/harness/openclaw/openclaw-dashboard.mdx). |
| `interfaces.terminal` | None | Attach the native terminal to the existing Gateway, without a separate port. Refer to the [terminal guide](../../../docs/integrations/harness/openclaw/openclaw-tui.mdx). |
| `startup_timeout_seconds` | `60` | One deadline for all of start, from checking the `openclaw` command to the Gateway becoming ready; at most 75 seconds. |
| `shutdown_timeout_seconds` | `15` | Graceful Gateway shutdown timeout. OpenClaw's descriptor allows 30 seconds for the complete adapter stop. Overrides must leave time for cleanup within that limit. Stop reports an error if the Gateway process is still running after cleanup. |
| `connect_timeout_seconds` | `10` | Local HTTP connection timeout. |
| `read_timeout_seconds` | None | Local HTTP response timeout. When unset, the invocation timeout bounds the response. |
| `relay_plugin_path` | None | Folder of an installed `nemo-relay-openclaw` 0.11.x package. Required when NeMo Relay telemetry is enabled; refer to [NeMo Relay Telemetry](#nemo-relay-telemetry). |
| `agents.defaults.compaction.memoryFlush.enabled` | OpenClaw native default | Pre-compaction memory flush turn. Compaction itself still runs. |
| `tools.exec.notifyOnExit` | OpenClaw native default | Notification when a backgrounded `exec` process exits. |
| `tools.toolSearch` | OpenClaw native default | Tool search for large tool catalogs. |
| `tools.codeMode` | OpenClaw native default | Code Mode, which can take precedence over tool search and exposes only `exec` and `wait`; do not combine it with blocking `exec`. |
| `tools.web.fetch.ssrfPolicy.allowRfc2544BenchmarkRange` | OpenClaw native default (blocked) | Lets `web_fetch`, `image`, and `pdf` connect to `198.18.0.0/15`; set it only behind a fake-IP proxy that owns the range and enforces its own destination policy. |
| `tools.web.fetch.ssrfPolicy.allowIpv6UniqueLocalRange` | OpenClaw native default (blocked) | The same opt-in for `fc00::/7`. |
| `plugins.bundled.entries.memory-core.config.dreaming.enabled` | OpenClaw native default | Scheduled dreaming in the `memory-core` plugin. |
| `plugins.bundled`, `plugins.external` | None | Plugins to turn on or off; refer to [Plugins](#plugins). |

The `agents` and `tools` settings use OpenClaw's native structure, and `plugins` maps onto it. The adapter merges only the fields you set into the generated `openclaw.json` for managed runtimes and prepared services, beside the generated `agents.defaults`, `tools.allow`, `tools.deny`, and adapter-owned plugin entries, without replacing generated keys. Omitting a field preserves the current behavior. `harness.settings.tools` is separate from the normalized top-level `tools.enabled` and `tools.blocked` selectors. Attached Gateways reject these settings. These controls do not stop context compaction or correlate concurrent sessions, and they do not enable NeMo Relay telemetry, which has its own [setting](#nemo-relay-telemetry); refer to [Native Gateway Controls](../../../docs/integrations/harness/openclaw/openclaw.mdx#native-gateway-controls).

Create and manage saved scheduled jobs with `openclaw automations`.

OpenClaw's [derived-port mapping](https://docs.openclaw.ai/gateway/multiple-gateways#port-mapping-derived) uses `base_port + 2` for browser control and allocates browser CDP ports from `base_port + 11` through `base_port + 110`. Set `port_range` when the consumer reserves a port range before configuring NeMo Fabric; the adapter selects a base whose complete derived footprint fits inside that range. The adapter verifies only that `base_port` and `base_port + 2` are available before startup. OpenClaw allocates the CDP ports on demand instead of reserving the complete range, so the adapter cannot guarantee that those ports will still be available when OpenClaw needs them. Keep the configured range reserved for the lifetime of the runtime when using OpenClaw browser features.

With native interfaces enabled, one Gateway owns all four client paths. A small adapter-owned plugin adds the configured instruction for the selected agent through the public `before_prompt_build` hook while preserving OpenClaw's native prompt and tool guidance. The plugin also loads when an enabled [chat channel](#configure-chat-channels) is configured, so channel turns receive the instruction. SDK requests omit duplicate instruction injection in that mode; SDK-only and service behavior are preserved. The existing `replace` mode selects the NeMo Fabric instruction without replacing OpenClaw's internal prompt. Model, workspace, tools, MCP, and skill configuration are shared; native responses remain native.

Startup verifies the loaded hook through an authenticated, model-free probe before publishing connection files. Missing, blocked, or mismatched hooks fail with `openclaw_shared_configuration_unavailable`. On OpenClaw 2026.11.13 and later, the plugin requires both `allowConversationAccess` and `allowPromptModification`.

After readiness, private `interfaces/gateway.json` discovery references `dashboard.token` or `gateway.token`. Terminal selection adds an executable `interfaces/terminal` and `terminal.running` marker; the marker is removed first on stop. The launcher uses private client configuration and an environment SecretRef, not token arguments. Terminal attachment currently requires POSIX. Pinned TUI `/quit` can use a native exit-code-130 fallback while the Gateway stays usable.

Refer to the [four-path architecture](../../../docs/integrations/harness/openclaw/openclaw.mdx) and [repeatable examples](../../../examples/interfaces/openclaw/README.md). Native OpenTelemetry is not supported. For NeMo Relay telemetry, refer to [NeMo Relay Telemetry](#nemo-relay-telemetry).

With native browser or terminal access or an enabled chat channel, runtime activity is `unknown`; healthy endpoints can still pass normalized checks. SDK invocation state alone cannot account for native work.

### Plugins

`harness.settings.plugins.bundled.entries` turns plugins that ship with OpenClaw on or off. `harness.settings.plugins.external` lists prepared plugin folders in `paths` and their plugins in `entries`. At start, every entry with `enabled: true` must be loaded by the Gateway. With `runtime.keep_state=true`, plugins the agent installs stay after a restart. Refer to [Plugins](../../../docs/integrations/harness/openclaw/openclaw.mdx#plugins).

### NeMo Relay Telemetry

The adapter records NeMo Relay telemetry through Relay's own OpenClaw plugin, the
`nemo-relay-openclaw` npm package with plugin ID `nemo-relay`. Install a 0.11.x
release, then point `relay_plugin_path` at the installed package folder.
Relative paths are resolved from the NeMo Fabric base directory.

```bash
npm install --prefix ./openclaw-relay nemo-relay-openclaw@0.11
```

```python
config.harness.settings["relay_plugin_path"] = (
    "./openclaw-relay/node_modules/nemo-relay-openclaw"
)
config.enable_relay(
    observability={
        "version": 4,
        "atif": {"enabled": True},
        "atof": {"enabled": True, "sinks": [{"type": "file"}]},
    }
)
```

When Relay is enabled, the adapter loads the plugin from `plugins.load.paths`
into the Gateway it owns and passes NeMo Fabric's resolved Relay configuration
to the plugin unchanged. It grants the plugin conversation hook access, which
the plugin needs to receive LLM and tool payloads. It does not add
`plugins.allow`, because an allowlist would block every plugin it doesn't name.
With `runtime.keep_state=true`, when the retained `plugins.json` already has a
`plugins.allow` list, NeMo Fabric adds `nemo-relay` to it while Relay is
enabled, as it does for every plugin it enables, and removes it once Relay is
disabled. Enabling Relay is the approval for the plugin and its conversation
access. When Relay is disabled, the generated configuration does not change.

Start fails before the Gateway starts when the setting is missing, the folder
is not a supported `nemo-relay-openclaw` release, another telemetry provider is
selected, or a user or project `nemo-relay/plugins.toml` would be merged into
the plugin's configuration. It fails with `openclaw_relay_plugin_conflict`
when the effective plugin settings would load anything besides the generated
`nemo-relay` entry, such as native `nemo-relay` settings kept in retained
runtime state or another copy of the plugin in a plugin path. A retained
`nemo-relay` setting that the generated entry would replace, such as
`hooks.allowConversationAccess: false`, also fails start, before the retained
settings are changed; `metadata.setting` names it. Operator policy
in `/etc/nemo-relay/plugins.toml`
is merged, as it is for NeMo Fabric's other Relay adapters. After the Gateway
is ready, start reads the plugin's `nemoRelay.status` method and fails with
`openclaw_relay_unavailable` unless the plugin is loaded and its configured
outputs are running. Without this check, a plugin whose Relay host fails would
leave the Gateway serving turns with no telemetry. A plugin warning, such as
merged operator policy, is logged and reported in `relay_runtime.status` with
its reason.

Exporters send OpenTelemetry and OpenInference spans while the Gateway runs.
Each invocation reports `relay_runtime` and `relay_artifacts` in `output`.
`relay_artifacts` lists files that are already written, such as ATOF and
OpenTelemetry file sinks. The plugin closes a Relay session, and writes its
ATIF trajectory, only when OpenClaw ends the session or the Gateway stops.
Warm turns of one runtime share one OpenClaw session, so ATIF is not part of
`relay_artifacts`. After the runtime stops, read the trajectory from
`./artifacts/relay/<runtime_id>/`; `atif.filename_template` names the file.
`relay_runtime.plugin_config_path` names a TOML copy of the plugin's Relay
configuration, which Harbor reads to find that trajectory after the runtime
stops.
When a managed runtime served SDK invocations, stop logs a warning if the
Gateway left no new trajectory, for example after a forced stop. Turns from
native clients only, and prepared services, are not checked. A long session that OpenClaw compacts may
produce more than one trajectory.

| Gateway | Relay behavior |
| --- | --- |
| Managed runtime, including native interfaces | Supported. The plugin observes the whole Gateway, so native dashboard and terminal turns are recorded too. |
| Prepared service | Supported. The plugin uses the service's Relay configuration, so output goes under `./artifacts/relay/<service_id>/`. Runtime session keys tell connected runtimes apart. |
| Runtime connected to a prepared service | Supported when the service has Relay enabled; otherwise start fails with `openclaw_relay_service_mismatch`. Invocations report `relay_runtime` without `relay_artifacts`. A runtime with Relay disabled can still connect to a service with Relay enabled, and the service's plugin records its turns. |
| Caller-owned Gateway | Rejected with `openclaw_relay_requires_managed_gateway`. NeMo Fabric can't load a plugin into a Gateway it doesn't own. |

The plugin's own limits apply. It rebuilds LLM spans from separate OpenClaw
hooks, so timing is best effort. It strips tool arguments and results by
default. It does not rewrite model requests, and NeMo Fabric's request and
invocation IDs are not added to the trajectory.

## Cold Resume

Set `runtime.keep_state=true` and configure `runtime.artifacts` to retain the native OpenClaw home. Save `runtime.session_ref` and pass that reference to select the same conversation after stopping the runtime:

```python
from nemo_fabric import Fabric, RunRequest

fabric = Fabric()
async with await fabric.start_runtime(config, base_dir=base_dir) as runtime:
    reference = runtime.session_ref
    await runtime.invoke(input="Remember the deployment checklist.")

async with await fabric.start_runtime(
    config, base_dir=base_dir, session_ref=reference
) as resumed:
    if resumed.recovery_warnings:
        # Inspect native and external state before acknowledging recovery.
        result = await resumed.invoke(
            request=RunRequest(
                input="Continue after inspection.", acknowledge_recovery=True
            )
        )
    else:
        result = await resumed.invoke(input="Continue the checklist.")
```

Omitting `session_ref` creates a fresh conversation, even when storage contains earlier conversations. The saved reference contains the native session UUID and adapter identity. Each replacement receives a new NeMo Fabric runtime ID. The Gateway loads conversation history through supported native session methods. NeMo Fabric sends only the new turn and never replays prior prompts or tool calls.

The retained home preserves native conversations, indexes, installed skills, caches, credentials, and channel state that OpenClaw stores there. Workspace memory files such as `MEMORY.md` and `memory/` remain in the configured workspace. Retain that workspace and any external native directories when replacing a sandbox. Generated configuration and Gateway authentication are recreated for each managed start. Protect and mount the complete retained storage root when replacing a sandbox. The reference must resolve within that storage. Missing sessions, changed native identity, and active native work fail startup. A native conversation reset can invalidate an older reference.

Retained session checks share one authenticated Gateway WebSocket connection per runtime. Model requests continue through the existing Chat Completions endpoint.

When a newly started managed Gateway finds an interrupted turn still marked as running, the adapter asks the Gateway to confirm that no work is active. The same conversation opens with a recovery warning. Connected service runtimes continue to reject sessions marked as active.

An interrupted turn can have unknown external effects. When native history cannot confirm completion, startup returns `recovery_warnings` and invocation requires `acknowledge_recovery=True` after inspection. Earlier work is never automatically retried. An invocation whose native completion cannot be confirmed reports `failed` with `session_recovery_required` and preserves the available response for inspection.

Gateway HTTP errors, provider failures, and request timeouts also require recovery acknowledgment before the next retained invocation, including within a live runtime. A failed response can follow tool execution or other external effects. Inspect the native session and external state before passing `acknowledge_recovery=True`.

NeMo Fabric retains known unresolved tool calls in its completion record. A gap in the Gateway's recent history window also requires recovery acknowledgment. New work can confirm completion after acknowledgment when its history remains visible.

Keep native session resets separate from SDK invocations. The adapter checks the native session UUID around history reads and before dispatch. A reset after the final check can still redirect a turn. The remaining dispatch race is tracked in [#638](https://github.com/NVIDIA/NeMo-Fabric/issues/638).

A prepared service keeps the Gateway and retained-state lock until release. Stopping a connected runtime closes that runtime's client. The service continues serving native chat channels. A retained namespace allows one connected runtime at a time. Failed Gateway cleanup retains ownership and can be retried before a replacement starts. Caller-owned attached services reject retained sessions because the current service reference cannot verify a native storage boundary.

With retention enabled, the dashboard token lives at `<state_dir>/interfaces/dashboard.token`, where `state_dir` is the retained home supplied by NeMo Fabric. Each managed start rotates the token and removes stale token material, including when the dashboard is disabled. The token is private and removed on stop. To remove retained data, stop all runtimes, release any owned service, then remove the selected retained home and its NeMo Fabric session metadata from the artifact storage.

## Gateway Health

Use `Fabric.check()` with a prepared or attached service handle to observe the Gateway before starting any NeMo Fabric runtimes. Gateway checks use the local SDK and the selected Gateway.

| Level | Native observation |
|---|---|
| `live` | `GET /healthz` returns the expected liveness response. |
| `active` | Authenticated `GET /v1/models` returns a valid model inventory. |
| `ready` | `GET /readyz` reports native Gateway readiness, including configured channel health. |

Requesting `ready` evaluates `live`, `active`, and `ready` in order under one deadline, stopping at the first nonpassing result. A configured channel failure can fail Gateway readiness while the first two levels pass. Native readiness follows OpenClaw's channel policies and can use cached observations.

Check an owned Gateway with the following code, or pass the handle returned by `attach_service()`:

```python
from nemo_fabric import CheckRequest, Fabric

fabric = Fabric()
async with await fabric.prepare_service(config, base_dir=base_dir) as service:
    report = await fabric.check(
        service=service.handle,
        request=CheckRequest(
            scope="service", service_id=service.service_id, level="ready"
        ),
    )
    print(report.outcome)
```

Checks can run while connected runtimes are invoking. Timeouts return `unknown/probe_timeout`. Release during a check returns `unknown/observation_changed`; checks after release return `unknown/service_unavailable`.

## Runtime Health

Use a Gateway service check before starting runtimes or to monitor a shared
Gateway that serves several runtimes. Use a runtime check after starting a
runtime to verify the selected agent and Chat Completions endpoint. A Gateway
can pass `active` while a runtime fails `active`: for example, the Gateway
returns a valid model inventory that no longer includes the runtime's selected
agent. Both `ready` checks include configured channel health.

Use runtime-scoped `Fabric.check()` to check the agent selected by a NeMo Fabric runtime. These checks support owned Gateways and runtimes connected to a prepared or attached service. The SDK uses the same request for local and OpenShell environments; OpenShell forwards the request through `fabric-agent-ctl check`.

| Level | Native evidence |
|---|---|
| `live` | `GET /healthz` returns the liveness response. An owned Gateway process is running. |
| `active` | `GET /startupz` confirms startup; authenticated `GET /v1/models` includes `openclaw/<agent_id>`; `GET /v1/chat/completions` returns the native `405` response with `Allow: POST`. |
| `ready` | `GET /readyz` returns HTTP 200 with `ready: true`, including configured channel health. |

The `GET /v1/chat/completions` check confirms that the Chat Completions endpoint is enabled. The model inventory can remain available through the Responses API when Chat Completions is disabled. Malformed native responses return `unknown/probe_error`; a missing selected agent or disabled request endpoint returns `failed/endpoint_unavailable`. An interface disabled after an invocation failure cannot pass `active`.

Check a runtime with the following code:

```python
from nemo_fabric import CheckRequest, Fabric

fabric = Fabric()
environment = await fabric.prepare_environment(config, base_dir=base_dir)
try:
    async with await fabric.start_runtime_in(
        config, environment, base_dir=base_dir
    ) as runtime:
        report = await fabric.check(
            environment=environment,
            request=CheckRequest(
                scope="runtime", runtime_id=runtime.runtime_id, level="ready"
            ),
        )
        print(report.outcome)
finally:
    await fabric.release_environment(environment)
```

Levels run in order under one deadline and stop at the first nonpassing result. A busy runtime can pass; a timeout returns `unknown/probe_timeout`. Reported runtime activity covers NeMo Fabric invocations. Stop or ownership changes invalidate observations.

## Use a NeMo Fabric-Owned Service

`prepare_service()` maps the normalized `FabricConfig` to `openclaw.json`,
starts one Gateway, and returns a process-local service handle. Starting a
runtime with that service creates a separate NeMo Fabric runtime and OpenClaw
session without starting another Gateway.

```python
from nemo_fabric import Fabric

fabric = Fabric()
async with await fabric.prepare_service(config, base_dir=base_dir) as service:
    async with await fabric.start_runtime(
        config,
        base_dir=base_dir,
        service=service,
    ) as runtime:
        result = await runtime.invoke(input="Review the workspace changes.")
```

`service.handle` contains sanitized identity and connection information. It
never contains the Gateway token or channel credentials. The following example
shows a sanitized service handle:

```json
{
  "service_id": "service-...",
  "service_binding": "fabric-service-binding-...",
  "adapter_id": "nvidia.fabric.openclaw",
  "service_type": "openclaw_gateway",
  "ownership": "fabric_owned",
  "connection": {
    "gateway_url": "http://127.0.0.1:18789",
    "agent_id": "default"
  },
  "metadata": {
    "openclaw_version": "2026.12.24"
  }
}
```

You can start multiple runtimes with the same service. Ephemeral runtimes use their `runtime_id` as the Chat Completions `user`. Retained runtimes select a native conversation through an explicit session key. Stop all connected runtimes before releasing the
service. NeMo Fabric rejects release while a connected runtime is active.

Service handles use a process-local registry. After the service is released, retained conversations can be opened by a new managed runtime or prepared service using the same storage and saved `SessionRef`. Service handles cannot be reconstructed after the NeMo Fabric process exits.

## Attach to a Caller-Owned Gateway

Use `attach_service()` when another deployment system starts and supervises
the Gateway. Supply an endpoint and the name of an environment variable that
contains the Gateway token. Do not put the token value in the reference.

```python
from nemo_fabric import Fabric
from nemo_fabric import ServiceReference

reference = ServiceReference.from_mapping(
    {
        "adapter_id": "nvidia.fabric.openclaw",
        "service_type": "openclaw_gateway",
        "connection": {
            "gateway_url": "https://openclaw.example.com",
            "gateway_token_env": "OPENCLAW_GATEWAY_TOKEN",
            "agent_id": "default",
        },
    }
)

fabric = Fabric()
async with await fabric.attach_service(config, reference) as service:
    async with await fabric.start_runtime(config, service=service) as runtime:
        result = await runtime.invoke(input="Review the workspace changes.")
```

The attached configuration can contain request-level model sampling and a
system instruction. Remove deployment-owned model endpoints, API-key
references, tools, MCP servers, skills, the OpenClaw command, channel
configuration, port range, startup or shutdown timeouts, and the native
`agents`, `tools`, and `plugins` harness settings because NeMo Fabric cannot
verify or apply those fields to an existing Gateway. Connection and read
timeouts and `agent_id` remain valid client-side settings. Releasing an
attachment closes only NeMo Fabric-owned clients and private connection material; it
does not stop the Gateway.

## Configure Chat Channels

`harness.settings.channel_config` adds OpenClaw-native `channels` and
`bindings` to the Gateway that NeMo Fabric starts. A managed runtime hosts the
channels on its own Gateway and stops them with the runtime. A prepared service
hosts them for the life of the service, independent of the runtimes that
connect to it, and stops them when the service is released. Settings apply only
when the Gateway starts: to change channels, credentials, or access rules,
restart the managed runtime or prepare the service again. An attached,
caller-owned Gateway rejects `channel_config`, but channels that the Gateway's
owner configured keep working.

NeMo Fabric passes the settings through with OpenClaw field names. It does not
add a cross-harness messaging schema. The settings include `dmPolicy`,
`allowFrom`, `groupPolicy`, `groupAllowFrom`, Telegram `groups` and `topics`,
Discord `guilds` with `users`, `roles`, and `channels`, Slack per-channel rules,
mention, reply, thread, and history settings, and `accounts`. The pinned
OpenClaw version validates the complete channel shape when the Gateway starts.
For field details, refer to the OpenClaw
[Telegram access](https://docs.openclaw.ai/channels/telegram/access-control),
[Discord access](https://docs.openclaw.ai/channels/discord/access-control),
and [Slack configuration](https://docs.openclaw.ai/channels/slack) guides.

Before start, NeMo Fabric checks the following:

- `channels` configures `telegram`, `discord`, `slack`, `msteams` (Microsoft
  Teams), or `openclaw-weixin` (WeChat), with optional shared `defaults`.
  Other channels are rejected. Use the canonical `openclaw-weixin` id, not its
  `weixin` or `wechat` aliases.
- Every credential field, such as `botToken`, `appToken`, `signingSecret`,
  `token`, or `appPassword`, is an environment reference
  `{"source": "env", "provider": "default", "id": "<NAME>"}`. Raw values,
  file or command references, `tokenFile`, and Discord
  `activities.clientSecret`, which OpenClaw accepts only as text, are
  rejected, so the configuration holds variable names, never secrets.
- Every enabled account has a credential source. An account reads each
  credential from its own settings, then from the channel root. OpenClaw's
  environment fallback (`TELEGRAM_BOT_TOKEN`, `DISCORD_BOT_TOKEN`,
  `SLACK_BOT_TOKEN`, `SLACK_APP_TOKEN`, `SLACK_USER_TOKEN`, and the
  `MSTEAMS_APP_ID`, `MSTEAMS_APP_PASSWORD`, and `MSTEAMS_TENANT_ID` variables)
  serves only the account whose id is `default`, even when `defaultAccount`
  names another account. A Slack account with `"postAs": "user"` needs
  `userToken` in place of `botToken`. An enabled channel needs at least one
  enabled account. For Telegram, Discord, and Slack, credentials on the channel
  root also start an implicit `default` account beside the named accounts,
  as OpenClaw does. For a Slack account in `"mode": "relay"`, that includes
  `relay.url`, `relay.authToken`, and `relay.gatewayId`, which an account can
  inherit from the root `relay`. Two enabled Telegram accounts can't use the
  same bot token: a named Telegram account without its own `botToken` uses the
  root token, which the implicit `default` account already owns. OpenClaw 2026.11.13 adds Teams `accounts`, which
  2026.9.34 rejects. A named Teams account needs its own `appId` and, unless
  it uses `"authType": "federated"`, its own `appPassword`; it doesn't inherit
  `legacyWebhook`. Every Teams account, federated or not, needs `tenantId`,
  which a named account can inherit from the channel root. A root `appId` or `appPassword` starts an implicit
  `default` account. A named account can't reference a native fallback
  variable such as `TELEGRAM_BOT_TOKEN`, which OpenClaw would also give to the
  `default` account. More generally, a native fallback variable can be
  referenced only by the root or `default` account of its own channel, and no
  credential can reference the `OPENCLAW_*` or `DO_NOT_TRACK` variables that
  NeMo Fabric sets for the Gateway.
- Account ids follow OpenClaw's normalization: OpenClaw trims and lowercases
  them. An id that already has only letters, digits, `_`, and `-`, starts with
  a letter or digit, and has at most 64 characters stays as it is, so
  `alerts-` keeps its trailing `-`. Any other id has each run of other
  characters replaced with one `-`, leading and trailing `-` dropped, and only
  its first 64 characters kept. So `alerts.east` and `alerts..east` both become
  `alerts-east`.
  Two account ids that normalize to the same id, or an id OpenClaw can't use,
  are rejected.
- Every binding, and every native `agentId` inside `channels` such as a
  Telegram topic route, targets `agent_id`. `defaultAccount` and each
  binding's `accountId` name an account OpenClaw creates: a configured account
  or the implicit `default` account. A binding can also use `"accountId": "*"`
  for every account, and WeChat bindings aren't checked, because WeChat
  account ids come from QR login.
- At start, every variable that an enabled channel or account reads is set in
  the runtime environment. That includes the native fallback variable for the
  `default` account without a reference. Disabled channels and accounts
  (`"enabled": false`) need no variables. A fallback variable that the
  configuration does not use is removed from the Gateway's environment, so an
  inherited `TELEGRAM_BOT_TOKEN` cannot start an extra bot account. For the
  same reason, the model's `api_key_env` cannot name such an unused fallback
  variable; start fails with `openclaw_invalid_configuration`.

NeMo Fabric passes variable values to the Gateway unchanged. A placeholder
that a sandbox resolves at its network boundary, such as an OpenShell
credential placeholder, therefore reaches OpenClaw as supplied.

After the Gateway starts, start waits until every enabled account of the
selected channels connects, as reported by the Gateway's native
`channels.status`. The check works whether or not NeMo Fabric clients use the
Gateway's HTTP API, and it shares the `startup_timeout_seconds` deadline.

| Code | Cause |
| --- | --- |
| `openclaw_channel_unavailable` | An account is blocked, unconfigured, not logged in, or cannot receive messages, such as after a rejected token. `metadata.accounts` lists each account with its native state and error, with supplied credential values redacted. |
| `openclaw_channel_start_timeout` | An account was still starting or disconnected at the deadline, or the Gateway didn't report a configured account or any account of a channel. Retryable. |
| `openclaw_channel_status_unavailable` | The Gateway rejected the status request or never answered it. Retryable. |

Channel ingress opens when the Gateway starts, before start completes. An
account that connects first can run turns while start still waits for another
account, so a failed start doesn't guarantee that no channel turn ran. Start
checks the NeMo Fabric instruction hook before it waits on channels, but a turn
that arrives before that check can still run without the instruction when the
hook is missing or blocked. Start then fails with
`openclaw_shared_configuration_unavailable`.

Telegram ships with OpenClaw. Discord, Slack, Teams, and WeChat use OpenClaw
plugin packages (`@openclaw/discord`, `@openclaw/slack`, `@openclaw/msteams`,
and `@tencent-weixin/openclaw-weixin`) when the installed OpenClaw build does
not bundle them. Prepare the package in the image or a mounted folder, then
load it through [`plugins.external`](#plugins). NeMo Fabric does not install
packages.

Channels that receive HTTP callbacks, such as Slack in `http` mode or Telegram
with `webhookUrl`, are served on the managed Gateway's loopback port, which
start selects within `port_range`. Prefer modes without inbound callbacks, such
as Slack socket mode and Telegram polling, unless the deployment routes the
public callback URL to that port.

Teams receives Bot Framework callbacks over HTTP. The managed Gateway binds to
loopback on a selected port, so the Teams example sets the native
`legacyWebhook` listener to the fixed loopback endpoint `127.0.0.1:3978`. The
deployment supplies the public HTTPS route to that listener, for example
through an ingress or a tunnel, and must forward Microsoft's `Authorization`
header unchanged. NeMo Fabric keeps that listener on loopback: a
`legacyWebhook` without `host` gets `127.0.0.1`, and on OpenClaw 2026.9.34,
which otherwise listens on port 3978 on all interfaces when `legacyWebhook` is
unset, the adapter sets `127.0.0.1:3978`. To listen more broadly, set `host`
explicitly; `legacyWebhook: false` turns the listener off. OpenClaw 2026.11.13
opens no separate listener unless `legacyWebhook` is set. NeMo Fabric picks the
Gateway port but not this listener port: give each Teams-enabled runtime that
shares a host or network namespace its own `legacyWebhook.port` and ingress
route.

WeChat accounts come from QR login, which Tencent's plugin stores in the
OpenClaw state directory, not from environment variables. Run the runtime with
`runtime.keep_state=true`, and log in once against its retained home, the
`state_dir` that NeMo Fabric supplies:

```bash
OPENCLAW_STATE_DIR=<retained-home> \
OPENCLAW_CONFIG_PATH=<config-that-loads-the-plugin> \
  openclaw channels login --channel openclaw-weixin
```

Without `OPENCLAW_STATE_DIR`, the plugin saves the account under
`~/.openclaw`, where the runtime doesn't look. The configuration only needs to
load Tencent's plugin. The command runs locally and doesn't need a running
Gateway. Start the runtime after the login. Start fails with
`openclaw_channel_unavailable` or `openclaw_channel_start_timeout` until a
logged-in account connects. Plugin
version 2.4.8 does not enforce `dmPolicy` or OpenClaw pairing; refer to the
OpenClaw [WeChat](https://docs.openclaw.ai/channels/wechat) guide for its
access-control limits.

Channel conversations are OpenClaw sessions, separate from the sessions that
NeMo Fabric invocations use, so they never share history with SDK calls. By
default, OpenClaw's `session.dmScope` is `main`: direct messages from every
sender and channel share the agent's main session. For a bot that several
people message, set a per-sender scope on the binding, for example
`"session": {"dmScope": "per-channel-peer"}`, as the examples do. Account
allowlists decide who can message the bot; they don't keep one sender's history
out of another sender's turns.

Channel turns don't pass through NeMo Fabric. They produce no `RunResult` and
no NeMo Fabric usage or cost reporting, and runtime activity reads `unknown`
while a channel is enabled. NeMo Relay's OpenClaw plugin runs inside the
Gateway, but recording of channel turns in its trajectory hasn't been
verified.

Each example below is complete `harness.settings` content. The pinned OpenClaw
version accepts the Telegram, Discord, Slack, and Teams examples; the WeChat
example also needs Tencent's plugin loaded:

| Channel | Example | Variables |
| --- | --- | --- |
| Telegram | [`examples/channels/telegram.json`](examples/channels/telegram.json) | `TELEGRAM_BOT_TOKEN`, `TELEGRAM_ALERTS_BOT_TOKEN` |
| Discord | [`examples/channels/discord.json`](examples/channels/discord.json) | `DISCORD_BOT_TOKEN`, `DISCORD_SUPPORT_BOT_TOKEN` |
| Slack | [`examples/channels/slack.json`](examples/channels/slack.json) | `SLACK_BOT_TOKEN`, `SLACK_APP_TOKEN`, `SLACK_OPS_BOT_TOKEN`, `SLACK_OPS_SIGNING_SECRET` |
| Microsoft Teams | [`examples/channels/msteams.json`](examples/channels/msteams.json) | `MSTEAMS_APP_PASSWORD` |
| WeChat | [`examples/channels/wechat.json`](examples/channels/wechat.json) | None; uses retained QR login state |

To use an example, export its variables in the environment that starts NeMo
Fabric, then load the example into the harness settings. The path below is
relative to the repository root:

```bash
export TELEGRAM_BOT_TOKEN="<default-bot-token>"
export TELEGRAM_ALERTS_BOT_TOKEN="<alerts-bot-token>"
```

```python
import json
from pathlib import Path

settings = json.loads(Path("adapters/python/openclaw/examples/channels/telegram.json").read_text())
config.harness.settings.update(settings)
```

For example, the Telegram example routes two bot accounts to the configured
agent. It restricts direct messages and one forum group to listed senders:

```json
{
  "channels": {
    "telegram": {
      "botToken": {"source": "env", "provider": "default", "id": "TELEGRAM_BOT_TOKEN"},
      "dmPolicy": "allowlist",
      "allowFrom": ["tg:123456789"],
      "groupPolicy": "allowlist",
      "groupAllowFrom": ["tg:123456789"],
      "groups": {"-1001234567890": {"requireMention": true}},
      "accounts": {
        "alerts": {
          "botToken": {"source": "env", "provider": "default", "id": "TELEGRAM_ALERTS_BOT_TOKEN"},
          "dmPolicy": "allowlist",
          "allowFrom": ["tg:987654321"]
        }
      }
    }
  },
  "bindings": [
    {"agentId": "default", "match": {"channel": "telegram", "accountId": "*"},
     "session": {"dmScope": "per-channel-peer"}}
  ]
}
```

Channel messages create OpenClaw-owned sessions. They continue without a NeMo
Fabric invocation for as long as the Gateway runs. NeMo Fabric runtimes on the
same Gateway use separate sessions through Chat Completions. OpenClaw reads
the configuration when the Gateway starts. To change channels, stop and start
the managed runtime or the prepared service. With `runtime.keep_state=true`,
OpenClaw keeps pairing approvals and other channel state in the retained home
across restarts.

## Cleanup

The adapter runs the Gateway in an isolated process group, continuously checks
its startup endpoint, and forwards `SIGINT` and `SIGTERM` on POSIX systems.
On Linux, the adapter uses `setpriv --pdeathsig SIGTERM` when `setpriv` is
available and can run, so that the kernel signals the Gateway after abrupt
adapter termination. A sandbox that forbids applying capabilities, such as an
OpenShell sandbox, makes `setpriv` fail; the adapter then starts the Gateway
without it. Windows uses a kill-on-close Job Object for the Gateway process
tree. Without `setpriv`, Linux has the same catchable-signal protection as
macOS but cannot handle `SIGKILL`.

## Test the Service Lifecycle

Run these commands from the repository root. Install the supported OpenClaw
version first as described in [Install](#install).

Run the adapter and service tests:

```bash
uv run pytest tests/adapters/test_openclaw.py
cargo test -p nemo-fabric-core service_hosts_share_across_runtimes_and_require_ordered_release
```

Run the code-review example with one Gateway and two NeMo Fabric runtimes:

```bash
export NVIDIA_API_KEY="<your-key>"
uv run python -m examples.code_review_agent \
  --variant openclaw \
  --service \
  --runtime-count 2 \
  --input "Review the workspace changes."
```

For a live Telegram check, export the bot token and supply your numeric Telegram
user ID. Telegram is available as soon as the service starts and remains
available while the Fabric runtimes run. After their invocations finish, the
example keeps only the Gateway service alive for two more minutes:

```bash
export TELEGRAM_BOT_TOKEN="<your-token>"

uv run python -m examples.code_review_agent \
  --variant openclaw \
  --service \
  --runtime-count 2 \
  --telegram-token-env TELEGRAM_BOT_TOKEN \
  --telegram-allow-from "<your-numeric-user-id>" \
  --service-duration-seconds 120 \
  --input "Review the workspace changes."
```

When the example reports that the Telegram channel is active, open a direct
chat with the bot, send `/start` if this is your first interaction, and then
send a message. You do not need to wait for the Fabric runtimes to stop. To
specifically verify that Telegram is independent of those runtimes, send
another message after the example reports that they have stopped and before
the displayed service-only interval expires. The command prints its final JSON
output after the Gateway and channel stop at the end of that interval.

For Harbor, use managed mode so the Gateway and agent tools share the task
workspace, as shown in the
[calculator example](../../../examples/harbor/calculator/README.md#4-openclaw).

Software evidence forwards the version returned by existing startup/service checks; it adds no request. Shared-service runtimes retain the service's original capture time when the reported version is unchanged. The reported service version describes OpenClaw only; it does not establish a complete remote installation inventory. Set `FabricConfig.provenance.enabled=false` before initialization to skip provenance collection.

## OpenClaw 2026.9.34

The adapter also supports OpenClaw 2026.9.34. On this release, set `agents.defaults.heartbeat.every` to control recurring heartbeat turns. The interval requires units, such as `30m` or `1h30m`. Set `0m` to disable the recurring cadence; event-driven turns remain enabled.

```yaml
harness:
  adapter_id: nvidia.fabric.openclaw
  settings:
    agents:
      defaults:
        heartbeat:
          every: 0m
```
