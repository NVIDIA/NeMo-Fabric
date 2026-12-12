<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Freehand Adapter Design

NVIDIA NeMo Fabric 0.8 adds Freehand as an experimental coding harness. Phase 1 provides the buffered lifecycle. Phase 2 adds explicit configuration for instructions, models, harness behavior, skills, MCP, and native tool access. Phase 3 runs the same adapter inside OpenShell through the command bridge. Phase 4 adds packaged Harbor profiles and qualification. The adapter targets `freehand-ai==0.1.2` on Linux or macOS with bash; the OpenShell launcher currently requires Linux. These implementation notes will receive a separate design review after qualification.

## Upstream Baseline and NeMo Fabric Policy

NeMo Fabric packages install the adapter without a FreeHand dependency. Users supply a separately installed harness; startup checks compatibility before creating session state. Only version 0.1.2 is currently qualified. Example OpenShell and Harbor image builds install that release explicitly; their harness installation is separate from NeMo Fabric wheel metadata.

The baseline is Freehand's [v0.1.2 configuration guide](https://github.com/microsoft/FreeHand/blob/v0.1.2/docs/config.md) and [usage guide](https://github.com/microsoft/FreeHand/blob/v0.1.2/docs/usage.md), checked against the installed release source. Current `main` also documents newer behavior, including ACP, which this pin does not imply.

NeMo Fabric embeds the pinned native agent to retain a warm conversation. It bypasses the interactive/headless CLI frontends and supplies explicit configuration instead of importing user trust decisions, saved sign-ins, project instructions, or hooks. These are adapter policy choices, rather than missing Freehand capabilities.

The configuration below is a selected NeMo Fabric surface. Native model, context, retry and environment controls are mapped explicitly. Frontend account profiles, ambient project discovery and hooks are not imported; other unmapped controls retain their native defaults.

### Native HTTP Credential Boundary

FreeHand 0.1.2's urllib clients do not scope credential headers across redirects by default. The adapter guards the existing model HTTP clients while retaining FreeHand's socket tracking and cancellation. Chat Completions and Responses use the guarded native opener; the Anthropic SDK checks the configured origin before every request, including redirects carrying its `x-api-key` header. It rejects credential-bearing redirects to another origin, including a scheme or port change. Direct startup and descriptor admission require HTTPS for credentialed remote model endpoints; canonical loopback HTTP remains supported for local clients/proxies. Credentialed loopback HTTP must connect directly: the urllib routes bypass environment proxies, and the Anthropic route rejects a proxy-selected connection. Explicit no-auth mode requires an endpoint and preserves unauthenticated HTTP, including FreeHand’s native session-affinity headers. Caller-configured MCP headers remain subject to the credential policy regardless of their names. Whole-value environment references in model and HTTP MCP URLs remain late-bound; the resolved endpoint is checked at startup.

For command-based MCP, the advertised command delegates to FreeHand's native CLI through `nemo_fabric_adapters.freehand.mcp_cli`. That short-lived process installs the same HTTP credential policy, including for dynamically configured servers. Initial HTTP MCP configuration with custom headers requires HTTPS outside canonical loopback. This does not introduce an MCP tool catalog or per-server tool allowlist. Native MCP commands can still modify the private configuration. Arbitrary bash networking and a raw upstream CLI invocation remain subject to the environment's network policy rather than an adapter sandbox. The supplied OpenShell provider profile targets HTTPS and supplies shadow credentials; custom profiles must secure the external credential-bearing hop.


## Phase 1: Start, Invoke, Stop

- **Start** validates the configuration and creates a private Freehand session. It makes no model calls.
- **Invoke** submits a request to the retained native agent and returns a buffered result. Later invocations in the same runtime retain conversation history.
- **Stop** closes the agent and removes temporary configuration, transcripts, and call traces. It preserves the workspace.

Each runtime permits one active invocation. NeMo Fabric owns the invocation deadline; expiry aborts native work and requires a new runtime. Freehand owns its editable transcript without an additional adapter history cap; native model context limits still apply. Set `harness.settings.capture_native_artifacts=true` and configure an artifact root to retain a separate native transcript, journal and available lossless call-trace files for each invocation before temporary session cleanup. Capture is disabled by default so optional diagnostic files do not consume artifact-transfer budgets during ordinary execution. Configuration and credential stores are excluded. Capture failures are reported in the `native_artifact_errors` result extension (public SDK: `result.metadata["adapter"]`) without discarding the model result. Capture runs outside the event loop and uses explicit export budgets: `native_artifact_max_bytes` (default 64 MiB per invocation) and `native_artifact_timeout_s` (default ten seconds, bounded by the remaining invocation deadline). Byte checks precede copying, and time/size checks run between bounded I/O chunks. A failed or over-budget copy is removed, rather than exposed as a truncated artifact. An independent asynchronous capture deadline preserves the completed model result even if filesystem I/O stalls; a pending export suppresses additional export workers. The worker observes cancellation between chunks and removes a partial copy when the blocked I/O returns. These budgets constrain only optional exports, never the native conversation or transcript. An invocation rejected before native submission exports no prior-turn evidence. Native evidence can contain task data; artifact-transfer budgets remain separate from native context management. Usage is reported per invocation, including available usage on failed runs. Missing counters and unreported costs remain unknown.

## Phase 2: Configuration

### 2.1 System Instructions

`instructions.system` supports `append` and `replace`. Append retains Freehand's bundled guidance; replace uses only the supplied text. Omitting instructions preserves the bundled prompt. Supplying instructions without a mode defaults to replace.

Instructions are applied at startup and remain stable across invocations. User text stays literal, including placeholder-like strings. The adapter does not automatically import global or project instruction files.

### 2.2 Models

Exactly one model is required. `provider` selects `openai-responses`, `openai-chat`, or `anthropic`; `model` identifies the served model. Authentication defaults to explicit `api_key_env`. Set `models.<name>.settings.auth="none"` for an unauthenticated OpenAI-compatible endpoint; no dummy key is needed and ambient credentials are ignored. Anthropic requires API-key authentication. Saved sign-in is not imported. Chat Completions also requires `base_url`; the other protocols have default endpoints.

`max_tokens` limits output per model request, including requests after tool execution. It is not a total invocation budget. Omission preserves native defaults. Chat Completions also accepts `temperature` from 0 to 2 and `top_p` from 0 to 1. Sampling overrides for Responses and Anthropic are rejected because pinned Freehand has no equivalent native mapping. Endpoint-specific model restrictions remain subject to provider validation.

`models.<name>.settings.reasoning_effort` passes a nonempty effort name through Freehand's native protocol mapping. Omission preserves the native default; the selected service validates model support without adapter downgrading. `settings.service_tier` selects a Responses processing tier; null or omission leaves it unspecified. Tier names pass through unchanged, with no fallback if the service rejects them. `settings.context_window` supplies positive token-count metadata to the native status meter and optional compaction; it does not enable compaction or impose an adapter history limit. `settings.stream` controls native model API streaming (enabled by default), while NeMo Fabric results remain buffered. Chat-only `settings.request_extra` forwards provider-specific JSON parameters. It cannot replace the model, conversation, tools or transport, or contradict explicitly configured normalized controls.

### 2.3 Harness Settings

`harness.settings` exposes native command/output defaults and retry controls: `bash_timeout_s`, `tool_output_max_chars`, `request_max_retries`, `stream_max_retries`, `stream_idle_timeout_ms`, `unbounded_connection_retries`, and `retry_budget_s`. Omission preserves native defaults; unknown settings fail startup. `shell_environment_policy` supports native inheritance, include/exclude patterns and explicit string assignments. The adapter preserves its private Freehand home; session path variables cannot be reassigned. This optional filter is not a sandbox. `compaction` exposes native opt-in summarization and token budgets, including per-model budget overrides. It is disabled by default; summary requests contribute to invocation usage.

The shell timeout is a default that a tool call can override. The output setting truncates the transcript view while native temporary files retain full output. The retry budget caps retry waits, not request duration. NeMo Fabric's deadline remains the overall time bound, and native unbounded connection retries remain enabled unless explicitly disabled.

### 2.4 Skills

`skills.paths` selects a SKILL.md file, a skill directory, or a folder of immediate skill directories. Paths resolve from the configuration base directory. Skill names fall back to the folder name, descriptions are optional, and later selections replace earlier skills with the same name, matching native behavior. Missing explicit paths fail startup; the adapter adds no skill count or name-length cap.

The adapter lists selected skills in the first user message. Freehand reads their files through bash when needed. Skills provide instructions, not lifecycle hooks. Ambient skill discovery and structured bundled-skill controls are not enabled.

### 2.5 MCP

`mcp.servers` supports stdio and streamable HTTP. Freehand discovers and calls MCP tools through native commands executed by bash. Server names and command usage appear in the conversation; individual MCP tools are not registered directly with the model API. NeMo Fabric supplies the initial server configuration at runtime startup. Connections and tool discovery happen on demand; startup does not contact servers. Native commands can change the private server configuration within the environment policy; NeMo Fabric does not expose a live configuration-update API.

Stdio receives the configured command, arguments, environment, and workspace. HTTP receives the URL and headers. Native environment references support existing credentials. Each runtime owns its MCP configuration; the supplied stdio configuration uses clients scoped to commands, without an adapter-managed persistent daemon.

MCP scope covers server configuration only. Per-server `allowed_tools` and `blocked_tools` are rejected, and the descriptor does not advertise `mcp.tool_filters`. Managed OAuth/service-account modes are also rejected. They are not advertised as supported behavior through unrestricted command access.

### 2.6 Native Tool Policy

Freehand exposes one native tool: `bash`. `tools.enabled: ["bash"]` permits it; `tools.enabled: []` or `tools.blocked: ["bash"]` disables it. Disabled bash is hidden from model requests and denied again at execution, including forced calls. Unknown tool names and custom tool definitions are rejected.

Disabling bash also prevents MCP commands and skill-file reads. Allowing bash permits arbitrary shell commands and inherits the command environment by default. This policy does not provide command-level filtering or a read-only sandbox; use process or container isolation for workspace security.

## Adapter Descriptor

The descriptor advertises the implemented configuration surface:

```json
{
  "config": {
    "accepts": [
      "models", "models.base_url", "models.temperature",
      "models.top_p", "models.max_tokens", "instructions.system",
      "runtime.max_turns", "skills", "mcp",
      "tools.enabled", "tools.blocked"
    ],
    "system_instruction_modes": ["replace", "append"]
  }
}
```

Schemas validate the single-model requirement, provider-specific fields, native setting types, and native tool names. Unsupported combinations fail explicitly. Service mode, cancellation, updates, cold resume, and NeMo Fabric event streaming remain unadvertised. The [complete descriptor](./freehand.fabric-adapter.json) is the source of truth.

## Validation

Deterministic tests cover configuration admission, provider requests, retained conversations, isolation, cleanup, failed results, and tool-policy enforcement. Live Nemotron Ultra checks cover code review with a skill, both MCP transports, a follow-up invocation, and disabled tools. The packaged Harbor calculator variant completes one trial with zero exceptions and reward 1.0 against the unchanged verifier. This smoke does not establish full-catalog or benchmark qualification.

Refer to the [adapter guide](./README.md), [code-review example](../../../examples/code_review_agent/README.md), and [Harbor calculator variant](../../../examples/harbor/calculator/README.md#freehand) for runnable configurations.

## Phase 3: OpenShell Command Bridge

The host SDK prepares or attaches to an OpenShell environment and sends start, invoke and stop through `fabric-agent-ctl`. Freehand, bash, MCP clients and the editable transcript stay inside that environment. The task image contains the pinned harness and adapter; skills and MCP paths refer to task-visible files. Environment policy controls filesystem and network access while native task execution stays unchanged.

NeMo Fabric-owned release deletes the sandbox; caller-owned release detaches. The buffered host bridge reports `runtime_busy` if stop races an active invocation. Stop can retry after the invocation finishes; explicit total deadlines remain supported. User-directed interruption stays in the later cancellation phase.

## Phase 4: Harbor Testing

The packaged calculator and SWE-Bench profiles exercise Harbor's task environment with the same adapter. The standard qualification gate selects Freehand through the SDK bridge, preserves the catalog denominator and checks installation identity, result transport, usage and verifier evidence. Native execution artifacts survive runtime cleanup. Harbor qualification and OpenShell qualification cover separate environment paths; the agent and verifier must share Harbor's task workspace.

Harbor owns the canonical `FabricAgent`; the copy in NeMo Fabric stages integration changes. Current FreeHand qualification uses that staged copy. The narrow allowance for nonsecret `models.<name>.settings.auth` values must be upstreamed to Harbor, and Harbor's `fabric` extra must admit qualified NeMo Fabric 0.8 packages. Canonical Harbor qualification remains pending; the staged results do not establish its compatibility.

## Later Phases

- **Phase 5:** Relay trajectories, including ATOF and ATIF.
- **Phase 6:** NeMo Fabric event streaming through Relay.
- **Phase 7:** cancellation and steering.
- **Phase 8:** cold resume of persisted native sessions.
- **Phase 9:** native terminal and browser interfaces.
