<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Freehand Adapter Design

NVIDIA NeMo Fabric 0.8 adds Freehand as an experimental coding harness. Phase 1 provides the buffered lifecycle. Phase 2 adds explicit configuration for instructions, models, harness behavior, skills, MCP, and native tool access. The adapter targets `freehand-ai==0.1.2` on Linux or macOS with bash.

## Upstream Baseline and Fabric Policy

The baseline is Freehand's [v0.1.2 configuration guide](https://github.com/microsoft/FreeHand/blob/v0.1.2/docs/config.md) and [usage guide](https://github.com/microsoft/FreeHand/blob/v0.1.2/docs/usage.md), checked against the installed release source. Current `main` also documents newer behavior, including ACP, which this pin does not imply.

Fabric embeds the pinned native agent to retain a warm conversation. It bypasses the interactive/headless CLI frontends and supplies explicit configuration instead of importing user trust decisions, saved sign-ins, project instructions, or hooks. These are adapter policy choices, rather than missing Freehand capabilities.

The configuration below is a selected Fabric surface. Native controls such as `reasoning_effort`, `service_tier`, `context_window`, compaction, shell-environment filtering, and stream-specific retry controls are not yet exposed as Fabric configuration.

## Phase 1: Start, Invoke, Stop

- **Start** validates the configuration and creates a private Freehand session. It makes no model calls.
- **Invoke** submits a request to the retained native agent and returns a buffered result. Later invocations in the same runtime retain conversation history.
- **Stop** closes the agent and removes temporary configuration, transcripts, and call traces. It preserves the workspace.

Each runtime permits one active invocation. Fabric owns the invocation deadline; expiry aborts native work and requires a new runtime. Freehand owns its editable transcript without an additional adapter history cap; native model context limits still apply. When an artifact root is configured, each invocation retains a separate native transcript, journal and available lossless call-trace files before temporary session cleanup. Configuration and credential stores are excluded. Native evidence can contain task data; artifact-transfer budgets remain separate from native context management. Usage is reported per invocation, including available usage on failed runs. Missing counters and unreported costs remain unknown.

## Phase 2: Configuration

### 2.1 System Instructions

`instructions.system` supports `append` and `replace`. Append retains Freehand's bundled guidance; replace uses only the supplied text. Omitting instructions preserves the bundled prompt. Supplying instructions without a mode defaults to replace.

Instructions are applied at startup and remain stable across invocations. User text stays literal, including placeholder-like strings. The adapter does not automatically import global or project instruction files.

### 2.2 Models

Exactly one model is required. `provider` selects `openai-responses`, `openai-chat`, or `anthropic`; `model` identifies the served model. Authentication defaults to explicit `api_key_env`. Set `models.<name>.settings.auth="none"` for an unauthenticated OpenAI-compatible endpoint; no dummy key is needed and ambient credentials are ignored. Anthropic requires API-key authentication. Saved sign-in is not imported. Chat Completions also requires `base_url`; the other protocols have default endpoints.

`max_tokens` limits output per model request, including requests after tool execution. It is not a total invocation budget. Omission preserves native defaults. Chat Completions also accepts `temperature` from 0 to 2 and `top_p` from 0 to 1. Sampling overrides for Responses and Anthropic are rejected because pinned Freehand has no equivalent native mapping. Endpoint-specific model restrictions remain subject to provider validation.

`models.<name>.settings.reasoning_effort` passes a nonempty effort name through Freehand's native protocol mapping. Omission preserves the native default; the selected service validates model support without adapter downgrading. `settings.service_tier` selects a Responses processing tier; null or omission leaves it unspecified. Tier names pass through unchanged, with no fallback if the service rejects them. `settings.context_window` supplies positive token-count metadata to the native status meter and optional compaction; it does not enable compaction or impose an adapter history limit. `settings.stream` controls native model API streaming (enabled by default), while Fabric results remain buffered. Chat-only `settings.request_extra` forwards provider-specific JSON parameters. It cannot replace the model, conversation, tools or transport, or contradict explicitly configured normalized controls.

### 2.3 Harness Settings

`harness.settings` exposes native command/output defaults and retry controls: `bash_timeout_s`, `tool_output_max_chars`, `request_max_retries`, `stream_max_retries`, `stream_idle_timeout_ms`, `unbounded_connection_retries`, and `retry_budget_s`. Omission preserves native defaults; unknown settings fail startup. `shell_environment_policy` supports native inheritance, include/exclude patterns and explicit string assignments. The adapter preserves its private Freehand home; session path variables cannot be reassigned. This optional filter is not a sandbox. `compaction` exposes native opt-in summarization and token budgets, including per-model budget overrides. It is disabled by default; summary requests contribute to invocation usage.

The shell timeout is a default that a tool call can override. The output setting truncates the transcript view while native temporary files retain full output. The retry budget caps retry waits, not request duration. Fabric's deadline remains the overall time bound, and native unbounded connection retries remain enabled unless explicitly disabled.

### 2.4 Skills

`skills.paths` selects a SKILL.md file, a skill directory, or a folder of immediate skill directories. Paths resolve from the configuration base directory. Skill names fall back to the folder name, descriptions are optional, and later selections replace earlier skills with the same name, matching native behavior. Missing explicit paths fail startup; the adapter adds no skill count or name-length cap.

The adapter lists selected skills in the first user message. Freehand reads their files through bash when needed. Skills provide instructions, not lifecycle hooks. Ambient skill discovery and structured bundled-skill controls are not enabled.

### 2.5 MCP

`mcp.servers` supports stdio and streamable HTTP. Freehand discovers and calls MCP tools through native commands executed by bash. Server names and command usage appear in the conversation; individual MCP tools are not registered directly with the model API. Server configuration is fixed at runtime startup. Connections and tool discovery happen on demand; startup does not contact servers.

Stdio receives the configured command, arguments, environment, and workspace. HTTP receives the URL and headers. Native environment references support existing credentials. Each runtime owns its MCP configuration; stdio clients are scoped to commands, and persistent daemons are disabled.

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

Schemas validate the single-model requirement, provider-specific fields, bounded settings, and native tool names. Unsupported combinations fail explicitly. Service mode, cancellation, updates, cold resume, and native streaming remain unadvertised. The [complete descriptor](./freehand.fabric-adapter.json) is the source of truth.

## Validation

Deterministic tests cover configuration admission, provider requests, retained conversations, isolation, cleanup, failed results, and tool-policy enforcement. Live Nemotron Ultra checks cover code review with a skill, both MCP transports, a follow-up invocation, and disabled tools. The packaged Harbor calculator variant completes one trial with zero exceptions and reward 1.0 against the unchanged verifier. This smoke does not establish full-catalog or benchmark qualification.

Refer to the [adapter guide](./README.md), [code-review example](../../../examples/code_review_agent/README.md), and [Harbor calculator variant](../../../examples/harbor/calculator/README.md#freehand) for runnable configurations.

## Later Phases

- **Phase 3:** cancellation and steering.
- **Phase 4:** cold resume of persisted native sessions.
- **Phase 5:** native terminal and browser interfaces.
- **Phase 6:** deployment through the OpenShell ctl bridge.
- **Phase 7:** broader Harbor qualification beyond the calculator smoke.
- **Phase 8:** Relay observability.
- **Phase 9:** streaming and relay-backed event delivery.
