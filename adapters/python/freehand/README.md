<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Freehand Adapter for NVIDIA NeMo Fabric

Run Microsoft Freehand 0.1.2 through the buffered NeMo Fabric lifecycle. One runtime owns one temporary native session and retains its conversation across ordered invocations.

The [phase-1 through phase-4 implementation notes](./DESIGN.md) describes scope, configuration behavior, and the later roadmap.

## Installation

Install the runtime and adapter, then install the supported FreeHand release separately in the adapter environment:

```bash
pip install 'nemo-fabric[freehand]'
pip install 'freehand-ai==0.1.2'
```

For a separate adapter environment, install `nemo-fabric-adapters-freehand` and FreeHand there, then set `ADAPTER_PYTHON` to its interpreter. NeMo Fabric packages do not install or upgrade FreeHand and provide no `harness` or `full` extra for this adapter. Startup requires the qualified `freehand-ai==0.1.2` installation and reports missing or unsupported versions before creating a session. Example OpenShell and Harbor images install the harness explicitly during their build.

Freehand requires POSIX bash on Linux or macOS. Use WSL for Windows execution.

## Start, Invoke, and Stop

Set `MODEL_API_KEY` in the adapter environment, then run the following Python example from the repository root or an installed SDK environment:

```python
import asyncio
from nemo_fabric import (
    EnvironmentConfig, Fabric, FabricConfig, HarnessConfig,
    MetadataConfig, ModelConfig, RuntimeConfig,
)

async def main():
    config = FabricConfig(
        metadata=MetadataConfig(name="freehand"),
        harness=HarnessConfig(adapter_id="nvidia.fabric.freehand"),
        models={"default": ModelConfig(
            provider="openai-responses",
            model="gpt-5.4",
            api_key_env="MODEL_API_KEY",
        )},
        environment=EnvironmentConfig(provider="local", workspace="."),
        runtime=RuntimeConfig(max_turns=20, timeout_seconds=120),
    )
    async with await Fabric().start_runtime(config) as runtime:
        await runtime.invoke(input="Remember that the project codename is Bluebird.")
        result = await runtime.invoke(input="What is the project codename?")
        print(result.status, result.output)

asyncio.run(main())
```

Startup initializes the native agent without inference. Each invocation uses `Agent.submit()` on the retained agent. Successful output has the shape `{"response": "..."}`. Stop releases the agent and deletes its temporary session and sibling call trace, including after partial startup. The configured workspace is preserved.

## Supported Configuration

| Setting | Behavior |
| --- | --- |
| `models` | Exactly one model; preserve its model ID unchanged. |
| Model `provider` | `openai-responses`, `openai-chat`, or `anthropic`; these values select Freehand's native API protocol. |
| Model `base_url` | Optional for Responses and Anthropic; required for `openai-chat`. Include the API version expected by the endpoint. |
| Model `api_key_env` | Environment-variable name for API-key mode. Explicit `models.<name>.settings.auth="none"` omits authentication for OpenAI-compatible endpoints; saved credentials are never used. |
| Model `max_tokens` | Positive output-token limit per model request. Omission preserves native defaults. |
| `instructions.system` | Replace the bundled prompt or append literal instructions after it. Omission preserves the bundled prompt. |
| `runtime.max_turns` | Maximum loop iterations per invocation. Omission retains Freehand's 1,000-iteration default. |
| `runtime.timeout_seconds` | NeMo Fabric's total invocation deadline. Expiry aborts native work and requires a new runtime. |
| `environment.workspace` | Existing working directory for native shell commands. |

The adapter rejects registered workflows and custom tool definitions. It does not load the user's project instruction files or attach user lifecycle hooks. Calls default to API-key authentication. Explicit `models.<name>.settings.auth="none"` selects an unauthenticated OpenAI-compatible endpoint without a dummy key or ambient credential lookup. Anthropic requires an API key; interactive sign-in remains outside this adapter's scope.

## System Instructions (Phase 2.1)

Configure `instructions.system` before starting a runtime. `append` retains Freehand's bundled runtime guidance and adds the supplied text after it; `replace` uses only the supplied text. When the instruction is present and its mode is omitted, NeMo Fabric defaults to `replace`.

The following configuration preserves Freehand's prompt and adds a review policy:

```python
from nemo_fabric import InstructionConfig, InstructionsConfig

config.instructions = InstructionsConfig(
    system=InstructionConfig(
        content="Review correctness risks and cite the relevant file and line.",
        mode="append",
    )
)
```

Instructions are applied once at startup and remain unchanged across warm invocations. User text is literal, including strings such as `{transcript_path}` and `{image_part}`; those placeholders are expanded only in Freehand's bundled prompt. Each runtime owns its prompt and does not import instructions from the user's global Freehand home or project instruction files. Native interfaces and live configuration updates remain deferred.

## Models (Phase 2.2)

Set `models.<name>.max_tokens` to limit output tokens per model request, including requests after tool execution. The adapter maps it to Freehand’s native `max_output_tokens`; Freehand selects the appropriate Responses, Chat Completions, or Anthropic request field. This is separate from `runtime.max_turns` and is not a total invocation budget. Omission preserves native defaults; endpoint-specific limits are validated by the provider.

The code-review example sets a 4,096-token limit. Chat Completions supports `temperature` from 0 to 2 and `top_p` from 0 to 1. Responses and Anthropic sampling overrides are rejected because pinned Freehand has no native mapping. Supported native model settings are described below; other fields fail validation.

`models.<name>.settings.reasoning_effort` passes a nonempty effort name through Freehand's native protocol mapping. Omission preserves the native default; the selected service validates model support without adapter downgrading. `settings.service_tier` selects a Responses processing tier; null or omission leaves it unspecified. Tier names pass through unchanged, with no fallback if the service rejects them. `settings.context_window` supplies positive token-count metadata to the native status meter and optional compaction; it does not enable compaction or impose an adapter history limit. `settings.stream` controls native model API streaming (enabled by default), while NeMo Fabric results remain buffered. Chat-only `settings.request_extra` forwards provider-specific JSON parameters. It cannot replace the model, conversation, tools or transport, or contradict explicitly configured normalized controls.

## Harness Settings (Phase 2.3)

`harness.settings` accepts `bash_timeout_s` (1–86,400 seconds), `tool_output_max_chars` (positive character count, native default 40,000), `request_max_retries` (0–100), `stream_max_retries` (0–100), `stream_idle_timeout_ms` (positive milliseconds), `unbounded_connection_retries` (boolean), and `retry_budget_s` (nonnegative seconds or null). Omitted values preserve native defaults. Unknown settings fail before runtime state is created. `shell_environment_policy` supports native inheritance, include/exclude patterns and explicit string assignments. The adapter preserves its private Freehand home; session path variables cannot be reassigned. This optional filter is not a sandbox. `compaction` exposes native opt-in summarization and token budgets, including per-model budget overrides. It is disabled by default; summary requests contribute to invocation usage.

The shell timeout is a default; a native bash call can supply its own timeout. The output setting truncates the transcript view while Freehand saves full output in temporary runtime files. The retry budget limits accumulated retry waits, not request duration. NeMo Fabric's invocation deadline remains the overall bound, and native unbounded connection retries remain enabled unless explicitly disabled.

## Skills (Phase 2.4)

`skills.paths` selects a SKILL.md file, a skill directory, or a folder of immediate skill directories. Relative paths resolve from the configuration base directory. Skill metadata follows native Freehand behavior: the folder name supplies a missing name, descriptions are optional, and a later skill with the same name replaces an earlier selection. Missing explicit paths fail startup. The adapter lists only these skills in the first user message using Freehand's native metadata format; the agent reads the selected file with bash as needed. Skills are instructions, not executable lifecycle hooks. Structured discovery and bundled-skill controls are not advertised.

## MCP (Phase 2.5)

Configure `mcp.servers` with `stdio` or `streamable-http` (`http` is an alias). Freehand reaches servers through its native `mcp tools` and `mcp call` commands from bash, rather than registering each MCP tool with the model API. Server names and command usage are listed once in the conversation. No server is contacted at startup.

Stdio uses the configured executable, arguments, environment, and runtime workspace. HTTP uses the configured URL and headers. Native `${NAME}` references resolve in the command environment. Configuration is private to each runtime and deleted at stop; global Freehand settings are not imported. The supplied stdio configuration uses clients scoped to each command, without an adapter-managed persistent daemon. Native commands can modify the runtime-private MCP configuration within the environment policy.

MCP support covers server configuration only. Per-server `allowed_tools` and `blocked_tools` are rejected during planning and direct startup; the descriptor does not advertise `mcp.tool_filters`. Managed OAuth/service-account authentication is also rejected. Use explicit environment/header references for existing credentials. Bash can run arbitrary commands, so the adapter cannot claim to enforce a per-MCP-tool restriction or a shell sandbox.

## Tool Policy (Phase 2.6)

Freehand exposes one native tool: `bash`. Use `tools.enabled: ["bash"]` to allow it, `tools.enabled: []` to disable all tools, or `tools.blocked: ["bash"]` to block it. Omission preserves native tool access. Unknown tool names and custom tool definitions fail validation.

A disabled tool is removed from model requests and rejected again at execution, including a forged tool call. Disabling bash also disables command-based MCP access and skill-file reads. Server configuration may remain present under that global policy; it stays dormant rather than making the configuration invalid. Allowing bash allows arbitrary shell commands; command-level allowlists, read-only shell policies, and per-MCP-tool filters are not claimed. Use process/container isolation for workspace security.

Credentialed remote model endpoints and HTTP MCP servers with custom headers require HTTPS. Canonical loopback URLs (`localhost`, `.localhost`, `127.0.0.1`, and `[::1]`) remain available over HTTP for local clients and proxies. Explicit no-auth mode requires a supplied `base_url`; unauthenticated remote HTTP remains supported. Native model requests and the adapter-advertised MCP command block credential-bearing redirects to a different origin. Configure the final endpoint URL when a service redirects across origins.

The MCP command shown to the model uses `python -m nemo_fabric_adapters.freehand.mcp_cli`, which delegates to FreeHand's native MCP CLI with the credential-transport guard. It preserves native server discovery and calls. Bash remains unrestricted: arbitrary commands, including a separately invoked raw upstream CLI, are outside this command's transport guarantee. Use environment policy for process-wide network restrictions. See [the transport boundary](DESIGN.md#native-http-credential-boundary).

## Results and Limits

Only native `done` and `replied` statuses count as success. Turn limits, refusal, context exhaustion, and native errors return failed results. Available usage is invocation-local, including on failed runs. Missing counters remain unknown; provider-reported cost is separate from Freehand's price-table estimates and only the former populates normalized cost.

Freehand manages its editable native transcript without an additional adapter history cap. Native model context limits still apply; shell output and transcript edits follow Freehand's behavior. Local execution uses the adapter user's permissions. Select NeMo Fabric's OpenShell environment provider for managed sandbox isolation, or use an appropriate process/container boundary.

Set `harness.settings.capture_native_artifacts=true` and configure an artifact root to retain a separate native transcript, journal and available lossless call-trace files for each invocation before temporary session cleanup. Capture is disabled by default so optional diagnostic files do not consume artifact-transfer budgets during ordinary execution. With capture enabled, `native_artifact_max_bytes` defaults to 64 MiB of copied files per invocation and `native_artifact_timeout_s` defaults to ten seconds, also bounded by the remaining invocation deadline. Both are explicit harness settings. An independent capture deadline returns the model result even when export I/O stalls. A pending export does not create more export workers on later invocations. The worker stops between I/O chunks and removes partial copies when the filesystem operation returns. A budget failure skips the affected export and reports `native_artifact_errors` in adapter result metadata while preserving the model result. Files are never silently truncated. These limits apply only to optional copies; the native transcript and conversation remain intact. Choose capture budgets that fit the caller's separate artifact-transfer limits. Configuration and credential stores are excluded. Native evidence can contain task data; artifact-transfer budgets remain separate from native context management. The adapter supports one active invocation per runtime. Phase 1 implements the buffered lifecycle; phase 2.1 adds system-instruction configuration, and phase 2.2 adds output-token limits. Phase 2 also adds native harness settings, explicit skills, command-based MCP, and native tool policy. User-facing cancellation/steering, cold resume, native interfaces, Relay, and NeMo Fabric event streaming are deferred. Phases 3 and 4 provide OpenShell deployment and Harbor testing examples. Internal timeout cleanup does not advertise the optional cancellation capability.


## OpenShell and Harbor (Phases 3–4)

The [Freehand OpenShell example](../../../examples/code_review_agent/README.md#run-freehand-in-openshell) runs the adapter, native shell and MCP clients inside a managed sandbox through `fabric-agent-ctl`. It covers both environment ownership modes and collects declared native artifacts on the host. The buffered bridge rejects stop during an active invocation with `runtime_busy`; stop after completion, or configure a total invocation deadline. User-directed cancellation is deferred.

The [calculator profile](../../../examples/harbor/calculator/freehand/README.md) and [SWE-Bench profile](../../../examples/harbor/swebench/README.md#freehand) use packaged installs and unchanged task verifiers. These Harbor profiles run in Harbor's task environment; their results do not establish OpenShell coverage or a dataset-wide benchmark score.

These profiles currently use NeMo Fabric's staged Harbor bridge. Harbor owns the canonical `FabricAgent`; its model validator still needs the nonsecret `settings.auth` allowance, and its `fabric` extra needs qualified NeMo Fabric 0.8 compatibility. Canonical Harbor qualification remains pending. No NeMo Fabric core or generic OpenShell bridge change is required.
