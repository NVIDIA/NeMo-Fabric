<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# FreeHand Adapter for NVIDIA NeMo Fabric

Run Microsoft FreeHand 0.1.2 through the NeMo Fabric lifecycle. One runtime owns one temporary native session and retains its conversation across ordered invocations.

> The FreeHand adapter is **experimental**.

## Installation

Install the runtime and adapter, then install the supported FreeHand release separately in the adapter environment:

```bash
pip install 'nemo-fabric[freehand]'
pip install 'freehand-ai==0.1.2'
```

For a separate adapter environment, install `nemo-fabric-adapters-freehand` and FreeHand there, then set `ADAPTER_PYTHON` to its interpreter. NeMo Fabric packages do not install or upgrade FreeHand and provide no `harness` or `full` extra for this adapter. Startup requires the qualified `freehand-ai==0.1.2` installation and reports missing or unsupported versions before creating a session.

FreeHand requires POSIX bash on Linux or macOS. Use WSL for Windows execution.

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
        print(result.status, result.output.to_mapping() if result.output else None)

asyncio.run(main())
```

Startup initializes the native agent. Each invocation submits input to the retained conversation. Successful output has the shape `{"response": "..."}`. Stop releases the agent and deletes its temporary session and sibling call trace. The configured workspace is preserved.

## Supported Configuration

The [adapter descriptor](./freehand.fabric-adapter.json) defines the supported model and harness settings.

| Setting | Behavior |
| --- | --- |
| `models` | Exactly one model; preserve its model ID unchanged. |
| Model `provider` | `openai-responses`, `openai-chat`, or `anthropic`; these values select FreeHand's native API protocol. |
| Model `base_url` | Optional for Responses and Anthropic; required for `openai-chat`. Include the API version expected by the endpoint. |
| Model `api_key_env` | Environment-variable name for API-key mode. Omit it with an explicit OpenAI-compatible `base_url` to use no-auth mode; saved credentials are never used. |
| Model `max_tokens` | Positive output-token limit per model request. Omission preserves native defaults. |
| `instructions.system` | Replace the bundled prompt or append literal instructions after it. Omission preserves the bundled prompt. |
| `runtime.max_turns` | Maximum loop iterations per invocation. Omission retains FreeHand's 1,000-iteration default. |
| `runtime.timeout_seconds` | NeMo Fabric's total invocation deadline. Expiry aborts native work and requires a new runtime. |
| `environment.workspace` | Existing working directory for native shell commands. |

The adapter rejects custom tool definitions. It does not load the user's project instruction files or attach user lifecycle hooks. An explicit OpenAI-compatible `base_url` without `api_key_env` selects no-auth mode. Otherwise, API-key authentication is required. `models.<name>.settings.auth` can explicitly select `none` or `api_key`; an explicit selection takes precedence. No-auth mode requires a URL and never uses a dummy key or saved credentials. Anthropic requires an API key; interactive sign-in remains outside this adapter's scope.

## System Instructions

Configure `instructions.system` before starting a runtime. `append` retains FreeHand's bundled runtime guidance and adds the supplied text after it; `replace` substitutes the supplied text for the bundled guidance. Configured skill and MCP discovery notes are appended in either mode. When the instruction is present and its mode is omitted, NeMo Fabric defaults to `replace`.

The following configuration preserves FreeHand's prompt and adds a review policy:

```python
from nemo_fabric import InstructionConfig, InstructionsConfig

config.instructions = InstructionsConfig(
    system=InstructionConfig(
        content="Review correctness risks and cite the relevant file and line.",
        mode="append",
    )
)
```

Instructions are applied once at startup and remain unchanged across warm invocations. User text is literal, including strings such as `{transcript_path}` and `{image_part}`; those placeholders are expanded only in FreeHand's bundled prompt. Each runtime owns its prompt and does not import instructions from the user's global FreeHand home or project instruction files. Native interfaces and live configuration updates are not supported.

## Models

Set `models.<name>.max_tokens` to limit output tokens per model request, including requests after tool execution. The adapter maps it to FreeHand’s native `max_output_tokens`; FreeHand selects the appropriate Responses, Chat Completions, or Anthropic request field. This is separate from `runtime.max_turns` and is not a total invocation budget. Omission preserves native defaults; endpoint-specific limits are validated by the provider.

Chat Completions supports `temperature` from 0 to 2 and `top_p` from 0 to 1. Responses and Anthropic sampling overrides are rejected because pinned FreeHand has no native mapping. Supported native model settings are described below; other fields fail validation.

Configure native model controls under `models.<name>.settings`:

| Setting | Behavior |
| --- | --- |
| `reasoning_effort` | Nonempty effort name passed through the native protocol mapping. Omission preserves the native default; the selected service validates support. |
| `service_tier` | Responses processing tier. Names pass through unchanged; null or omission leaves it unspecified. |
| `context_window` | Positive token-count metadata for the native status meter and optional compaction. It does not enable compaction or impose a history limit. |
| `stream` | Native model API streaming, enabled by default. NeMo Fabric results remain buffered. |
| `request_extra` | Chat Completions request parameters. Cannot replace the model, conversation, tools, or transport, or contradict explicitly configured controls. |

## Harness Settings

Configure native behavior and optional artifact capture under `harness.settings`. Omitted values preserve native defaults; unknown settings fail before runtime state is created. Refer to the [adapter descriptor](./freehand.fabric-adapter.json) for the full schemas, including nested settings.

| Setting | Values and Behavior |
| --- | --- |
| `bash_timeout_s` | Default shell-command timeout, 1–86,400 seconds. A native bash call can supply its own timeout. |
| `tool_output_max_chars` | Positive character limit for the transcript view; native default 40,000. FreeHand saves full output in temporary runtime files. |
| `request_max_retries` | Request retry limit, 0–100. |
| `stream_max_retries` | Stream retry limit, 0–100. |
| `stream_idle_timeout_ms` | Positive stream-idle timeout in milliseconds. |
| `unbounded_connection_retries` | Boolean; native default is enabled. |
| `retry_budget_s` | Nonnegative limit on accumulated retry waits, or null. It does not limit request duration. |
| `shell_environment_policy` | Environment inheritance, include/exclude patterns, and explicit string assignments. The adapter's private home and session path variables cannot be reassigned. In API-key mode, the model credential variable is excluded from shell inheritance and assignments. This filter is not a sandbox. |
| `compaction` | Optional native summarization and token budgets, including per-model overrides. Disabled by default; summary requests contribute to usage. |
| `capture_native_artifacts` | Save native transcripts, journals, and available call traces. Disabled by default. |
| `native_artifact_max_bytes` | Nonnegative byte budget for copied files per invocation; default 64 MiB. |
| `native_artifact_timeout_s` | Nonnegative export timeout; default ten seconds, bounded by the remaining invocation deadline. |

NeMo Fabric's invocation deadline remains the overall execution bound. Artifact capture settings limit optional copies, not the native conversation.

## Skills

`skills.paths` selects a SKILL.md file, a skill directory, or a folder of immediate skill directories. Relative paths resolve from the configuration base directory. Skill metadata follows native FreeHand behavior: the folder name supplies a missing name, descriptions are optional, and a later skill with the same name replaces an earlier selection. Missing explicit paths fail startup. The adapter lists only these skills in the persistent system prompt using FreeHand's native metadata format, preserving discovery through compaction; the agent reads the selected file with bash as needed. Skills are instructions, not executable lifecycle hooks. Structured discovery and bundled-skill controls are not advertised.

## MCP

Configure `mcp.servers` with `stdio` or `streamable-http` (`http` is an alias). FreeHand reaches servers through its native `mcp tools` and `mcp call` commands from bash, rather than registering each MCP tool with the model API. Server names and command usage remain in the system prompt across invocations and compaction. No server is contacted at startup.

Stdio uses the configured executable, arguments, environment, and runtime workspace. HTTP uses the configured URL and headers. Native `${NAME}` references resolve in the command environment. Configuration is private to each runtime and deleted at stop; global FreeHand settings are not imported. The supplied stdio configuration uses clients scoped to each command, without an adapter-managed persistent daemon. Native commands can modify the runtime-private MCP configuration within the environment policy.

MCP support covers server configuration only. Per-server `allowed_tools` and `blocked_tools` are rejected during planning and direct startup; the descriptor does not advertise `mcp.tool_filters`. Managed OAuth/service-account authentication is also rejected. Use explicit environment/header references for existing credentials. Bash can run arbitrary commands, so the adapter cannot claim to enforce a per-MCP-tool restriction or a shell sandbox.

## Tool Policy

FreeHand exposes one native tool: `bash`. Use `tools.enabled: ["bash"]` to allow it, `tools.enabled: []` to disable all tools, or `tools.blocked: ["bash"]` to block it. Omission preserves native tool access. Unknown tool names and custom tool definitions fail validation.

A disabled tool is removed from model requests and rejected again at execution, including a forged tool call. Disabling bash also disables command-based MCP access and skill-file reads. Server configuration may remain present under that global policy; it stays dormant rather than making the configuration invalid.

Credentialed remote model endpoints and HTTP MCP servers with custom headers require HTTPS. Canonical loopback URLs (`localhost`, `.localhost`, `127.0.0.1`, and `[::1]`) remain available over HTTP for local clients and proxies. Explicit no-auth mode requires a supplied `base_url`; unauthenticated remote HTTP remains supported. Native model requests and the adapter-advertised MCP command block credential-bearing redirects to a different origin. Configure the final endpoint URL when a service redirects across origins.

The MCP command shown to the model uses `python -m nemo_fabric_adapters.freehand.mcp_cli`, which delegates to FreeHand's native MCP CLI with the credential-transport guard. It preserves native server discovery and calls. Bash remains unrestricted: arbitrary commands, including a separately invoked raw upstream CLI, are outside this command's transport guarantee. Use environment policy for process-wide network restrictions.

## Results and Limits

- **Completion:** Native `done` and `replied` statuses count as success. Turn limits, refusal, context exhaustion, and native errors return failed results.
- **Usage:** Counters are invocation-local, including on failed runs. Missing counters and unreported costs remain unknown. Normalized cost uses provider-reported cost, not FreeHand's price-table estimates.
- **Conversation:** FreeHand manages its editable transcript without an additional adapter history cap. Native model context limits still apply; shell output and transcript edits follow FreeHand's behavior.
- **Execution:** Local commands run with the adapter user's permissions. Use NeMo Fabric's OpenShell environment provider or another process/container boundary for isolation.
- **Concurrency and stop:** Each runtime supports one active invocation. The OpenShell bridge rejects stop during an active invocation with `runtime_busy`; stop after completion or configure an invocation deadline.
- **Native artifacts:** Set `harness.settings.capture_native_artifacts=true` and configure an artifact root to save a separate transcript, journal, and available call traces for each invocation. Saved files survive runtime stop. Configuration and credential stores are excluded, but evidence can contain task data.
- **Export budgets:** Choose artifact byte and time budgets that fit the caller's transfer limits. Export failures and overruns are reported through `native_artifact_errors` in adapter result metadata while preserving the model result. Files are not silently truncated, and export limits do not cap the conversation.
- **Unsupported capabilities:** User-facing cancellation/steering, cold resume, native interfaces, Relay, and NeMo Fabric event streaming are not supported. Internal timeout cleanup does not advertise the optional cancellation capability.

## Examples

- [Code review](../../../examples/code_review_agent/README.md#freehand-variant): Run FreeHand locally with review instructions, an explicit skill, and native bash.
- [Code review in OpenShell](../../../examples/code_review_agent/README.md#run-freehand-in-openshell): Run inside a managed sandbox through `fabric-agent-ctl`, with two warm invocations, both environment ownership modes, and native artifacts collected on the host.
- [Harbor calculator](../../../examples/harbor/calculator/freehand/README.md): Run the calculator task with packaged installs and its unchanged verifier.
- [Harbor SWE-Bench](../../../examples/harbor/swebench/README.md#freehand): Run the Django task with packaged installs and its unchanged verifier.

The Harbor profiles select `nemo_fabric.integrations.harbor:FabricAgent`, the bridge packaged with this NeMo Fabric checkout. Install the same NeMo Fabric wheels on the host and task as shown in the profile instructions. These profiles use Harbor's task environment, not OpenShell, and do not establish a dataset-wide benchmark score.
