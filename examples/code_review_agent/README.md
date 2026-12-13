<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Code Review Agent

This example uses NVIDIA NeMo Fabric to review the sample repository in
`repos/my-service`. Start with the default Hermes Agent, add the capabilities
you need, and then run the same task with another agent harness.

The example builds each configuration from the public Pydantic models. The
factory and composition functions return independent copies, so changing one
configuration does not affect another.

## Run the Default Demo

Run commands from the repository root. Build NeMo Fabric and its maintained
language packages, and then install the pinned Hermes Agent source:

```bash
just build-all
just install-hermes-agent
export ADAPTER_PYTHON="$PWD/.venv-hermes/bin/python"
```

Set `NVIDIA_API_KEY`, then run the example:

```bash
.venv/bin/python -m examples.code_review_agent \
  --input "Review calculator.py" \
  --show-output
```

Since Hermes Agent is the default, the command does not need `--variant hermes`.
It prints the normalized run result followed by the agent response and writes
artifacts under `examples/code_review_agent/artifacts/hermes/`.

Hermes Agent 0.20 and later is not available from PyPI. For installation
outside this source checkout, follow the
[Hermes Agent installation guide](https://hermes-agent.nousresearch.com/docs/installation).
If Hermes Agent runs in a separate environment, set `ADAPTER_PYTHON` to that
environment's Python interpreter.

## Vary the Capabilities

The following options work with the default Hermes Agent. You can combine them
with another harness unless its subsection notes an exception.

### Inspect the Plan

Use `--plan` to inspect the resolved adapter, workspace, capabilities,
environment, and telemetry without starting a runtime:

```bash
.venv/bin/python -m examples.code_review_agent --plan
```

### Collect Resource Stats

The example collects before/after invocation stats by default. Add `--stats sampled` to collect periodic readings and retain peak, mean, and coverage summaries. This option composes with the harness selected by `--variant`:

```bash
.venv/bin/python -m examples.code_review_agent \
  --variant deepagents \
  --stats sampled \
  --stats-interval-ms 1000 \
  --stats-max-samples 1000 \
  --input "Review calculator.py. Read the file first; do not edit it." \
  > run-result.json
```

Install the [Deep Agents requirements](../../adapters/python/deepagents/README.md) and set `ADAPTER_PYTHON` to that environment's interpreter before running. Use `--stats before-after` for readings before and after the invocation or `--stats off` to disable invocation stats. Interval and retention overrides require sampled mode. The interval defaults to 1000 ms (range 100–60000), and retention defaults to 10000 readings including before/after readings (range 2–100000). Omit `--show-output` to keep redirected output valid JSON.

For a complete self-hosted model command and a captured result walkthrough, see [Resource Usage and Stats](../../docs/sdk/system-stats.mdx). The same `--model`, `--base-url`, and `--api-key-env` overrides work with `--stats`.

### Change the Skills

The default configuration loads `skills/code-review`. Remove the skill without
changing the rest of the configuration:

```bash
.venv/bin/python -m examples.code_review_agent \
  --no-skills \
  --plan
```

Use `--skill-path <PATH>` to replace the default with another skill. Repeat the
option to add multiple directories. Relative paths resolve from
`examples/code_review_agent`; `--skill-path` and `--no-skills` cannot be
combined.

### Enable Relay Telemetry and Streaming

Install Relay as described in the
[Relay installation guide](../../docs/getting-started/install.mdx#install-nemo-relay).
For `--stream`, also install `nemo-fabric[streaming]` in the SDK interpreter's environment, as described in the [runtime installation guide](../../docs/getting-started/install.mdx#install-the-nemo-fabric-runtime). When `ADAPTER_PYTHON` selects a separate environment, the SDK host still needs this streaming extra.

Enable Relay telemetry to collect Agent Trajectory Observability
Format (ATOF) stream records:

```bash
.venv/bin/python -m examples.code_review_agent \
  --variant deepagents \
  --relay \
  --stream \
  --input "Review calculator.py"
```

The command collects Relay ATOF records and then prints one JSON document with
the records and the separate terminal result after the stream completes. Omit
`--stream` to retain Relay artifacts without including the records in console
output.

### Compose Capabilities in Python

Use the helpers in [`config.py`](./config.py) when your application owns the
configuration:

```python
from examples.code_review_agent import (
    BASE_DIR,
    deepagents_config,
    hermes_config,
    with_github_mcp,
    with_opensandbox,
    with_relay,
    with_skill_paths,
)

config = hermes_config()
skill_config = with_skill_paths(config, "./skills/code-review")
mcp_config = with_github_mcp(config)
relay_config = with_relay(deepagents_config())
sandbox_config = with_opensandbox(config)
```

Set `GITHUB_MCP_URL` before running a configuration that uses the GitHub MCP
server. The default demo does not contact that server. Pass `base_dir=<BASE_DIR>`
when planning or running these configurations.

The module also includes Relay OpenTelemetry and OpenInference examples.
Adapter-native OpenTelemetry is available for Codex and Deep Agents.

## Vary the Agent Harness

Use the same entry point, workspace, and review request with another harness by
adding `--variant`. The value for each harness appears in parentheses below.
Keep any capability options from the previous section that the selected
harness supports.

Codex and Claude omit the default code-review skill; add
`--skill-path ./skills/code-review` to retain it. Relay configurations for
Codex, Claude, and Pi require a NeMo Relay CLI in the `>=0.9,<0.12` range.
Pi also requires its Relay Pi extension. Deep Agents requires the `nemo-relay>=0.11,<0.12` Python package. Hermes Agent v0.22.7 uses `nemo-relay>=0.11,<0.12`; v0.22.5 with Relay 0.10 remains supported. Hermes requires Python 3.14; use `ADAPTER_PYTHON` when the application uses another interpreter. Cline does not support Relay telemetry in this initial adapter.
Additional requirements appear in the corresponding subsections.

For example, after installing Deep Agents, this command keeps the default skill
and Relay configuration while changing the harness:

```bash
.venv/bin/python -m examples.code_review_agent \
  --variant deepagents \
  --relay \
  --input "Review calculator.py" \
  --show-output
```

### Hermes Agent (`hermes`)

Hermes Agent is the baseline used by the default demo. Specify the variant only
when an explicit configuration is useful, such as `--variant hermes --plan`.
Hermes supports the example's skills, MCP, and Relay configurations when
installed from the merged upstream revision used by `just install-hermes-agent`.

### Codex (`codex`)

Install and authenticate the [Codex adapter](../../adapters/python/codex/README.md).
This variant uses GPT-5.4.

### Claude (`claude`)

Install the [Claude adapter requirements](../../adapters/python/claude/README.md) and
set `ANTHROPIC_API_KEY`.

### Deep Agents (`deepagents`)

Install the
[Deep Agents adapter requirements](../../adapters/python/deepagents/README.md). This
variant uses the `NVIDIA_API_KEY` configured for the default demo.

### NVIDIA-labs Object Oriented Agents (NOOA) CodingAgent (`nooa`)

Install `nemo-fabric[nooa]` and follow the
[NOOA InteractiveAgent instructions](../../adapters/python/nooa/docs/interactive-agent.md).
CodingAgent is a workflow target rather than a harness, but the example selects
it through the same `--variant` option. The variant discovers
`nvidia.nooa.coding-agent` and uses the `NVIDIA_API_KEY` configured for the
default demo.

Its Relay integration requires `nemo-relay>=0.11,<0.12`. The `--stream` option
collects Relay ATOF records; it is not native model-response streaming.

### OpenClaw (`openclaw`)

Install OpenClaw 2026.9.34 with Node.js 24.22.1 or newer within Node.js 24, or Node.js 26.12.1 or newer, then install the [OpenClaw adapter](../../adapters/python/openclaw/README.md). This variant uses the `NVIDIA_API_KEY` configured for the default demo and retains the default code-review skill. OpenClaw does not currently support Relay telemetry.

### OpenHands (`openhands`)

On Python 3.12 or later, install the tested OpenHands SDK and tools, then install
the NeMo Fabric extra:

```bash
pip install "openhands-sdk==1.50.0" "openhands-tools==1.50.0" \
  "litellm==1.100.4" "mcp==1.28.1"
pip install "nemo-fabric[openhands]"
```

The NeMo Fabric extra installs the adapter, but not the OpenHands packages. This
variant uses the `NVIDIA_API_KEY` configured for the default demo, maps the
terminal and file editor tools, and retains the default code-review skill.
The 1.50.0 package pair is validated with NVIDIA NIM. OpenHands does not
currently support Relay telemetry.

When you run the source checkout without activating its virtual environment,
select the same interpreter for the adapter subprocess:

```bash
export ADAPTER_PYTHON="$PWD/.venv/bin/python"
```

### Cline (`cline`)

Install Node.js 22.19 or newer and follow the
[Cline adapter installation instructions](../../adapters/typescript/cline/README.md).
The source-tree adapter build is included in `just build-all`, but that command
does not install the caller-owned Cline SDK. Install it separately from the
repository root:

```bash
npm install --prefix adapters/typescript \
  --workspace nemo-fabric-adapters-cline \
  --include-workspace-root \
  --no-save \
  --package-lock=false \
  --ignore-scripts \
  --no-audit \
  --no-fund \
  @cline/sdk@0.0.83
```

This variant maps the default skill and the `read_files`, `search_codebase`,
and `skills` Cline tools, and uses `NVIDIA_API_KEY`.

Inspect its plan with:

```bash
.venv/bin/python -m examples.code_review_agent --variant cline --plan
```

Run the review with an absolute path because Cline's `read_files` tool requires
one:

```bash
.venv/bin/python -m examples.code_review_agent \
  --variant cline \
  --input "Review $(realpath examples/code_review_agent/repos/my-service/calculator.py)" \
  --show-output
```

The variant uses `instructions.system.mode: replace`, which discards Cline's
native system prompt. Applications that need workspace-location context must
include it in the replacement instruction or provide absolute paths in user
input.

The initial Cline adapter does not support Relay telemetry or streaming.

### Factory Droid (`droid`)

Install Node.js 22.19 or newer and follow the
[Factory Droid adapter installation instructions](../../adapters/typescript/droid/README.md).
The source workspace pins `@factory/droid-sdk@0.9.1`; install the caller-owned
`droid@0.233.0` CLI separately and set `FACTORY_API_KEY`.

This variant selects Factory's `auto` model, appends the code-review
instruction to Droid's native system prompt, restricts built-in tools to
`Read`, `Grep`, and `Glob`, and loads the default code-review skill.

Inspect its plan with:

```bash
.venv/bin/python -m examples.code_review_agent --variant droid --plan
```

Run the review with:

```bash
.venv/bin/python -m examples.code_review_agent \
  --variant droid \
  --input "Review calculator.py for correctness risks." \
  --show-output
```

The initial Factory Droid adapter does not support Relay telemetry or NeMo Fabric
streaming.

### Kilo Code (`kilo`)

Install Node.js 22.19 or later, install the source adapter dependencies, and
then install the caller-owned Kilo CLI:

```bash
just install-typescript-kilo
just build-typescript
npm install --prefix adapters/typescript \
  --workspace nemo-fabric-adapters-kilo \
  --include-workspace-root \
  --no-save \
  --package-lock=false \
  --ignore-scripts \
  --no-audit \
  --no-fund \
  @kilocode/cli@7.7.12
```

The variant maps the NVIDIA model endpoint, replacement review instruction,
read-oriented tool policy, maximum turns, and default code-review skill. Kilo
Code does not currently support Relay through this adapter.

To use a different OpenAI-compatible model endpoint, override the model ID,
URL, and credential environment variable. For a trusted private IPv4 HTTP
server, add the explicit opt-in shown below. If the server does not require
authentication,
set the environment variable to any nonempty placeholder:

```bash
LOCAL_MODEL_KEY=local .venv/bin/python -m examples.code_review_agent \
  --variant kilo \
  --model "my-org/my-model" \
  --base-url "http://192.168.1.10:8000/v1" \
  --api-key-env LOCAL_MODEL_KEY \
  --allow-insecure-http-model-endpoint \
  --input "Review calculator.py" --show-output
```

The opt-in sends the credential and review content over an unencrypted network
connection. Use a dedicated credential for that server, or a placeholder when
it requires none. Public IP addresses and hostnames remain blocked; omit the
opt-in for HTTPS or loopback endpoints.

### Kiro (`kiro`)

Install Node.js 22.19 or later, install and authenticate Kiro CLI, then build
the source adapter:

```bash
curl -fsSL https://cli.kiro.dev/install | bash
kiro-cli login
just install-typescript-kiro
npm run build --prefix adapters/typescript --workspace nemo-fabric-adapters-kiro
```

```bash
.venv/bin/python -m examples.code_review_agent --variant kiro --plan
.venv/bin/python -m examples.code_review_agent \
  --variant kiro \
  --input "Review calculator.py" \
  --show-output
```

Set `KIRO_API_KEY` before these commands only in a non-interactive environment.
The variant uses Kiro's current default model and permits only one-time tool
approvals offered through ACP. It does not project the shared
NeMo Fabric skill or system instruction because the initial Kiro adapter does not
advertise those fields. Kiro does not currently support Relay through this
adapter.

### Pi (`pi`)

Install Node.js 22.19 or later, and follow the
[Pi adapter source instructions](../../adapters/typescript/pi/README.md). The
initial `just build-all` command builds the Pi adapter.

This variant adds an explicit `read` tool to the default code-review skill and
uses `NVIDIA_API_KEY`. Pi supports normalized stdio and streamable HTTP MCP
servers.

For Relay telemetry, install `nemo-relay-cli-bin>=0.9.0,<0.12.0` as described in the
[Pi adapter instructions](../../adapters/typescript/pi/README.md#install-nemo-relay)
and pass the Relay Pi extension path explicitly:

```bash
.venv/bin/python -m examples.code_review_agent \
  --variant pi \
  --relay \
  --stream \
  --pi-relay-extension-path /path/to/NeMo-Relay/crates/cli/assets/pi-extension \
  --input "Review calculator.py"
```

The Pi variant uses the default embedded collector to collect per-invocation
model-turn ATOF records for successful Relay redirects, then prints one JSON
document containing `atof_records` and the separate terminal `result`. Relay
retains redirect-decision marks in configured ATOF artifacts, while Pi's startup
`model_redirect` marks are not included in `atof_records`. Omit `--stream` to
retain Relay artifacts without collecting records for that JSON output.

### Qwen Code (`qwen`)

Install Node.js 22.19 or later and the pinned
[Qwen adapter dependencies](../../adapters/typescript/qwen/README.md), then build
the adapter:

```bash
just install-typescript-qwen
npm run build --prefix adapter-contract/typescript
npm run build --prefix adapters/typescript --workspace nemo-fabric-adapters-common
npm run build --prefix adapters/typescript --workspace nemo-fabric-adapters-qwen
.venv/bin/python -m examples.code_review_agent --variant qwen --plan
```

Set `NVIDIA_API_KEY` to run the example. The variant keeps the code-review skill,
uses Qwen's non-interactive default approval mode, and blocks shell and edit
tools. The variant does not configure an MCP server or Relay telemetry.

### AWS Strands (`strands`)

Run the standard AWS Strands harness through the shared ACP runner. From the repository root:

```bash
npm install --global @strands-agents/cli@0.2.1
just install-typescript-strands
npm run build --prefix adapter-contract/typescript
npm run build --prefix adapters/typescript --workspace nemo-fabric-adapters-common
npm run build --prefix adapters/typescript --workspace nemo-fabric-adapters-strands
export NVIDIA_API_KEY="<your-key>"
.venv/bin/python -m examples.code_review_agent --variant strands --plan
.venv/bin/python -m examples.code_review_agent --variant strands --input "Review the workspace changes."
```

This variant uses the NVIDIA model configured in `strands_config()`, append-only review instructions, and the native read tool. Tool calls run with the task environment's permissions. Normalized skills and Relay telemetry are unsupported. For Bedrock or a keyless custom endpoint, update the default `ModelConfig` as shown in the [adapter guide](../../adapters/typescript/strands/README.md). No Dockerfile is required.

## Run Hermes in OpenShell

Run the same Hermes code-review agent inside an OpenShell sandbox. The host
[`openshell_sdk_consumer.py`](openshell_sdk_consumer.py) uses the normal NeMo
Fabric SDK to attach or prepare the environment, invoke two review turns on
one runtime, then stop and release it. The agent and adapter run inside the
sandbox without OpenShell-specific lifecycle code.

The shared [OpenShell launcher](../openshell/README.md) builds the Hermes task
image, starts a local gateway, configures the model provider, and exercises
caller-owned and NeMo Fabric-owned sandbox lifecycles. On Linux, meet the
launcher's prerequisites, set `NVIDIA_API_KEY`, and run from the repository root:

```bash
bash examples/openshell/run-demo.sh \
  examples/code_review_agent/demo-openshell-hermes-sdk.sh
```

Set `OPENSHELL_EXAMPLE_MODE=caller_owned` or `fabric_owned` to run one mode.
Hermes reads the sample repository with its terminal tool. The launcher saves
normalized reports under `.tmp/code-review-hermes/` and collects declared artifacts
into each result directory's `artifacts/` subdirectory. Set
`OPENSHELL_CODE_REVIEW_RELAY=true` to include Hermes' NeMo Relay ATOF/ATIF
artifacts. The image uses Python 3.14, a pinned Hermes source revision, and
Relay 0.11; Relay is off by default.

For a different OpenAI-compatible endpoint, set
`OPENSHELL_CODE_REVIEW_BASE_URL` and `OPENSHELL_CODE_REVIEW_MODEL`. Set
`OPENSHELL_MODEL_PROVIDER_PROFILE` to an OpenShell provider profile that grants
egress to its DNS hostname, and provide its credential through
`OPENAI_API_KEY`. OpenShell 0.1.2 rejects IP-literal endpoints for
policy-controlled TCP; for a private service, use a hostname that resolves to
the service from the sandbox and scope the profile's `allowed_ips` to its
address (for example, `10.0.0.10/32`). The Freehand unauthenticated example below uses a REST policy, which also supports an explicit IP endpoint.

The [custom LangGraph example](../langgraph_custom_agent/README.md#run-the-custom-agent-in-openshell) uses the same SDK and launcher with an application-owned agent and dedicated adapter.

### Response and artifact budgets

The example's `config.runtime.response_limits` accepts the normalized
[`ResponseLimits` configuration](../../docs/sdk/python.mdx#response-and-artifact-limits)
for every harness, on the host or inside OpenShell. Increase the per-file and
aggregate artifact byte budgets together when returning large screenshots.
Check `result.status` and `result.error` before consuming output or artifact paths.

## Freehand Variant

Install the adapter and the separately managed harness in the host environment, export `NVIDIA_API_KEY`, and run from the repository root:

```bash
uv pip install --python .venv/bin/python 'nemo-fabric[freehand]' 'freehand-ai==0.1.2'
ADAPTER_PYTHON="$PWD/.venv/bin/python" \
  .venv/bin/python -m examples.code_review_agent --variant freehand
```

For a separate adapter environment, install the adapter and FreeHand there and point `ADAPTER_PYTHON` to its interpreter instead. The consumer still runs with `.venv/bin/python`.

This variant appends review instructions, loads the explicit code-review skill, allows native bash, and sets temperature, top-p, output-token and retry limits. Use `--model`, `--base-url`, and `--api-key-env` for an authenticated self-hosted endpoint, or `--model-auth none` for an unauthenticated service without a dummy key. MCP can be composed through the Python configuration; native interfaces, Relay, and NeMo Fabric event streaming are not supported. Refer to the [Freehand adapter guide](../../adapters/python/freehand/README.md) for lifecycle limits.

### Run Freehand in OpenShell

Complete the [OpenShell launcher prerequisites](../openshell/README.md), then run from the repository root with an explicit model connection:

```bash
export OPENSHELL_CODE_REVIEW_MODEL="your-served-model"
export OPENSHELL_CODE_REVIEW_BASE_URL="http://model-server:8000/v1"
export OPENSHELL_CODE_REVIEW_AUTH=none
bash examples/openshell/run-demo.sh \
  examples/code_review_agent/demo-openshell-freehand-sdk.sh
```

The model address must be reachable from the sandbox. Unauthenticated mode needs no dummy API key. The launcher generates an endpoint-specific network policy; all command binaries may use that destination, leaving Freehand free to choose its commands. Set `OPENSHELL_CODE_REVIEW_POLICY` to an explicit policy file when the task needs additional network destinations or different filesystem access. Policy controls the environment; it does not filter individual MCP tools.

For authenticated access, select an HTTPS model endpoint allowed by the provider profile, then set `OPENSHELL_CODE_REVIEW_AUTH=api_key` and use the provider profile setup described above. The default profile uses `NVIDIA_API_KEY`; a custom `OPENSHELL_MODEL_PROVIDER_PROFILE` uses `OPENAI_API_KEY`. Credentials are supplied through OpenShell's provider mechanism rather than copied from the host's Freehand home. The supplied provider profile targets NVIDIA's HTTPS endpoint on port 443 and gives the agent a shadow credential. A custom profile must protect the external hop carrying the real credential; the unauthenticated HTTP example above must not be reused for a credentialed remote service.

Both ownership modes run two review turns through `fabric-agent-ctl`, preserving the native session between calls. `OPENSHELL_EXAMPLE_MODE` selects one mode or both. Reports and declared native evidence are saved under `.tmp/code-review-freehand/`; the task uses native command/retry defaults and an explicit 900-second invocation deadline. NeMo Fabric-owned release deletes its sandbox; caller-owned release detaches, and the launcher subsequently cleans up the sandbox it created. Freehand Relay and NeMo Fabric event streaming are not supported.


After building the Freehand example image, select an endpoint that accepts unauthenticated Chat Completions requests. The qualification fixture always uses `auth="none"`; an endpoint requiring an API key will not work, even if the earlier code-review example used authenticated access. The opt-in qualification checks MCP transports, policy enforcement, warm context, separate runtimes, busy-stop behavior and total deadlines:

Set `UV_PROJECT_ENVIRONMENT` to the installed NeMo Fabric host environment, then install the qualification test dependencies there:

```bash
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$PWD/.tmp/host-stack-tests}"
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --group test
OPENSHELL_CODE_REVIEW_AUTH=none OPENSHELL_EXAMPLE_MODE=fabric_owned \
  bash examples/openshell/run-demo.sh tests/e2e/openshell-freehand-workload.sh
```

Use the same model environment variables. This fixture uses only nonsecret MCP header markers. It saves native evidence and a qualification report; the ordinary code-review example remains separate from these diagnostics.
