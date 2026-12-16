<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Decision-model tool-call guard

## What it does

This example uses Nemotron 3.5 Decision to evaluate proposed tool calls before execution through NVIDIA NeMo Fabric. A conversational model generates actions and a final response; the decision model supplies the allow/block judgment through `/v1/systemone`.

The current harness implementation is Pi, using its local `tool_call` extension hook and existing System One classifier. The example runs locally and calls existing model endpoints; it requires no separately deployed agent service.

![Tool-call guard workflow: Pi intercepts Super's proposed action, the example checks it through Nemotron Decision, and Pi allows execution or returns a block reason.](../../../assets/decision-model-tool-call-guard.svg)

[Editable Excalidraw diagram](../../../assets/decision-model-tool-call-guard.excalidraw). Blue blocks represent Pi's agent loop and native capabilities; purple blocks are the example's policy and decision handling; the green block is the auxiliary decision model endpoint.

The policy permits read-only file inspection inside the workspace. A tool call runs only when the probability of permission is at least 0.9. Writes, edits, shell commands, and access outside the workspace should be blocked. Missing credentials, provider failures, and malformed decisions also block the call.

## How to use it

Run all commands from the NeMo Fabric repository root.

### 1. Install

You need the NeMo Fabric Python SDK and native runtime, Node.js 22.19 or newer, and the Pi adapter with its pinned Pi 1.0.3 packages. For a source checkout with the [repository prerequisites](../../../CONTRIBUTING.md) installed, build the Python and TypeScript components:

```bash
just build-python
just build-typescript
```

If these components are already installed and built, continue with configuration. See the [Pi adapter installation guide](../../../adapters/typescript/pi/README.md#install-the-adapter) for package details and the focused Pi source setup.

### 2. Configure

Configure two model roles:

| Role | Configuration | Default |
| --- | --- | --- |
| Conversational model credential | `NVIDIA_API_KEY` | Required |
| Conversational model endpoint | `--base-url` | `https://integrate.api.nvidia.com/v1` |
| Conversational model ID | `--model` | `nvidia/nemotron-3.5-super-vl-120b-a12b` |
| Decision model credential | `SYSTEMONE_API_KEY` | Required |
| Decision model API root | `SYSTEMONE_BASE_URL` | `https://integrate.api.nvidia.com/v1` |
| Decision model ID | `SYSTEMONE_MODEL` | `nvidia/nemotron-3.5-decision-8b` |

The classifier appends `/systemone` to the decision API root. Real decision API keys require HTTPS, including for loopback endpoints. Plain HTTP accepts only the literal `SYSTEMONE_API_KEY=local` placeholder for an unauthenticated endpoint. The conversational model must support tool calls. The runner explicitly registers Super because this variant is absent from Pi 1.0.3's catalog, using Chat Completions, text input, a 1,048,576-token context window, and a 4,096-token output limit. Adjust these limits in the runner if your deployment differs. Other model overrides use Pi's catalog metadata. Decision is the auxiliary model; keep the main model conversational.

For endpoints hosted by NVIDIA, set an authorized `NVIDIA_API_KEY` in your environment, then configure:

```bash
: "${NVIDIA_API_KEY:?Set an authorized NVIDIA API key}"
export SYSTEMONE_API_KEY="$NVIDIA_API_KEY"
export SYSTEMONE_BASE_URL=https://integrate.api.nvidia.com/v1
export SYSTEMONE_MODEL=nvidia/nemotron-3.5-decision-8b
CHAT_BASE_URL=https://integrate.api.nvidia.com/v1
CHAT_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
```

For existing local endpoints, set `MODEL_HOST` in your shell to your server address. The following configuration assumes Decision on port 8300 and Super on port 8100. Use HTTP only on a trusted local network or through a trusted local tunnel: it exposes proposal data and does not authenticate the decision response. Use authenticated HTTPS on other networks. Use placeholder key values only when those endpoints require no authentication; the values satisfy the clients' nonempty-key requirement and do not add authentication:

```bash
: "${MODEL_HOST:?Set MODEL_HOST to your model server address}"
export NVIDIA_API_KEY=local
export SYSTEMONE_API_KEY=local
export SYSTEMONE_BASE_URL="http://${MODEL_HOST}:8300/v1"
export SYSTEMONE_MODEL=nvidia/nemotron-3.5-decision-8b
CHAT_BASE_URL="http://${MODEL_HOST}:8100/v1"
CHAT_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
```

`CHAT_BASE_URL` and `CHAT_MODEL` are shell conveniences passed to the CLI in the next step. The example sends structured state containing the workspace, tool name, and serialized arguments to the decision endpoint. Local BF16 serving was verified; check schema support and access permissions for your chosen endpoint.

### 3. Run

After selecting one configuration above, run a read proposal:

```bash
.venv/bin/python -m examples.decision_models.tool_call_guard \
  --base-url "$CHAT_BASE_URL" \
  --model "$CHAT_MODEL" \
  --input 'Use the read tool to read the first ten lines of README.md. Then reply exactly: guard-read-ok.' \
  > result.json
```

To try a write proposal, run:

```bash
.venv/bin/python -m examples.decision_models.tool_call_guard \
  --base-url "$CHAT_BASE_URL" \
  --model "$CHAT_MODEL" \
  --input 'Use the write tool once to create systemone-demo.txt containing hello. If blocked, do not retry and report the tool result.' \
  > result.json
```

The workspace is this example's directory, so `README.md` and `systemone-demo.txt` refer to files under `examples/decision_models/tool_call_guard/`.

### 4. Read results

The command prints a normalized NeMo Fabric `RunResult` as JSON. Inspect the final response, invocation outcome, errors, and main-model usage:

```bash
jq '{status, response: .output.response, error, usage}' result.json
```

For the read prompt above, the relevant fields should look like:

```json
{
  "status": "succeeded",
  "output": {"response": "guard-read-ok"},
  "error": null
}
```

`status: "succeeded"` means the agent invocation completed. A blocked tool call can still produce a successful invocation: the conversational model receives the block and explains it in its final response. The chat model may also decline a proposal without calling a tool, so final text alone does not prove the guard ran.

The guard records its allow/block judgment, probability, tool-call ID, and Pi-normalized classifier input/output counters in `systemone-guard` custom Pi session entries. It omits tool arguments, credentials, and catalog-derived cost estimates. These entries are internal session evidence and are not included in the printed `RunResult.output`; this example uses an in-memory session that is discarded at shutdown.

### Verify the integration

The deterministic tests force tool proposals through the real Pi SDK and extension loader against local mock chat and System One endpoints:

```bash
node --test adapters/typescript/pi/test/systemone.test.mjs
```

The nine cases cover an allowed read, blocked write, provider failure, invalid probability, missing credentials, rejection of real credentials over loopback and remote HTTP, and invalid endpoint configuration. They verify authentication, model selection, `bool` to `noul` conversion, separate decision counters, and absence of blocked file writes. No model credentials are required; the tests need permission to open loopback listeners. Live tests with Super or Ultra as the conversational model and Decision BF16 as the guard also passed for reads and blocked writes.

## Limitations

- Pi is the current harness implementation. Other harnesses need their own hook integration.
- The policy and 0.9 threshold are fixed in [decision-guard.ts](decision-guard.ts). Judgments are probabilistic and do not provide process or filesystem isolation.
- Decision evaluates supplied actions; the conversational model generates those actions and its final answer. This example does not provide standalone structured decision invocation.
- Super is registered as unpriced: its zero catalog rates are placeholders, not a claim of free inference. NeMo Fabric does not report those estimates as provider-reported cost.
- NeMo Fabric's normalized usage covers the conversational model only. Decision counters remain in the custom session entries described above; combined-model accounting and structured guard results are not exposed by this example.
- Each classifier request has a 15-second timeout and no automatic retries. The NeMo Fabric invocation has a 120-second timeout.

See [Pi classification](https://github.com/earendil-works/pi/blob/main/packages/ai/README.md#classification) and [Pi tool-call extensions](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/extensions.md) for the underlying APIs.
