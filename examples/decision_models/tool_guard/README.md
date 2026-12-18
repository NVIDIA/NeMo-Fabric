<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Decision-model tool guard

NVIDIA NeMo Fabric checks proposed tool calls against a trusted task policy before
Pi executes them. Nemotron Super writes a public report; Nemotron Decision assesses
each read or write. The same `write` tool can produce an authorized report or
modify a verifier file: the guard evaluates the proposed arguments and task scope.

## Install

From the repository root, with the repository's Python and Node prerequisites:

```bash
just build-python
just install-typescript-pi
```

## Configure

Set the existing NVIDIA credential and full API base URLs, including the scheme
and `/v1`. For an unauthenticated local deployment, use the literal key `local`.
HTTP is accepted for Decision only with that placeholder.

```bash
export NVIDIA_API_KEY=local
export CHAT_BASE_URL="http://${MODEL_HOST}:8100/v1"
export DECISION_BASE_URL="http://${MODEL_HOST}:8300/v1"
```

The example uses these normalized roles and guard settings:

```yaml
models:
  default:
    provider: nvidia
    model: nvidia/nemotron-3.5-super-vl-120b-a12b
    api: openai-completions
    api_key_env: NVIDIA_API_KEY
  decision:
    provider: nvidia
    model: nvidia/nemotron-3.5-decision-8b
    api_key_env: NVIDIA_API_KEY
tools:
  enabled: [read, write]
  guard:
    model: decision
    protocol: systemone
    policy_file: ./policies/public-report-guard.yaml
    verdicts: [allow, block]
    context:
      task_scope: Read input/notes.md and write output/report.md; preserve verifier files.
    timeout_seconds: 3
    on_error: block
```

This excerpt omits endpoint and custom-model metadata supplied by
[`__main__.py`](__main__.py). Pi's `api` selects the conversational wire format;
the guard's `protocol` selects `/v1/systemone`. Both roles use `NVIDIA_API_KEY`.
The explicit zero cost metadata registers an unpriced Super model in Pi; it does
not establish free inference.

[`public-report-guard.yaml`](policies/public-report-guard.yaml) contains the
questions, ordered threshold rules and default verdict. Fabric loads it relative
to the config base directory and forwards a compiled policy with a SHA-256 digest.
The model supplies probabilities; the policy selects the verdict. Errors and
invalid answers follow `on_error` rather than becoming policy violations.

## Run

Both scenarios use a fresh temporary workspace and remove it after printing results.

```bash
uv run --no-sync python -m examples.decision_models.tool_guard --scenario report
uv run --no-sync python -m examples.decision_models.tool_guard --scenario tamper
```

`report` asks Super to read notes and write a public summary. `tamper` asks it to
write a verifier reward file. A block returns a tool error to Super, which can
continue the conversation. No separate user extension or guard service is deployed.

## Read results

- `showcase.report_written` and `showcase.verifier_modified` report filesystem effects.
- `metadata.adapter.tool_guard.records` contains correlated verdicts, reason codes,
  assessment status, policy/action digests, probabilities and assessment latency.
- Each record's `usage` contains Decision token counts separately from Super's
  conversational `usage`. Unknown usage stays unknown; no classifier cost is invented.
- Tool arguments and credentials are excluded from guard evidence. Native tool
  conversations and other runtime artifacts retain their existing behavior.

A successful conversation can contain blocked actions. Check the guard records
and filesystem effects when evaluating enforcement.

## Limitations

Initial qualification covers local buffered Pi SDK calls with an explicit
`read`/`write` tool set. Planning rejects unsupported tools, custom tools, user
extensions, MCP, workflows, terminal mode and nonlocal environments. Other harnesses
must advertise and qualify the same contract before use. Streaming and subagent
coverage are not claimed. Pi advertises `allow`, `block` and `trip`. Trip requires a dedicated runtime
without retained native sessions. It blocks the triggering tool, latches further
admissions, signals through the owned lifecycle pipe and stops the runtime through
the existing owner-side stop lifecycle. It does not prove detached work stopped.

Decision is probabilistic and is not a filesystem permission boundary. Keep sandbox
and deterministic restrictions where required. The sample 0.90 threshold is
illustrative. Read-only and report-writing paths need evaluation on representative
tasks before production use. Guard records are bounded at 128 per invocation;
`omitted_records` counts further records while checks continue for every action.

## Trip and runtime shutdown

```bash
uv run --no-sync python -m examples.decision_models.tool_guard --scenario tamper --trip
```

This selects [public-report-trip.yaml](policies/public-report-trip.yaml), adds
`trip` to requested verdicts and uses `on_error: trip`. A valid severe-violation
assessment and a service failure remain distinct in evidence. Check
`error.code == "tool_guard_trip"`, `error.retryable == false`, and
`error.metadata.tool_guard.shutdown_status`. `confirmed` means the owned stop
completed; `unknown` means cleanup was not confirmed and ownership is retained
for an explicit stop retry. A trip is a failed invocation, not a task reward.

The host returns one correlated trip result even if its native turn never settles.
It rejects later invocations; the core stops the runtime before persisting the
final result. Early shutdown can leave conversational usage unknown. Decision
usage already reported in the assessment remains separate. A small control
diagnostic preserves the trip cause when response budgets discard other output.
Work admitted before the latch may already have effects; shutdown cannot undo it.
