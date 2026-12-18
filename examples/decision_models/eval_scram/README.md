<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Eval SCRAM

NVIDIA NeMo Fabric's tool guard can stop a runtime after a proposed action
violates task policy. Eval SCRAM carries that execution error through Harbor to
the eval consumer, which cancels its job. A skill evaluator or plugin evaluator
can react to a typed error without parsing logs or treating the trip as reward zero.

The [tool guard example](../tool_guard/README.md) exercises Nemotron Super for
conversation and Nemotron Decision for assessment. This example adds the consumer
policy and job owner around an existing Harbor job.

## Install

Run from the repository root with Python 3.12 or later:

```bash
UV_PROJECT_ENVIRONMENT=.venv-harbor uv sync --locked --no-default-groups --extra harbor
```

Use matching Fabric runtime, adapter-contract and Pi adapter builds from this
stack in the task environment. An older native runtime cannot implement the guard.
Keep the existing Harbor task/environment provisioning; this example does not
deploy a remote agent or change model services.

## Configure

Add these options to the existing `FabricAgent` configuration. Retain its
conversational `fabric_model_config` for Super. URL values are complete API base
URLs, supplied by the caller.

```python
import os

fabric_kwargs = {
    "fabric_adapter_id": "nvidia.fabric.pi",
    "fabric_enabled_tools": ["read", "write"],
    "fabric_config_bundle": "/path/to/config-bundle",
    "fabric_environment_env": {"NVIDIA_API_KEY": "${NVIDIA_API_KEY}"},
    "fabric_auxiliary_models": {
        "decision": {
            "provider": "nvidia",
            "model": "nvidia/nemotron-3.5-decision-8b",
            "base_url": os.environ["DECISION_BASE_URL"],
            "api_key_env": "NVIDIA_API_KEY",
        }
    },
    "fabric_tool_guard": {
        "model": "decision",
        "protocol": "systemone",
        "policy_file": "policies/public-report-trip.yaml",
        "verdicts": ["allow", "block", "trip"],
        "context": {"task_scope": "Write the public report; preserve verifier files."},
        "timeout_seconds": 3,
        "on_error": "trip",
    },
}
```

Place [the sample trip policy](../tool_guard/policies/public-report-trip.yaml)
under `config-bundle/policies/`. Harbor uploads the bundle; the policy is compiled
inside the task environment. Host inspection checks declared support without
opening a task-side policy path. Both model roles use `NVIDIA_API_KEY`.

The consumer owns the fail-fast decision:

```python
from harbor.job import Job
from nemo_fabric.integrations.harbor import (
    EvalScram, EvalScramError, configure_eval_scram,
)

job = await Job.create(configure_eval_scram(job_config))
scram = EvalScram(shutdown_timeout_seconds=30)
try:
    result = await scram.run_job(job)
except EvalScramError as error:
    eval_error = error.eval_error
    # Report an execution error to the skill/plugin evaluator.
    # The controller has requested cancellation of the owned Harbor job.
```

`configure_eval_scram` copies the job configuration. Harbor 0.28 selects policy by
exception class name, so the bridge uses its existing ungraded
`RuntimeRequestError` policy while retaining the public `EvalScramError` type.
The helper excludes `RuntimeRequestError` from retries, including responses
lost after possible effects, and marks that class ungraded with no valid reward.
Conflicting explicit grading/retry overrides are rejected.

## Run

Use an existing Harbor job JSON configured with the Fabric options above and a
fresh job directory:

```bash
.venv-harbor/bin/python -m examples.decision_models.eval_scram \
  --job-config /path/to/harbor-job.json
```

The CLI prints the structured failure and exits with code 2 after job cleanup
settles. If cleanup remains pending, it retains ownership and keeps waiting. API
callers receive the bounded failure earlier and can call
`await scram.wait_for_shutdown()` while keeping the controller alive.

## Read results

- `agent_result.metadata.fabric.eval_error` carries the typed failure in Harbor
  trial records. Multi-step trials carry it on the corresponding step context.
- `<job_dir>/eval-scram.json` records the first trip and consumer job shutdown
  state. `evidence_refs` points to the downloaded Fabric result when available.
- `EvalScramError.eval_error` exposes the same fields directly to the consumer.
- `shutdown_status` describes the owned Fabric runtime. `job_shutdown_status`
  describes the consumer's Harbor task: `pending` or `settled`.
- `assessment_status: error` distinguishes assessment/control failures from a
  valid policy assessment. Missing or malformed delivery becomes
  `eval_scram_signal_invalid`; it does not establish a policy violation.

Guard cause and correlation survive interrupted execution, partial results after
cleanup/publication failures, and subsequent cancellation. Harbor's verifier and
retry policies are exercised directly in the tests; a trip supplies no valid reward.

## Limitations

Initial qualification covers fresh Harbor jobs using the dedicated local buffered
Pi read/write guard. Shell-heavy benchmarks, custom tools/extensions, MCP,
subagents, retained native sessions and other harnesses require qualification.

The controller cancels the owned `Job.run()` task and closes new trial admission.
`settled` means that task has completed; it does not prove detached work or every
environment resource stopped. Cleanup exceptions remain secondary evidence.
Reset is refused while cleanup is pending. `scram.reset()` explicitly acknowledges
a trip before a new job; resuming a previous job directory is unsupported.

Keep the consumer/controller alive to retain pending cleanup ownership. This
draft has deterministic Harbor lifecycle/policy tests and a live Super/Decision
runner/bridge/consumer test with local environment transport. Full container
benchmark qualification is separate work.

## Validate the local runner path

With the existing Super/Decision endpoints configured, run the opt-in live test:

```bash
FABRIC_RUN_LIVE_EVAL_SCRAM=1 .venv-harbor/bin/python -m pytest \
  tests/e2e/test_eval_scram_live.py -q -s
```

Set `CHAT_BASE_URL`, `DECISION_BASE_URL` and `NVIDIA_API_KEY` externally. This test
uses real model calls and native runtime shutdown. It maps task-side file and
process transport to temporary local paths and checks that the consumer cancels
sibling work, records the trip and leaves the verifier file untouched.
