---
title: "Eval SCRAM"
slug: "/reference/api/python-library-reference/eval-scram"
description: "Propagate guard failures and stop an owned Harbor evaluation job."
---
<!-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0 -->

# <kbd>module</kbd> `nemo_fabric.integrations.harbor.eval_scram`

Structured guard failures and an opt-in consumer that stops a Harbor job.

**Global Variables**
---------------
- **TYPE_CHECKING**

---


## <kbd>function</kbd> `configure_eval_scram`

```python
configure_eval_scram(config: 'JobConfig') → JobConfig
```

Copy a Harbor JobConfig with nonretryable, ungraded bridge execution errors.

Harbor 0.28 chooses policy by exception class name. RuntimeRequestError also covers lost/malformed runner responses: replay is unsafe in an armed job.


---


## <kbd>class</kbd> `EvalScramFailure`

Consumer-facing execution error; never a verifier reward.



### Fields

The model defines the following fields:

| Field | Type | Required | Default | Constraints | Description |
| --- | --- | --- | --- | --- | --- |
| `contract_version` | `Literal['fabric.eval_scram/v1alpha1']` | No | `'fabric.eval_scram/v1alpha1'` | — | — |
| `code` | `Literal['tool_guard_trip', 'eval_scram_signal_invalid']` | No | `'tool_guard_trip'` | — | — |
| `retryable` | `Literal[False]` | No | `False` | — | — |
| `reason_code` | `str` | Yes | — | `MinLen(min_length=1), MaxLen(max_length=160)` | — |
| `assessment_status` | `Literal['valid', 'error']` | Yes | — | — | — |
| `shutdown_status` | `Literal['pending', 'confirmed', 'failed', 'unknown']` | Yes | — | — | — |
| `runtime_id` | `str \| None` | No | `None` | — | — |
| `invocation_id` | `str \| None` | No | `None` | — | — |
| `request_id` | `str \| None` | No | `None` | — | — |
| `tool_call_id` | `str \| None` | No | `None` | `MaxLen(max_length=256)` | — |
| `policy_digest` | `str \| None` | No | `None` | `_PydanticGeneralMetadata(pattern='^[a-f0-9]{64}$')` | — |
| `trial_id` | `str \| None` | No | `None` | — | — |
| `trial_name` | `str \| None` | No | `None` | — | — |
| `job_id` | `str \| None` | No | `None` | — | — |
| `evidence_refs` | `list[str]` | No | `list()` | `MaxLen(max_length=4)` | — |
| `job_shutdown_status` | `Literal['not_requested', 'pending', 'settled']` | No | `'not_requested'` | — | — |
| `evidence_error` | `Literal['write_failed'] \| None` | No | `None` | — | — |
| `job_cleanup_error_type` | `str \| None` | No | `None` | — | — |

---

### <kbd>property</kbd> model_extra

Get extra fields set during validation.



**Returns:**
  A dictionary of extra fields, or `None` if `config.extra` is not set to `"allow"`.

---

### <kbd>property</kbd> model_fields_set

Returns the set of fields that have been explicitly set on this model instance.



**Returns:**
  A set of strings representing the fields that have been set,  i.e. that were not filled from defaults.



---


### <kbd>classmethod</kbd> `from_result`

```python
def from_result(result: RunResult) -> EvalScramFailure | None
```

Use outer result identity; invalid evidence cannot become a valid assessment.


---


## <kbd>class</kbd> `EvalScramError`

A latched guard failure, available without parsing an exception message.


### <kbd>method</kbd> `__init__`

```python
def __init__(eval_error: EvalScramFailure)
```









---


## <kbd>class</kbd> `EvalScram`

Consumer-owned fail-fast controller for a fresh Harbor job.

A trip cancels the owned Job.run task, which cancels its TaskGroup. The bridge never fabricates asyncio cancellation from an invocation outcome.


### <kbd>method</kbd> `__init__`

```python
def __init__(*, shutdown_timeout_seconds: float = 30)
```








---


### <kbd>method</kbd> `observe_trial`

```python
async def observe_trial(event: TrialHookEvent) -> None
```

Observe AGENT_END promptly and END as a fallback, including step contexts.

---


### <kbd>method</kbd> `reset`

```python
def reset() -> None
```

Explicitly acknowledge a trip before a new job; never reset active cleanup.

---


### <kbd>method</kbd> `run_job`

```python
async def run_job(job: Job) -> JobResult
```

Run an owned job with explicit policy and return its result or typed trip.

Pending cleanup remains owned by this controller; reset is refused until it settles. Reopening an existing job directory is intentionally rejected.

---


### <kbd>method</kbd> `wait_for_shutdown`

```python
async def wait_for_shutdown() -> bool
```

Wait up to the configured budget for pending owned-job cleanup.




---

_This file was automatically generated via [lazydocs](https://github.com/ml-tooling/lazydocs)._
