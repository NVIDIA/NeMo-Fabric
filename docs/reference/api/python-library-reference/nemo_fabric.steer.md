---
title: "Steer an Active Turn"
slug: "/reference/api/python-library-reference/steer"
description: "Correct an active Hermes invocation using Hermes’s native ordering."
---
<!-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0 -->

# <kbd>module</kbd> `nemo_fabric.steer`

Typed request and report for controlling one original invocation.



---


## <kbd>class</kbd> `SteerRequest`

Select the original request and bound the control operation's wait.



### Fields

The model defines the following fields:

| Field | Type | Required | Default | Constraints | Description |
| --- | --- | --- | --- | --- | --- |
| `request_id` | `str` | Yes | — | `MinLen(min_length=1), _PydanticGeneralMetadata(pattern='^[\\u0009-\\u000d\\u0020\\u0085\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000]*[^\\u0000\\u0009-\\u000d\\u0020\\u0085\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000][^\\u0000]*$')` | — |
| `timeout_seconds` | `float` | No | `3.0` | `Gt(gt=0), Le(le=300)` | — |
| `message` | `str` | Yes | — | `MinLen(min_length=1), MaxLen(max_length=2048), _PydanticGeneralMetadata(pattern='^[\\s\\S]*[^\\u0009-\\u000d\\u001c-\\u0020\\u0085\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000][\\s\\S]*$')` | — |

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


## <kbd>class</kbd> `SteerReport`

Outcome for the selected invocation.

``accepted`` confirms receipt. Hermes may discard an unconsumed correction when the turn ends. ``applied`` confirms observation in the turn context.



### Fields

The model defines the following fields:

| Field | Type | Required | Default | Constraints | Description |
| --- | --- | --- | --- | --- | --- |
| `agent_name` | `str` | Yes | — | `MinLen(min_length=1)` | — |
| `runtime_id` | `str` | Yes | — | `MinLen(min_length=1)` | — |
| `request_id` | `str` | Yes | — | `MinLen(min_length=1)` | — |
| `invocation_id` | `str \| None` | Yes | — | `MinLen(min_length=1)` | — |
| `outcome` | `Literal['accepted', 'applied', 'rejected', 'unsupported', 'unknown']` | Yes | — | — | — |
| `reason_code` | `str \| None` | Yes | — | `_PydanticGeneralMetadata(pattern='^[a-z][a-z0-9_]{0,63}$')` | — |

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


### <kbd>classmethod</kbd> `from_mapping`

```python
def from_mapping(value)
```

Validate a report returned by the owning runtime.

---


### <kbd>method</kbd> `to_mapping`

```python
def to_mapping()
```

Return a detached JSON-compatible report.




---

_This file was automatically generated via [lazydocs](https://github.com/ml-tooling/lazydocs)._
