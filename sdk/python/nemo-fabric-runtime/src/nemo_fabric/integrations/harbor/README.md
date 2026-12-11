<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Harbor Integration

Use `nemo_fabric.integrations.harbor:FabricAgent` to run NVIDIA NeMo Fabric
adapters in Harbor tasks. Harbor options select the model, harness, skills, MCP
servers, tool policy, and telemetry; `FabricAgent` translates them into one
typed `FabricConfig` for the task run.

Harbor's `skills_dir` is a task-side collection containing `<skill_name>/SKILL.md` directories. The task runner expands its immediate entries into individual NeMo Fabric skills in name order and keeps the configured skills mode: when `config.skills.directories` is set, it appends one `SkillDirectory(skill=...)` entry per task skill; otherwise it appends to `config.skills.paths`. Explicit entries are preserved and paths that resolve to an existing skill entry or path aren't added twice. An empty collection adds no skills. Missing collections and entries without a regular `SKILL.md` file fail before harness execution; skill contents are still validated by the selected adapter. Collection paths are resolved inside the task environment, relative to `fabric_config_base_dir` when not absolute, never through the host filesystem. Use matching NeMo Fabric versions on the host and in the task environment for this transport contract.

Refer to the [Harbor example](../../../../../../../examples/harbor/README.md)
for runnable SWE-Bench commands, configuration variations, reward checks, and
Relay artifacts.

## Complete Model Configuration

Use `fabric_model_config` for a complete public [`ModelConfig`](https://github.com/NVIDIA/NeMo-Fabric/blob/main/sdk/python/nemo-fabric-runtime/src/nemo_fabric/models.py), including `max_tokens`, `temperature`, `top_p`, `settings`, and adapter-declared top-level extensions. The selected descriptor determines which fields the adapter supports. Unknown fields and invalid values fail host preflight. This option requires host descriptor metadata from the matching catalog or `fabric_adapter_descriptor`.

For programmatic jobs on Harbor 0.24, set `AgentConfig.kwargs["fabric_model_config"]` to `model.model_dump(mode="json")` and include the selected `fabric_adapter_id` in the same kwargs mapping. That Harbor version can reject job resume when a kwarg retains a typed Pydantic object because its saved defaults differ. Direct `FabricAgent` construction also accepts a `ModelConfig` instance.

For example, after installing the matching Pi adapter and harness in your task image, configure an unknown model with Pi's top-level catalog metadata:

```bash
harbor run --path ./task --agent-import-path nemo_fabric.integrations.harbor.fabric_agent:FabricAgent \
  --ak fabric_adapter_id=nvidia.fabric.pi \
  --ak 'fabric_model_config={"provider":"openai","model":"example/custom-model","base_url":"https://model.example.com/v1","api_key_env":"MODEL_API_KEY","api":"openai-completions","context_window":32768,"max_tokens":2048,"input":["text"],"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0}}' \
  --ae 'MODEL_API_KEY=${MODEL_API_KEY}'
```

Replace the model ID, endpoint, and limits with your served model's values. The host and task must use compatible NeMo Fabric packages and descriptor metadata. Pi's `api`, `context_window`, `input`, and `cost` are top-level extensions; putting them under `settings` is invalid. Set all four cost rates to the model's known per-million-token prices; use zero only for a model you explicitly treat as unpriced. Descriptor admission validates supplied fields. Pi's installed catalog membership and completeness checks for unknown models remain startup checks; native catalog models can inherit their metadata.

Existing `--model`, `fabric_model_provider`, `fabric_model_base_url`, `fabric_model_api_key_env`, and `fabric_model_settings` calls remain supported. When combined with `fabric_model_config`, each explicitly supplied duplicate must equal the corresponding field in the complete object; conflicts are errors. The complete object's provider is explicit, with no provider inference or field merging. Keep credentials in Harbor's managed environment and name them with `api_key_env`; inline keys and credentials in endpoint URLs are rejected.

## Model Provider

Omit `fabric_model_provider` to retain provider inference from the model name. Override it only when the selected adapter requires a different value; an OpenAI-compatible endpoint alone is not a reason to set `openai`. For adapters that honor `models.default.provider`, such as Qwen, use `fabric_model_provider=openai` for an OpenAI-compatible endpoint whose served model ID starts with another vendor prefix. For example, combine it with `model_name="nvidia/nemotron-3-ultra-550b-a55b"` and `fabric_model_base_url` to select the OpenAI protocol while preserving the exact served model ID. Without an override, the provider is inferred from the model prefix as before. The override requires a model and remains subject to the selected adapter’s model schema. Mini-SWE and OpenHands construct their LiteLLM model name from both the provider and model ID. With provider `nvidia`, both adapters prepend `nvidia_nim/` unless that prefix is already present. With other providers, they prepend `<provider>/` only to slash-free model IDs and preserve IDs that contain `/`. Selecting `openai` for the `nvidia/...` example therefore prevents adding `nvidia_nim/`; it does not add an `openai/` prefix. LiteLLM cannot infer a provider from that unchanged `nvidia/...` ID, so keep the inferred `nvidia` provider for Mini-SWE and OpenHands in this example.

## Model Settings

Pass adapter-declared model settings with `fabric_model_settings`, for example
`--ak 'fabric_model_settings={"cost_tracking":"disabled"}'` for an explicitly
unpriced Mini-SWE model. Pair that policy with a positive `fabric_max_turns`.
The bridge copies these settings into `models.default.settings`; the selected
adapter's model schema and runtime validation still apply. This option requires
a model. Keep credentials in managed environment variables, outside model
settings. This option applies to the SDK bridge; native Harbor owns a separate
implementation.

## Credential Transport

Use `fabric_model_api_key_env` to name the model credential variable. The name
must match Harbor's redaction policy, for example `MODEL_API_KEY`. Names such as
`MODEL_DSN` are rejected during options validation, including Harbor preflight.
Supply literal credentials through Harbor's managed `extra_env` (`--ae`).
In `fabric_environment_env`, sensitive entries must use host-variable references
such as `{"MODEL_API_KEY": "${MODEL_API_KEY}"}` without inline defaults.
The bridge resolves these references with Harbor's utilities and merges them into
Harbor's managed environment and redaction
inputs, rejects conflicting values, and transports only variable names in the
retained run specification. The task runner resolves those names from its
execution environment; a missing variable fails with a name-only diagnostic.
This keeps raw credentials out of Harbor's top-level job configuration, which
is outside its trial-directory scrubber.

Non-sensitive settings such as `RUN_MODE` can use arbitrary valid environment
variable names. Harbor does not scrub their values. Use names recognized by
Harbor's `is_sensitive_env_key` policy for all credentials, including credentials
other than the configured model key; the bridge cannot infer secrets from values.

Deploy matching bridge and runner versions: a runner predating name-only transport cannot read the new payload. Do not put credentials in harness settings or native configuration files.

## Execution Outcomes

The task runner writes normalized evidence before exiting nonzero for failed or cancelled runs. The bridge downloads that evidence before reporting a Harbor execution failure or cancellation, including when the runner exits nonzero. A completed answer can still receive verifier reward zero; verifier scoring is not an execution failure. A missing or malformed result does not hide an available process failure.

Lifecycle failures before a normalized result is available produce a separate `runner_error` record. Core host-operation deadlines (`host_timeout`) and adapter lifecycle deadlines reported with canonical code `timeout` retain the lifecycle stage and structured `details`. Runtime deadlines include `owner: "fabric_runtime"`, `timeout_seconds`, and `cause_code: "host_timeout"`. Adapters normalize native execution deadlines at their boundary, with their own owner, limit, and native cause; the bridge does not inspect harness IDs, native error-code lists, or diagnostic text.

Only canonical `timeout` failures at stage `invoke` raise Harbor's `AgentTimeoutError` and remain eligible for verification. Startup and shutdown deadlines, ordinary runtime failures, and configuration errors raise `RuntimeError` and skip verification. Equivalent runtime and adapter invocation deadlines use the same policy. The verifier still owns the reward.

Harbor versions with [phase timeout ownership](https://github.com/harbor-framework/harbor/pull/3376) preserve the inner exception and its actual deadline. Older Harbor versions catch all nested `TimeoutError` subclasses and can still overwrite the trial exception message with their outer budget, even when that budget did not expire. The downloaded NeMo Fabric evidence retains the original deadline and cause in either case; this NeMo Fabric change alone does not fix Harbor's phase ownership.

Cancellation takes precedence. An invocation with status `cancelled` becomes a trial execution error and retains its normalized status; it does not interrupt the Harbor job. Actual orchestration cancellation still propagates as `asyncio.CancelledError`.

Raised lifecycle failures retain an optional versioned `evidence` object beside `runner_error`. It records only obtained identities, cleanup events, selected software evidence, validated persisted stats and artifact references. Each dimension has explicit coverage; missing usage and cost remain unknown, and absent samples are not reconstructed. A result obtained before a later publication failure is retained as `partial_result`, without changing the failure into a successful run. Partial usage remains evidence and does not populate Harbor's final accounting totals.

The envelope limits inline evidence to 256 KiB, artifact and telemetry references to 64 entries each, and lifecycle events to 256. Malformed optional observations are marked invalid while the original runner error and valid sibling observations remain available. Stats recovery reads only a matching invocation summary under the obtained runtime's configured artifact root; it does not parse raw invocation payloads or scan shared temporary storage. Sampling-disabled failures can therefore lack persisted stats. Abrupt process termination can prevent any failure envelope from being written.

Use matching host bridge and task runner versions when enabling this transport. The new consumer accepts legacy error-only documents. Older consumers reject the new optional field rather than silently interpreting an incompatible failure document.

## Finalized Telemetry Artifacts

With `fabric_telemetry=relay`, add
`--ak 'fabric_relay_export={"atif":{"include_observed_events":false,"include_llm_requests":false},"atof":{"enabled":false}}'`
to omit both optional ATIF payloads and disable raw ATOF export. The three
switches are independent. Omitted ATIF switches defer to Relay, and ATOF stays
enabled by default. Explicit ATIF switches require Relay 0.11.0 or later in
the task environment. The finalized trajectory is still collected and
validated. Check that custom verifiers can use the retained evidence.

The task runner validates telemetry after the one-shot NeMo Fabric runtime shuts down. For Relay trajectories finalized during shutdown, it reads the runtime-owned plugin configuration and collects local ATIF files from that runtime's configured output directory. It validates the trajectory before promoting it to Harbor's `agent/trajectory.json`; ambiguous or malformed artifacts remain telemetry failures rather than changing the verifier reward. Remote-only output and nested filename templates are not collected by this fallback. Adapter invocation results and multi-turn behavior are unchanged.

## Required Trajectory

`--ak 'fabric_trajectory={"required": true}'` requires a valid canonical ATIF
trajectory for each trial. Host construction selects Relay ATIF from the
adapter descriptor, enabling Relay when `fabric_telemetry` is unset, and fails
with `trajectory_unsupported` or `trajectory_source_disabled` otherwise. When it enables Relay this way, raw ATOF export stays off unless `fabric_relay_export` sets `atof.enabled`. The
task runner writes a `trajectory` verdict into `telemetry-validation.json`.
After a completed run, the host fetches that verdict and the canonical file,
checks the hash and Harbor's `Trajectory` model, and raises
`FabricTrajectoryError` with a `trajectory_*` code when the trajectory is not
usable. In a single-step trial Harbor then skips the verifier, so the attempt
is unscored. Harbor's multi-step trials still run each step's verifier after an
agent error, so there the error and verdict are recorded but scoring is not
prevented. The
completed invocation's accounting is kept, invocation failures take
precedence, and the verdict is recorded as `metadata.fabric.trajectory_evidence`.
The recorded SHA-256 covers the task-side `trajectory.json` before Harbor's
final credential scrub. Harbor may change the archived file's bytes when it
scrubs, so compare the digest with the task-side file rather than the archive.

### Several Relay Files In One Trial

Relay writes one ATIF file per turn, and some harnesses finalize more than one
session in a trial. The task runner groups the files by ATIF `session_id`:

- **One session, several turns.** For example, a Claude Code background
  command whose completion arrives as a new turn. The turns are merged into one
  trajectory in time order, with steps renumbered from 1. A `final_metrics`
  total is summed only when every turn reports it; otherwise it stays unknown.
  The verdict lists each source file under `merged`, and `source` is `null`.
  Under `"canonical"` retention, each merged source is removed after the
  merged file is verified; one that cannot be removed stays in place with
  `retained: true` in its `merged` entry, and its artifact reference is kept.
  A `continued_trajectory_ref` from one merged turn to the next is dropped,
  since that turn is now in the merged file; one from the last turn to a file
  outside the merge is kept, rewritten if needed to resolve from the agent
  directory.
- **Several sessions, one declared by the adapter.** Sessions found only after
  shutdown, such as Hermes's post-task skill review, are left in place and
  listed under `excluded` with reason `not_attributed_to_invocation`.
- **Anything else** fails with `trajectory_ambiguous`. This covers several
  sessions without exactly one declared, and, when a session's turns are
  merged, turns from different agents or with a step that lacks a valid
  timestamp. Each merged turn spans its earliest to latest step timestamp,
  and the turns' spans must not overlap; steps within one turn need not be
  in time order, because Relay can stamp a turn's closing step before the
  step that precedes it. A session in a single file is not checked for
  timestamps. Merging is also ambiguous when a turn's
  `continued_trajectory_ref` points to a merged turn other than the next one,
  or leaves the merge before the last turn, and, where Relay records turn
  scopes, when the files are not consecutive turns (`turn_index`) of one
  session instance in time order.

### Trajectory Retention

`fabric_trajectory.retention` controls the promoted trajectory's source. The
default, `"diagnostic"`, copies the validated Relay ATIF to `trajectory.json`
and keeps the Relay file. `"canonical"` moves it instead, so the promoted
trajectory is not stored twice: the runner renames the source into place (or
copies, syncs and swaps it in across devices), checks the canonical file's
sha256 against the validated source, and removes the source only after the
hashes match. Any failure to place or verify the canonical file keeps the
source and reports `trajectory_promotion_failed`, which a required trajectory
raises like any other `trajectory_*` code. Two cases still leave other ATIF
files in the trial without a failure: excluded sessions always stay in place,
and if the canonical file verifies but a source cannot be removed, the
trajectory is valid and that source is reported as retained (`source.retained`,
or `retained` in its `merged` entry). The verdict
records `source.retained` and a `relocated` map, and the host applies that map
to the artifact references in `metadata.fabric.artifacts`. The `RunResult`
file keeps the paths the runtime emitted. Choose `"diagnostic"` when debugging
Relay output. Canonical retention requires a task runner from the same
release; the host omits the field in diagnostic mode so older runners still
accept the payload.

## Native Resource Stats

`fabric_system_stats` configures the task-local runner's `FabricConfig.system_stats`. Omission collects all metric groups before and after the invocation. Use `--ak 'fabric_system_stats={"sampling":{"interval_ms":1000,"max_samples":10000}}'` to enable periodic sampling, or `--ak fabric_system_stats=null` to disable invocation stats. Add `"collect":["process","cgroup.cpu"]` to the JSON object to select groups. Empty, duplicate, unknown, and invalid sampling selections fail host preflight.

These options configure NeMo Fabric rather than harness settings or Relay. The result retains `system_stats` and references the raw JSONL and summary artifacts under the task's `/logs/agent/fabric-artifacts` directory, which Harbor collects with agent logs. Artifact paths in the JSON are task-side paths; locate their counterparts under the downloaded trial's `agent/fabric-artifacts` directory. The independent final `resource_snapshot` remains available when invocation stats are disabled. See [Resource Usage and Stats](../../../../../../../docs/sdk/system-stats.mdx) for collection scope and metric interpretation.

## Invocation Accounting

The integration projects normalized `RunResult.usage` into Harbor's `AgentContext` without requiring NeMo Relay or ATIF. Harbor input counts include cache: inclusive NeMo Fabric input is copied unchanged, while exclusive input is combined with cache only when both counts are known. If input semantics are unknown, Harbor input remains unknown unless the adapter explicitly reports zero cache tokens. Legacy results remain valid, but their input count needs explicit cache semantics to populate Harbor's inclusive count; the original values remain in result metadata. Unknown counts and costs remain `None` and reported zeros remain zero; estimates are not promoted to reported cost. When the runner exits without a NeMo Fabric result, the integration sets all four Harbor accounting fields to `None`. ATIF `final_metrics` never fill these fields, because their scope and cache conventions are not verified against the invocation. They are kept under `metadata.fabric.atif_final_metrics` with `source: atif` and `coverage: unverified`. The same collection path applies to unsuccessful results that contain usage.

**Reporting limitation:** Native Harbor trial and job totals sum available values and skip unknown fields. A displayed total can therefore omit usage or cost from steps or trials with unknown values. Do not interpret these aggregates as complete benchmark usage or expenditure when any contributing value is unknown.

## Config Bundles And Discovery

Set `fabric_config_bundle` to upload a host directory to `fabric_config_target` (default: `/tmp/nemo-fabric-config`). The task-side target becomes the configuration base directory. A bundle can contain only installation assets; it does not require an empty `adapters` directory.

When the bundle contains an `adapters` directory, the bridge prepends `adapters` to discovery. An `adapters` child that is a file is invalid. Explicit `fabric_discovery_paths` are preserved in order and resolved inside the task against the configuration base directory, including when the bundle has no adapters. Relative adapter executables retain their descriptor-directory resolution. Missing explicit discovery paths and malformed descriptors still fail during task-side planning.

## Task Runner Interpreter

`fabric_python` selects the task-side interpreter that runs the NeMo Fabric
runner, for example a separate environment that contains a harness and its
adapter. With `fabric_package`, the runner uses the interpreter from the
installed `fabric_venv_path` instead. Unless `ADAPTER_PYTHON` is already set,
the runner interpreter also starts the adapter host.

When the runner interpreter is an absolute path, its directory is appended to the
task's `PATH` for the runner process tree. It is not prepended. The harness's
tool subprocesses inherit this `PATH`, so an agent's bare `pip` or `python`
keeps resolving to the task environment that the task verifier also uses.
Executables that exist only in the runner environment, such as a `nemo-relay`
installed there, remain discoverable. A harness can still run code with its own
interpreter: for example, Hermes `execute_code` runs Python with the Hermes
interpreter, so `sys.executable -m pip` installs into the Hermes environment.

## Host Admission And Task Execution

The `nemo-fabric[harbor]` extra installs a matching
`nemo-fabric-adapter-catalog` release on the Harbor host. The catalog contains
descriptor metadata, not executable adapters. The host does not need to install
each harness SDK to derive the agent's instance capabilities.

`FabricAgent` uses the shared `inspect_adapter()` API to validate supplied descriptor values in memory, including descriptor `config_schema` constraints such as NOOA's required workflow and Deep Agents' explicit local-shell tool policy. It checks `result.issues` and rejects incompatibilities before consuming `result.capability_profile`. Standalone callers must also check issues, and must invoke inspection before scheduling or installation when they need pre-deployment admission. Installed dependencies, Pi native catalog membership, credentials, and endpoint health remain runtime checks. Skills and MCP support come
from the descriptor's accepted configuration sections. ATIF requires a selected
provider that declares ATIF output; Relay also requires an explicitly enabled,
unambiguous observability component. These are admission claims, not proof that
a trajectory was produced.

**Known limitation:** Released Harbor versions that gate trace export on the agent class's static ATIF flag cannot export NeMo Fabric trajectories, even when the selected instance supports ATIF and a trajectory exists. The class default remains conservative. To export through Harbor, use a build containing the fix in [Harbor PR #3596](https://github.com/harbor-framework/harbor/pull/3596), or a subsequent release that includes it. Recorded trajectory artifacts remain available independently of Harbor's exporter.

For an external adapter, pass `fabric_adapter_descriptor=/host/adapter.fabric-adapter.json`
with its canonical descriptor. Separately, use `fabric_discovery_paths` to
locate its executable descriptor inside the task. Host inspection does not read
task-local paths or add catalog resources to execution discovery.

When metadata is unavailable, basic execution remains possible with false
optional-feature claims. Requested skills, MCP, or telemetry fail clearly rather
than being silently dropped. Malformed metadata is an error. Registered workflows
also require host target metadata; missing target metadata always fails admission.

The runner compares the host's normalized descriptor fingerprint with the
descriptor in its actual execution plan before starting the harness. For a
registered workflow, the fingerprint includes both the adapter and target
descriptors, including the factory reference and settings schema. A mismatch
fails with instructions to align the host catalog and task adapter releases or
external metadata. Pin compatible versions in both environments. This check
detects descriptor drift; it is not runtime-observed software provenance.

## Registered Workflow Targets

Set `fabric_workflow_target_id` to run a registered workflow through its selected
adapter. Keep `fabric_adapter_id` explicit; admission rejects a target bound to a
different adapter or an adapter that does not declare workflow target support.
`fabric_workflow_settings` contains construction settings validated against the
target's settings schema, separately from `fabric_harness_settings`. Settings
without a workflow target are rejected.

For example, the registered NOOA coding target uses these Harbor agent options:

```python
FabricAgent(
    logs_dir=logs_dir,
    fabric_adapter_id="nvidia.fabric.nooa",
    fabric_workflow_target_id="nvidia.nooa.coding-agent",
    fabric_workflow_settings={},
    model_name="nvidia/nemotron-3-ultra-550b-a55b",
    fabric_model_base_url="https://your-model-endpoint.example/v1",
    fabric_model_api_key_env="MODEL_API_KEY",
    extra_env={"MODEL_API_KEY": api_key},
)
```

The host loads the target's metadata from the matching adapter catalog without
importing the target factory or harness SDK. For an external target, supply
`fabric_target_descriptor=/host/target.fabric-target.json`, independently of
`fabric_adapter_descriptor`. Install matching executable adapter and target
descriptors in the task environment or locate them through
`fabric_discovery_paths`. A host descriptor path is never task discovery.

Workflow selection uses the same task workspace, skill collection, MCP transport,
and lifecycle as standalone adapters. Optional capabilities still come from the
selected adapter's validated metadata. Admission does not establish successful
execution, verifier reward, complete accounting, or tested skill/MCP behavior.

## Explicit Harness Recipes

The bridge does not inject harness-specific permissions, environment variables,
or turn and timeout limits. Specify those choices in the benchmark recipe through
`fabric_harness_settings`, `fabric_environment_env`, `fabric_max_turns`, and
`fabric_runtime_timeout_seconds`. Omitted values use the adapter's normal
behavior. The example commands include the sandbox and permission settings
needed by their tasks.

### Software Evidence

Harbor initializes one explicit host report with its application/integration, SDK, compiled core and executing interpreter observations. `FabricConfig.provenance.reports` carries that snapshot in the existing runner payload. The guest collects its own inventory; it never inspects the Harbor host. Receiving an old or malformed guest report preserves the invocation outcome and adds an explicit coverage gap while retaining the caller report.

`fabric_provenance` uses the SDK's `ProvenanceConfig` shape and defaults on. Disable new provenance work in both the host and guest with `--ak 'fabric_provenance={"enabled":false}'`. The switch must be supplied before the Harbor agent initializes. Existing stats, telemetry, results and artifact handling continue to use their current controls. See the [software evidence examples](../../../../../../../examples/provenance/README.md) for reproducible local transport tests and their live-dependency limits.
