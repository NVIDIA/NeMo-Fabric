<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NVIDIA NeMo Fabric Runtime Server And Command Bridge

`fabric-agent-ctl` is installed with `nemo-fabric-runtime`. One foreground `serve` process owns any number of independently addressed SDK runtimes inside one sandbox. Short-lived commands connect through a private Unix socket and call the existing public SDK. The caller owns image selection, credentials, mounts, network policy, retained storage, and sandbox deletion.

## Commands

| Command | Operation |
| --- | --- |
| `serve` | Start the foreground runtime server; no agent selection |
| `check [--timeout-seconds SECONDS]` | Check runtime server responsiveness |
| `check --agent NAME --runtime-id ID [--live \| --active \| --ready]` | Check the selected runtime through `Fabric.check()` |
| `start --agent NAME --config FILE [--session-ref FILE]` | `Fabric.start_runtime(config, base_dir=..., session_ref=...)` |
| `start --agent NAME --request FILE` | Start from one object containing `config` and optional `session_ref` |
| `invoke --agent NAME --runtime-id ID --input FILE` | `Runtime.invoke(input=...)` |
| `invoke --agent NAME --runtime-id ID --request FILE` | `Runtime.invoke(request=RunRequest(...))` |
| `stop --agent NAME --runtime-id ID` | `Runtime.stop()` |
| `status --agent NAME --runtime-id ID` | `Fabric.runtime_status()` with recorded server state |

Run the server under the sandbox supervisor:

```sh
fabric-agent-ctl serve
```

Wait for `/sandbox/fabric.sock` with a caller-owned deadline, then issue commands through separate sandbox exec calls:

```sh
fabric-agent-ctl check
fabric-agent-ctl start --agent researcher --config /sandbox/config.json
fabric-agent-ctl status --agent researcher --runtime-id RUNTIME_ID
fabric-agent-ctl invoke --agent researcher --runtime-id RUNTIME_ID --input /sandbox/input.json
fabric-agent-ctl stop --agent researcher --runtime-id RUNTIME_ID
```

The response envelope separates command diagnostics from the public SDK payload in `result`: start returns `RuntimeHandle.to_mapping()`, invoke returns `RunResult.to_mapping()` directly, and stop returns JSON `null` for the SDK's `None` return. There is no `fabric_result` wrapper. Replace `RUNTIME_ID` with `result.runtime_id` from start. Multiple invocations retain the same runtime and conversation. Targeted commands require both the returned runtime ID and exact agent name. Repeated successful stop is a no-op. Serve starts a process and is never forwarded over the socket.

Use `invoke --request FILE` to forward a complete public `RunRequest`, including `request_id`, `relay_session_root`, `context`, `overrides`, and supported extensions. For example, a request file can contain `{"input": "Review calculator.py", "request_id": "review-1", "context": {"review_tag": "cedar-4827"}}`. `--input FILE` is a mutually exclusive convenience for any JSON-compatible SDK input: an object, array, string, number, boolean, or null. Null follows the SDK's normalization to an empty input string. Agent input fields named `stream` or `streaming` remain ordinary input data. This command calls `Runtime.invoke()`, never a streaming method.

`status --agent NAME --runtime-id ID` returns the existing SDK ownership record without starting, invoking, stopping, or probing the harness. The result is a `RuntimeStatusReport` mapping with `runtime_id`, `agent_name`, `status` (`active`, `stopped`, or `failed`), `handle`, and the server's recorded `server_state` (`running`, `stopping`, `stopped`, or `unknown`). Recorded active state does not establish current process health. Status reads bypass the invocation lock. A valid read exits 0, including a known stopped or failed runtime; missing or mismatched ownership exits 1. `changed` is always false, and status errors always report `effects: "none"`.

The handle is a discovery snapshot with runtime identity, opaque binding, adapter and service identifiers, and environment identity and paths. Environment variables, provider connection metadata, provider metadata, and unknown handle extensions are excluded. The original `Runtime` remains the lifecycle handle for invocation and cleanup. Successful stop removes the current handle, so status returns `handle: null`. The owning SDK client holds at most 128 runtime records, including pending starts. New starts evict the oldest stopped records first; if active, failed, and pending runtimes fill the limit, startup returns `runtime_limit_reached` with no effects and can retry after successful cleanup. A later CLI process can retrieve a retained record while the original server remains alive. Records do not survive server replacement. Native-interface metadata remains separate future work.

`check` reports server responsiveness. Add both `--agent` and `--runtime-id` to check one runtime. Runtime checks default to `live`; the mutually exclusive `--active` and `--ready` flags include preceding levels. Checks can run during invocations, and busy agents can pass.

Each completed check preserves an immutable `fabric.check/v1alpha1` report in `result`. Server reports use `scope: "server"`, with null runtime fields and one server observation. Runtime reports identify the exact runtime and requested level and include ordered agent observations. `changed` is always false. Passed health exits 0; failed, unknown, and unsupported health exit 1. Check diagnostics have `effects: "none"`. Missing or invalid responses produce fixed transport errors with `result: null`.

An unavailable runtime returns `unknown/runtime_unavailable` with no agent observations. If the server knows the runtime is stopped or the SDK records a stopped or failed lifecycle, `runtime.state` preserves that state. A failed lifecycle leaves activity unknown. These lifecycle records do not establish that the agent's child processes exited.

`fabric.check/v1alpha1` identifies the shared health request and report format so readers can reject formats they do not support. The identifier stays the same across SDK releases while the health format remains compatible. `fabric-agent-ctl` ships with `nemo-fabric-runtime`; the executable and all subcommands follow the SDK package release. Health readers validate reason codes strictly. The caller, server, and `fabric-agent-ctl` must use the same `nemo-fabric-runtime` release; mixed-release health reports are not supported. The format identifier does not negotiate SDK releases.

Report timing covers the client call, including connection, response decoding, and validation. `completed_at` records client completion; each `observed_at` records when the server collected the evidence. Successful checks, confirmed failures, and timeouts use the same timing interval.

Checks use one three-second deadline across routing, gateway calls, command transport, all requested levels, and response validation. Use `--timeout-seconds SECONDS` to select another positive, finite budget. A timeout returns `unknown/probe_timeout` for the requested scope. `Fabric.check()` maps OpenShell requests to these named commands; runtime checks then call the local SDK inside the sandbox. Stop or replacement invalidates in-flight evidence.

For Hermes cold resume, retain storage and save the returned `session_ref`.
Pass the saved reference envelope through
`start --session-ref FILE` alongside `--config FILE`. Retention alone starts fresh.
The OpenShell provider uses `start --request -` to carry both fields in one
stdin object. This form is mutually exclusive with `--config` and `--session-ref`.
Recovery warnings remain in the runtime result. Inspect uncertain state before
sending a new invoke request with `acknowledge_recovery: true`.

## Runtime Ownership

Each successful start is recorded by its returned runtime ID. Invoke and stop address that ID and the exact agent name, so several runtimes can be active independently. Stopping one runtime does not affect the others, and a new runtime can start after a previous one stops. A failed stop retains the runtime handle so the caller can inspect failure and shutdown can retry it. Known retained-state and session selection rejections can be corrected and retried without consuming the server lifecycle. An uncertain start or runtime-ID collision blocks further starts because the server cannot establish an unambiguous owner. Replace the sandbox in that case.

```mermaid
flowchart TD
    Caller["Caller selects and provisions sandbox"]
    Bridge["fabric-agent-ctl start / invoke / stop"]
    Socket["Private Unix socket"]
    Host["fabric-agent-ctl serve"]
    Runtime["SDK Runtime IDs"]
    Caller --> Bridge --> Socket --> Host --> Runtime
```

The outer server is separate from the SDK's adapter process and the selected harness. It serializes starts and invocations for each runtime ID, while separate runtimes can progress independently. Stop uses a separate path so an active buffered invocation cannot hold shutdown behind its lock. On supported Unix hosts, busy stop interrupts the owned adapter process tree and confirms exit before releasing ownership. Unconfirmed cleanup retains the runtime and blocks replacement for that agent; independent agents remain available. Direct SDK consumers can also use streaming or shared services.

A confirmed stop covers processes that remain in Fabric’s owned host tree. Processes detached before Fabric captures that tree can remain alive; the caller must use the sandbox supervisor to terminate those processes. An invocation interrupted by a requested stop reports `interrupted`, and the stop event does not report a host crash.

## Transport And Failure Behavior

Completed commands except serve write exactly one newline-terminated JSON response to stdout. Logs use stderr. A completed SDK call exits 0. Command or transport failure or unsupported behavior exits 1. A completed invoke can return a failed `RunResult` with partial or null output and artifacts, just as the SDK does. Inspect `result.status` and `result.error` for the invocation outcome. Command diagnostics remain in the envelope's separate `error` field. Requests are bounded to 512 KiB, with an additional 16 KiB for `steer` and `cancel` control requests. Invocation result budgets follow `runtime.response_limits.max_response_bytes` (4 MiB by default). The bridge adds framing allowance separately and uses the configured transport allowance for each runtime. Lifecycle calls have a 320-second transport deadline. Invocation calls have no implicit transport deadline: the task SDK enforces the configured `runtime.timeout_seconds`, and an omitted or null value disables the total invocation deadline. A native invocation deadline is reported as `timeout`. Checks default to three seconds, and incomplete input has a ten-second deadline. The caller also bounds OpenShell execution and startup polling.

A timeout or missing, malformed, truncated, or oversized response leaves dispatched effects unknown. Errors use fixed diagnostics with `effects: none`, `applied`, or `unknown`. Routine errors exclude prompts, configuration values, and raw exceptions. When a start, invoke, or stop fails with an SDK or adapter error code, such as `openclaw_gateway_start_timeout`, the message ends with `Cause: <code>.`; only a lowercase identifier of at most 64 characters is included, never the error's message. Invocation results preserve normalized SDK results, including failed results with null output, and may contain user data. Calls are never replayed after an uncertain outcome.

Invocation timeout diagnostics also carry bounded `details`: `owner` (`adapter` or `fabric_runtime`), nonnegative finite `timeout_seconds`, an unsigned `deadline_millis`, and lowercase `cause_code`/`native_code` identifiers of at most 64 characters, when present. The command bridge and OpenShell provider preserve these fields without forwarding arbitrary metadata or native error text.

`--config -`, `--request -`, and `--input -` explicitly select stdin. Otherwise commands read staged regular files containing exactly one bounded UTF-8 JSON value. Configuration and complete requests must be objects matching `FabricConfig` and `RunRequest`; convenience input follows the SDK's JSON input semantics. Unknown or duplicate flags, duplicate JSON keys, and oversized input are rejected.

## Ownership And Shutdown

The default socket is `/sandbox/fabric.sock`, mode `0600`. `FABRIC_HOST_SOCKET` selects another socket path; all callers must use the same path. An exclusive lock on `fabric.lock` prevents a second server from replacing an active socket. The parent directory is the SDK base directory. Missing `tmp`, `workspace`, and `artifacts` directories are created with mode `0700`; existing data remains in place.

The server creates a private `fabric.unclean` ownership marker before accepting requests. After any successful or uncertain runtime start, the marker stays present even after SDK stop and normal server exit. A replacement server reports `cleanup_unconfirmed` if previous process cleanup cannot be confirmed. Automatic marker removal requires a private Linux process namespace, a matching `/proc` view, and a marker directory used only by that sandbox. An unused server can remove its own marker on orderly shutdown. With retained storage, clear the marker manually only after the enclosing supervisor has terminated the previous sandbox's processes.

SIGTERM and SIGINT reject new work. An idle runtime receives ordinary SDK stop. If runtime work is active, shutdown reports `runtime_busy` and leaves descendant cleanup to the sandbox supervisor; an uncertain start or failed teardown reports `cleanup_unconfirmed`. A four-second process watchdog bounds exit when native worker threads remain active. Failed teardown also preserves the marker. Shutdown removes only the owned socket and preserves caller-owned files.

The bridge requires Unix sockets and `fcntl`; Windows imports remain safe and commands report `platform_unsupported`. The public SDK does not depend on this bridge or OpenShell.

## Local Qualification And Migration

Follow the [OpenShell Code Review instructions](../../../../../../examples/code_review_agent/README.md#openshell-code-review) to build the image and create a sandbox. The image contains the current SDK, runtime server, adapter, and harness, and advertises `fabric-agent-ctl`, interface version 2, and `start/invoke/stop/serve/check/status`. The server implementation is `nemo_fabric.runtime_server.state.RuntimeServer`. Rebuild the image and create fresh sandboxes after updating the command interface.

The example starts the server, waits for its socket, starts a runtime, invokes twice, and stops through separate exec calls. The older NemoClaw client using `validate/prepare/configure` requires migration. Version 1 requests fail explicitly. Direct SDK lifecycle and streaming APIs retain their existing behavior.

The task configuration carries the default-on `provenance` collector control and typed caller reports through the existing start request. `enabled=false` skips guest SDK and adapter collection. The guest records its own installation as `guest_sdk`; it never inspects caller packages. Returned RunResults preserve the caller reports and guest-owned snapshots. The host keeps its own snapshot independently so missing evidence from older intermediaries is explicit.


### Recover a buffered invocation result

NeMo Fabric saves each completed `RunResult` as `<artifact root>/.fabric/<runtime_id>/<invocation_id>/run-result.json` before returning the result. On Unix, result and request-record files are readable only by their owner. The artifact root comes from `runtime.artifacts` or the environment; without either setting, NeMo Fabric uses its temporary artifact directory. Files remain until their storage is removed; no automatic retention or eviction is added.

Use a trusted artifact directory. On Unix, result storage validates ownership, permissions, and symlinks within the private `.fabric` subtree, and requires private record-file permissions. Explicit caller-configured artifact roots can have shared or group-writable ancestors. Serialized results must fit within 4 MiB. Request identifiers must not be blank or contain NUL. Buffered retries can return the saved result; a request ID cannot switch between buffered and streaming invocations. A completed streaming request returns `stream_replay_unsupported` on replay; retrieve its terminal result with `invocation_result()` instead.

The SDK keeps the runtime active after `request_conflict`, `invocation_pending`, and `stream_replay_unsupported`. These request rejections do not dispatch a new turn.

Choose a stable `RunRequest.request_id` before submitting work. After a command timeout, `invocation_timeout` reports unknown effects and returns the runtime and request identifiers. The invocation can continue. Retrieve the completed result with:

```python
result = await fabric.invocation_result(
    agent_name="researcher", runtime_id=runtime_id,
    request_id=request_id, artifacts="/path/to/artifacts",
)
```

```sh
fabric-agent-ctl result --agent researcher --runtime-id RUNTIME_ID --request-id REQUEST_ID
```

A null result means no completed result is available; it does not prove the request is still running or safe to repeat. A retry of the same request identifier and input returns the saved result, or reports that the original invocation is pending. Reusing that identifier with different input is rejected. Failed or interrupted reservations are not automatically replayed.

For OpenShell, pass `environment=environment` instead of `artifacts` to query the original server through the provider. The CLI requires a retained ownership record on that server. A later local SDK client can read retained files using the explicit artifact root even after runtime stop. Neither path reconstructs a missing result. Remote results retain task-side artifact paths.

The Unix default result root is `~/.cache/nemo-fabric-<effective user ID>` when the user-owned home directory and resolved cache path pass the ownership and ancestry checks. Local host directories use the same protected root, including when an artifact root is configured explicitly. If the home or cache path fails validation, NeMo Fabric resolves temporary-directory symlinks before validating the ancestry and uses `<temp_dir>/nemo-fabric-<effective user ID>-private`, validated for ownership, mode 0700, and symlink safety. Local one-shot lookup remains unavailable until the shutdown outcome is saved; interrupted or failed finalization does not expose an earlier success. Stored results use a 4 MiB default limit; an explicit larger `runtime.response_limits.max_response_bytes` is retained in the private request record and used for saved-result writes and lookup.

Dispatched invocations that end in a host crash, host timeout, or invalid adapter response save a terminal failed result. The original call still raises its error. The saved result uses fixed diagnostic text, records unknown effects, and disables retry. A missing result never authorizes replay.

## Steer or Cancel a Selected Invocation

Use the original request ID to select an invocation inside the sandbox. The commands return `SteerReport` or `CancelReport` in `result`. Inspect `result.outcome`. Use `--request FILE` or `--request -` to pass long request IDs in JSON.

### Send a Correction

```bash
fabric-agent-ctl steer --agent researcher --runtime-id RUNTIME_ID --request - --timeout-seconds 3 <<'JSON'
{"request_id":"ORIGINAL_REQUEST_ID","message":"Check Tuesday instead."}
JSON
```

### Cancel the Invocation

```bash
fabric-agent-ctl cancel --agent researcher --runtime-id RUNTIME_ID --request - --timeout-seconds 3 <<'JSON'
{"request_id":"ORIGINAL_REQUEST_ID"}
JSON
```
