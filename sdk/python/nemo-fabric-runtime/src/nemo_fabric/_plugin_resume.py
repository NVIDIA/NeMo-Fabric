# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use existing lifecycle calls for a verified, adapter-reported Hermes pause."""

from copy import deepcopy
from contextlib import nullcontext
import json
import hashlib
from pathlib import Path
import re
from time import monotonic
from typing import Any, Callable
from uuid import uuid4

from nemo_fabric.errors import FabricRuntimeError

ADAPTER_ID = "nvidia.fabric.hermes"
RESTART_CODE = "hermes_plugin_restart_required"
MAX_PLUGIN_INVOCATIONS = 32
CONTINUATION = (
    "Continue the current task from the saved conversation. The plugin environment "
    "is now active. Do not repeat completed tool calls or external actions."
)


def restart_marker(plan: dict, runtime: dict, result: dict) -> dict | None:
    """Only a verified Hermes result with durable session identity can stop work."""
    config = plan.get("config", {})
    settings = config.get("harness", {}).get("settings", {})
    reference = runtime.get("session_ref")
    output = result.get("output")
    error = result.get("error") or {}
    marker = output.get("plugin_restart") if isinstance(output, dict) else None
    limited = (
        error.get("code") == "response_limit_exceeded"
        and error.get("metadata", {}).get("limit") == "max_response_bytes"
        and error.get("metadata", {}).get("asset") == "RunResult"
    )
    if limited:
        marker = error["metadata"].get("hermes_plugin_restart")
    if (
        runtime.get("adapter_id") != ADAPTER_ID
        or result.get("adapter_id") != ADAPTER_ID
        or result.get("runtime_id") != runtime.get("runtime_id")
        or result.get("status") != "failed"
        or (error.get("code") != RESTART_CODE and not limited)
        or not config.get("runtime", {}).get("keep_state")
        or not plan.get("capabilities", {}).get("session_resume")
        or not settings.get("sdk", {}).get("enabled", True)
        or not settings.get("plugins", {}).get("auto_inspect", True)
        or not reference
        or reference.get("adapter_id") != ADAPTER_ID
        or reference != result.get("session_ref")
        or not isinstance(marker, dict)
        or not isinstance(marker.get("fingerprint"), str)
        or re.fullmatch("[0-9a-f]{64}", marker["fingerprint"]) is None
        or type(marker.get("before_invocation")) is not bool
    ):
        return None
    return marker


def invoke_with_resume(
    native: Any,
    plan: dict,
    runtime: dict,
    request: dict,
    *,
    on_replacement: Callable[[dict, dict], None],
    on_cleanup: Callable[[dict, dict], None] | None = None,
    attempted: set[tuple[str, str]] | None = None,
    logical_requests: dict | None = None,
    should_resume: Callable[[], bool] = lambda: True,
    replacement_lock: Any = None,
    dispatch_lock: Any = None,
    timeout_seconds: float | None = None,
    before_invoke: Callable[[dict, dict, dict], None] | None = None,
    on_stopped: Callable[[dict, dict, dict, list], None] | None = None,
) -> dict:
    """Cold resume once per session/change; never resubmit a completed tool batch."""
    attempted = attempted if attempted is not None else set()
    current_plan, current_runtime, current_request = (
        deepcopy(plan),
        deepcopy(runtime),
        deepcopy(request),
    )
    logical_requests = logical_requests if logical_requests is not None else {}
    request_key = (
        (runtime.get("session_ref") or {}).get("session_id"),
        request.get("request_id"),
    )
    fingerprint = hashlib.sha256(
        json.dumps(request, sort_keys=True).encode()
    ).hexdigest()
    previous = logical_requests.get(request_key)
    if previous is not None:
        if previous["fingerprint"] != fingerprint:
            raise FabricRuntimeError(
                "The request identifier belongs to different request contents",
                stage="invoke",
                code="request_conflict",
            )
        owner = previous["runtime_id"]
        saved_request_id = previous.get("request_id", request["request_id"])
        if owner != runtime["runtime_id"] or "terminal_error" in previous:
            environment = runtime.get("environment", {})
            agent = plan["agent_name"]
            try:
                if environment.get("provider") == "openshell":
                    encoded = native.invocation_result_environment(
                        json.dumps(environment), agent, owner, saved_request_id
                    )
                else:
                    artifacts = plan.get("config", {}).get("runtime", {}).get(
                        "artifacts"
                    ) or environment.get("artifacts")
                    root = (
                        str(Path(plan.get("base_dir", ".")) / artifacts)
                        if artifacts
                        else None
                    )
                    encoded = native.invocation_result(
                        root, agent, owner, saved_request_id
                    )
                saved = json.loads(encoded)
            except Exception:
                raise FabricRuntimeError(
                    "The earlier request result is unavailable; completed work will not be replayed",
                    stage="result",
                    code="result_unavailable",
                ) from None
            if saved is None:
                raise FabricRuntimeError(
                    "The earlier request result is unavailable; completed work will not be replayed",
                    stage="result",
                    code="result_unavailable",
                )
            if (
                saved.get("runtime_id") != owner
                or saved.get("request_id") != saved_request_id
            ):
                raise FabricRuntimeError(
                    "Saved result does not match its request",
                    stage="result",
                    code="invalid_result_target",
                )
            if "terminal_error" in previous:
                saved["error"] = deepcopy(previous["terminal_error"])
            return saved
        current_request["request_id"] = saved_request_id
        if previous.get("continued"):
            current_request.update(input=CONTINUATION)
            if previous.get("acknowledged"):
                current_request["acknowledge_recovery"] = True
            else:
                current_request.pop("acknowledge_recovery", None)

    def remember(result: dict | None = None, *, submitted: dict | None = None) -> dict:
        submitted = current_request if submitted is None else submitted
        record = {
            "fingerprint": fingerprint,
            "runtime_id": (result or {}).get(
                "runtime_id", current_runtime["runtime_id"]
            ),
            "request_id": (result or {}).get("request_id", submitted["request_id"]),
        }
        if submitted.get("input") == CONTINUATION and submitted != request:
            record["continued"] = True
            record["acknowledged"] = submitted.get("acknowledge_recovery", False)
        logical_requests[request_key] = record
        return record

    def finish(result: dict) -> dict:
        # Core owns the full persisted result. Keep only the original request's
        # fingerprint and owning runtime, so later replacements cannot replay it.
        record = remember(result, submitted=last_submitted)
        if (result.get("error") or {}).get("code") == "hermes_plugin_restart_loop":
            record["terminal_error"] = deepcopy(result["error"])
        return result

    timeout = plan.get("config", {}).get("runtime", {}).get("timeout_seconds")
    if timeout_seconds is not None:
        timeout = (
            min(timeout, timeout_seconds) if timeout is not None else timeout_seconds
        )
    deadline = monotonic() + timeout if timeout is not None else None

    no_turn_dispatched = not (previous or {}).get("continued", False)

    def remaining_time(pause: dict | None) -> float | None:
        if deadline is None:
            return None
        remaining = deadline - monotonic()
        if remaining <= 0:
            if pause is not None:
                remember(pause, submitted=last_submitted)
            if pause is None or (
                no_turn_dispatched
                and not any(
                    warning.get("code") == "session_recovery_required"
                    for warning in current_runtime.get("recovery_warnings", [])
                )
            ):
                raise FabricRuntimeError(
                    "The deadline expired before the invocation was dispatched.",
                    stage="invoke",
                    code="invocation_deadline_elapsed",
                )
            raise FabricRuntimeError(
                "The invocation deadline expired before Hermes could continue",
                stage="invoke",
                code="timeout",
            )
        return remaining

    result = None
    last_submitted = current_request
    for slots_left in reversed(range(MAX_PLUGIN_INVOCATIONS)):
        if result is not None and not should_resume():
            return finish(result)
        if before_invoke is not None:
            before_invoke(current_plan, current_runtime, current_request)
        if result is not None and not should_resume():
            return finish(result)
        arguments = (
            json.dumps(current_plan),
            json.dumps(current_runtime),
            json.dumps(current_request),
        )
        budget = None
        if result is not None:
            # Claim dispatch after preparing the request. Cancellation and public
            # stop use the same lock to mark continuations as no longer allowed.
            with dispatch_lock if dispatch_lock is not None else nullcontext():
                if not should_resume():
                    return finish(result)
                budget = remaining_time(result)
                if not should_resume():
                    return finish(result)
                # An indeterminate result must not turn an original ID into
                # a fresh invocation on retry.
                remember()
        elif timeout_seconds is not None:
            budget = remaining_time(None)
        last_submitted = current_request
        result = json.loads(
            native.invoke_runtime(
                *arguments,
                **({"timeout_seconds": budget} if budget is not None else {}),
            )
        )
        marker = restart_marker(current_plan, current_runtime, result)
        if marker is None:
            return finish(result)
        key = (current_runtime["session_ref"]["session_id"], marker["fingerprint"])
        if key in attempted or slots_left == 0:
            result["error"] = {
                "stage": "invoke",
                "code": "hermes_plugin_restart_loop",
                "message": "Plugin activation still requires a restart after the permitted attempt",
                "retryable": False,
            }
            return finish(result)
        no_turn_dispatched &= marker["before_invocation"]
        with replacement_lock if replacement_lock is not None else nullcontext():
            if not should_resume():
                return finish(result)
            remaining_time(result)
            attempted.add(key)
            # A failed or unconfirmed stop must never be followed by another writer.
            stop_events = json.loads(
                native.stop_runtime(
                    json.dumps(current_plan), json.dumps(current_runtime)
                )
            )
            if on_stopped is not None:
                on_stopped(current_plan, current_runtime, result, stop_events)
            if not should_resume():
                return finish(result)
            remaining_time(result)
            current_plan["session_ref"] = current_runtime["session_ref"]
            environment = current_runtime.get("environment", {})
            try:
                started = native.start_runtime_in(
                    json.dumps(current_plan), json.dumps(environment)
                )
            except Exception as error:
                cleanup = getattr(error, "_fabric_cleanup_runtime_handle", None)
                if cleanup is not None:
                    if on_cleanup is not None:
                        on_cleanup(current_plan, cleanup)
                    else:
                        error._fabric_cleanup_runtime_plan = current_plan
                raise
            current_runtime = json.loads(started)
            if current_runtime.get("session_ref") != current_plan["session_ref"]:
                error = FabricRuntimeError(
                    "Replacement runtime did not confirm the saved session",
                    stage="start",
                    code="session_resume_unconfirmed",
                )
                if on_cleanup is not None:
                    on_cleanup(current_plan, current_runtime)
                else:
                    error._fabric_cleanup_runtime_handle = current_runtime
                    error._fabric_cleanup_runtime_plan = current_plan
                raise error
            on_replacement(current_plan, current_runtime)
        if not should_resume():
            return finish(result)
        remaining_time(result)
        warnings = [
            warning.get("metadata", {})
            for warning in current_runtime.get("recovery_warnings", [])
            if warning.get("code") == "session_recovery_required"
        ]
        if warnings and (
            marker["before_invocation"]
            or len(warnings) != 1
            or not result.get("invocation_id")
            or warnings[0].get("invocation_id") != result["invocation_id"]
            or warnings[0].get("request_id") != current_request["request_id"]
            or warnings[0].get("pending_tool_call_ids") != []
        ):
            remember(result)
            raise FabricRuntimeError(
                "Inspect the restored session and explicitly acknowledge recovery before continuing",
                stage="invoke",
                code="session_recovery_required",
            )
        current_request = {**current_request, "request_id": uuid4().hex}
        if not marker["before_invocation"]:
            current_request["input"] = CONTINUATION
            current_request.pop("acknowledge_recovery", None)
            if warnings:
                current_request["acknowledge_recovery"] = True
    raise FabricRuntimeError(
        "Plugin changes exceeded the automatic replacement limit",
        stage="invoke",
        code="hermes_plugin_restart_loop",
    )
