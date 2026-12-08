# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use existing lifecycle calls for a verified, adapter-reported Hermes pause."""

from copy import deepcopy
from contextlib import nullcontext
import json
import re
from typing import Any, Callable

from nemo_fabric.errors import FabricRuntimeError

ADAPTER_ID = "nvidia.fabric.hermes"
RESTART_CODE = "hermes_plugin_restart_required"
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
    marker = output.get("plugin_restart") if isinstance(output, dict) else None
    if (
        runtime.get("adapter_id") != ADAPTER_ID
        or result.get("adapter_id") != ADAPTER_ID
        or result.get("runtime_id") != runtime.get("runtime_id")
        or result.get("status") != "failed"
        or (result.get("error") or {}).get("code") != RESTART_CODE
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
    attempted: set[tuple[str, str]] | None = None,
    logical_requests: dict | None = None,
    should_resume: Callable[[], bool] = lambda: True,
    replacement_lock: Any = None,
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
    previous = logical_requests.get(request_key)
    if previous is not None:
        if previous["request"] != request:
            raise FabricRuntimeError(
                "The request identifier belongs to different request contents",
                stage="invoke",
                code="request_conflict",
            )
        if "result" in previous:
            return deepcopy(previous["result"])
        current_request = deepcopy(previous["submitted"])

    def finish(result: dict) -> dict:
        logical_requests[request_key] = {
            "request": deepcopy(request),
            "submitted": deepcopy(current_request),
            "result": deepcopy(result),
        }
        return result

    for _ in range(32):
        result = json.loads(
            native.invoke_runtime(
                json.dumps(current_plan),
                json.dumps(current_runtime),
                json.dumps(current_request),
            )
        )
        marker = restart_marker(current_plan, current_runtime, result)
        if marker is None:
            return finish(result)
        key = (current_runtime["session_ref"]["session_id"], marker["fingerprint"])
        if key in attempted:
            result["error"] = {
                "stage": "invoke",
                "code": "hermes_plugin_restart_loop",
                "message": "Plugin activation still requires a restart after the permitted attempt",
                "retryable": False,
            }
            return finish(result)
        with replacement_lock if replacement_lock is not None else nullcontext():
            if not should_resume():
                return finish(result)
            attempted.add(key)
            # A failed or unconfirmed stop must never be followed by another writer.
            native.stop_runtime(json.dumps(current_plan), json.dumps(current_runtime))
            if not should_resume():
                return finish(result)
            current_plan["session_ref"] = current_runtime["session_ref"]
            environment = current_runtime.get("environment", {})
            try:
                if environment.get("provider") == "openshell":
                    started = native.start_runtime_in(
                        json.dumps(current_plan), json.dumps(environment)
                    )
                else:
                    started = native.start_runtime(json.dumps(current_plan))
            except Exception as error:
                cleanup = getattr(error, "_fabric_cleanup_runtime_handle", None)
                if cleanup is not None:
                    on_replacement(current_plan, cleanup)
                raise
            current_runtime = json.loads(started)
            on_replacement(current_plan, current_runtime)
            if current_runtime.get("session_ref") != current_plan["session_ref"]:
                raise FabricRuntimeError(
                    "Replacement runtime did not confirm the saved session",
                    stage="start",
                    code="session_resume_unconfirmed",
                )
        if not marker["before_invocation"]:
            current_request = {
                **current_request,
                "input": CONTINUATION,
                "acknowledge_recovery": True,
            }
            # Core fingerprints the submitted request. Retain the mapping so an
            # identical logical retry submits that same continuation to core.
            logical_requests[request_key] = {
                "request": deepcopy(request),
                "submitted": deepcopy(current_request),
            }
    raise FabricRuntimeError(
        "Plugin changes exceeded the automatic replacement limit",
        stage="invoke",
        code="hermes_plugin_restart_loop",
    )
