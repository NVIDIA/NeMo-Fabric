# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned local requests and safe command responses."""

import json
import math
import re
import sys
from typing import Any

from nemo_fabric import FabricConfigError, RunResult, RuntimeHandle, RuntimeStatusReport
from nemo_fabric.runtime_server.health import validate_check_response

INTERFACE_VERSION = 2
REQUEST_LIMIT = 512 * 1024
# An admitted ID plus 2,048 escaped guidance characters and control framing.
CONTROL_REQUEST_LIMIT = REQUEST_LIMIT + 16 * 1024


def request_transport_limit(operation: str | None) -> int:
    return CONTROL_REQUEST_LIMIT if operation in {"steer", "cancel"} else REQUEST_LIMIT


RESPONSE_LIMIT = 4 * 1024 * 1024


def response_transport_limit(max_response_bytes: int = RESPONSE_LIMIT) -> int:
    """Match the native core allowance; provider calls forward that computed value."""
    return min(max_response_bytes * 6 + 1024 * 1024, sys.maxsize * 2 + 1)


CALL_SECONDS = 320.0
READ_SECONDS = 10.0
SHUTDOWN_SECONDS = 4.0
SOCKET_PATH = "/sandbox/fabric.sock"
OPERATIONS = (
    "start",
    "invoke",
    "stop",
    "serve",
    "check",
    "status",
    "result",
    "steer",
    "cancel",
)
# A cause is an SDK or adapter error code, never its message or other values.
CAUSE = re.compile(r"[a-z][a-z0-9_]{0,63}")
CAUSE_SUFFIX = re.compile(rf" Cause: ({CAUSE.pattern})\.\Z")
CONFIG_OPERATIONS = ("start",)
LIFECYCLE_OPERATIONS = ("start", "stop")

MESSAGES = {
    "control_timeout": "The control deadline expired.",
    "invocation_storage_unavailable": "Invocation storage is unavailable; check its path, permissions, and file-renaming support.",
    "state_in_use": "Another runtime still owns the supplied retained storage.",
    "session_not_found": "The selected session was not found in the supplied retained storage.",
    "session_incompatible": "The selected session or retained storage cannot be safely opened.",
    "session_adapter_mismatch": "The session reference targets another adapter.",
    "session_ref_invalid": "The session reference is invalid.",
    "session_storage_required": "Durable sessions require retained storage.",
    "session_resume_unsupported": "The adapter does not support durable sessions.",
    "platform_unsupported": "The command bridge requires a Unix platform.",
    "cleanup_unconfirmed": "Previous runtime cleanup is unconfirmed; replace the sandbox before restarting the server.",
    "runtime_busy": "A runtime operation is in progress; cleanup is unconfirmed.",
    "invocation_deadline_elapsed": "The deadline expired before the invocation was dispatched.",
    "invalid_request": "The command request is invalid.",
    "interface_unsupported": "The requested local interface version is unsupported.",
    "wrong_agent": "The request does not identify this agent.",
    "validation_failed": "Fabric rejected the configuration.",
    "validation_unavailable": "Fabric could not establish configuration compatibility.",
    "start_failed": "Fabric could not establish an active runtime.",
    "start_uncertain": "A previous runtime start has an uncertain outcome; replace the sandbox before starting another.",
    "runtime_id_conflict": "Fabric returned a runtime ID that is already in use.",
    "runtime_limit_reached": "The client runtime limit has been reached; stop an owned runtime before starting another.",
    "cancel_failed": "Fabric could not establish the cancel outcome.",
    "steer_failed": "Fabric could not establish the steer outcome.",
    "status_failed": "Fabric could not read the recorded runtime status.",
    "stop_failed": "Fabric could not complete the stop operation.",
    "timeout": "The invocation exceeded its deadline.",
    "result_failed": "Fabric could not retrieve the saved invocation result.",
    "invocation_timeout": "The invocation reply exceeded its deadline; work may continue. Retrieve the result using the original request ID; do not submit it again with a new ID.",
    "invoke_failed": "Fabric did not report a successful invocation.",
    "host_stopping": "The Fabric host is shutting down.",
    "runtime_unavailable": "No active Fabric runtime is available.",
    # Keep the v2 response code recognizable for callers connected to an older
    # runtime-server image that still enforces one start per sandbox.
    "runtime_exists": "This sandbox has used its runtime lifecycle; replace the sandbox before starting another.",
    "streaming_unsupported": "Streaming invocation is unsupported by this command interface.",
    "host_unavailable": "The Fabric host is unavailable.",
    "invalid_response": "The host response is missing, invalid, or truncated.",
    "request_too_large": "The request exceeds the transport limit.",
    "response_too_large": "The response exceeds the transport limit; the outcome is unknown.",
    "invalid_input": "Input must contain one bounded UTF-8 JSON value.",
    "server_stopping": "The Fabric runtime server is stopping.",
    "probe_timeout": "The Fabric runtime server check exceeded its deadline.",
    "probe_error": "The health probe could not provide valid evidence.",
    "observation_changed": "Runtime ownership changed during the health check.",
    "unsupported_adapter": "This adapter does not implement health checks.",
    "unsupported_level": "The requested health level is unsupported.",
    "unsupported_scope": "The requested health scope is unsupported.",
    "capabilities_unverified": "The health capability could not be verified.",
    "agent_exited": "The agent process has exited.",
    "session_closed": "The native session has closed.",
    "endpoint_unavailable": "The native request interface is unavailable.",
    "health_failed": "Required agent setup did not pass the health check.",
}


def start_failure_details(value: Any) -> dict[str, Any]:
    """Keep the adapter's bounded code and retryability for a cleaned-up start."""
    if not isinstance(value, dict):
        return {}
    cause, retryable = value.get("cause_code"), value.get("retryable")
    if not (isinstance(cause, str) and CAUSE.fullmatch(cause)):
        return {}
    return {"cause_code": cause, "retryable": retryable is True}


def timeout_details(value: Any) -> dict[str, Any]:
    """Keep bounded deadline identity, excluding arbitrary guest diagnostics."""
    if not isinstance(value, dict):
        return {}
    details = {}
    for key, item in value.items():
        if key == "owner" and item in ("adapter", "fabric_runtime"):
            details[key] = item
        elif (
            key in ("cause_code", "native_code")
            and isinstance(item, str)
            and CAUSE.fullmatch(item)
        ):
            details[key] = item
        elif (
            key == "timeout_seconds"
            and type(item) in (int, float)
            and 0 <= item <= sys.float_info.max
            and math.isfinite(item)
        ):
            details[key] = item
        elif key == "deadline_millis" and type(item) is int and 0 <= item <= 2**64 - 1:
            details[key] = item
    return details


class ProtocolError(ValueError):
    """A fixed diagnostic that never includes request values or raw exceptions."""

    def __init__(
        self,
        code: str = "invalid_request",
        stage: str = "request",
        *,
        unsupported: bool = False,
        cause: str | None = None,
        details: Any = None,
    ):
        self.code = code
        self.stage = stage
        self.unsupported = unsupported
        self.details = (
            timeout_details(details)
            if code in ("timeout", "invocation_deadline_elapsed") and stage == "invoke"
            else start_failure_details(details)
            if code == "start_failed" and stage == "start"
            else {}
        )
        message = MESSAGES[code]
        if isinstance(cause, str) and CAUSE.fullmatch(cause):
            message = f"{message} Cause: {cause}."
        super().__init__(message)


def envelope(
    operation: str,
    result: dict[str, Any] | None = None,
    *,
    changed: bool | None = False,
    error: ProtocolError | None = None,
    effects: str = "none",
) -> dict[str, Any]:
    return {
        "operation": operation,
        "status": "unsupported"
        if error and error.unsupported
        else "failed"
        if error
        else "succeeded",
        "changed": changed,
        "result": result,
        "error": {
            "code": error.code,
            "stage": error.stage,
            "message": str(error),
            "effects": effects,
            **({"details": error.details} if error.details else {}),
        }
        if error
        else None,
    }


def validate_request(request: Any) -> str:
    if not isinstance(request, dict) or request.get("operation") not in OPERATIONS:
        raise ProtocolError()
    operation = request["operation"]
    if (
        type(request.get("interface_version")) is not int
        or request["interface_version"] != INTERFACE_VERSION
    ):
        raise ProtocolError("interface_unsupported", unsupported=True)
    required = {"interface_version", "operation"}
    if operation in ("start", "invoke", "stop", "status", "result", "steer", "cancel"):
        required.add("agent")
    if operation in ("invoke", "stop", "status", "result", "steer", "cancel"):
        required.add("runtime_id")
    if operation == "start":
        required.add("config")
    if operation == "invoke":
        payload_fields = request.keys() & {"input", "request"}
        if len(payload_fields) != 1:
            raise ProtocolError()
        required.update(payload_fields)
    if operation in ("result", "steer", "cancel"):
        required.add("request_id")
    allowed = required.copy()
    if operation == "start":
        allowed.add("session_ref")
    if operation == "invoke":
        allowed.add("deadline_millis")
        if "deadline_millis" in request and (
            type(request["deadline_millis"]) is not int
            or not 0 < request["deadline_millis"] <= 2**53
        ):
            raise ProtocolError()

    if operation == "cancel":
        allowed.add("timeout_seconds")
        allowed.add("deadline_monotonic")
        if "deadline_monotonic" in request and (
            type(request["deadline_monotonic"]) not in (int, float)
            or not 0 < request["deadline_monotonic"] <= sys.float_info.max
        ):
            raise ProtocolError()

        from nemo_fabric.cancel import CancelRequest

        try:
            CancelRequest.model_validate(
                {
                    key: request[key]
                    for key in ("request_id", "timeout_seconds")
                    if key in request
                }
            )
        except ValueError:
            raise ProtocolError() from None
    if operation == "steer":
        allowed.add("timeout_seconds")
        allowed.add("deadline_monotonic")
        if "deadline_monotonic" in request and (
            type(request["deadline_monotonic"]) not in (int, float)
            or not 0 < request["deadline_monotonic"] <= sys.float_info.max
        ):
            raise ProtocolError()
        required.add("message")
        allowed.add("message")
        from nemo_fabric.steer import SteerRequest

        try:
            SteerRequest.model_validate(
                {
                    key: request[key]
                    for key in ("request_id", "timeout_seconds", "message")
                    if key in request
                }
            )
        except ValueError:
            raise ProtocolError() from None
    if operation == "check":
        allowed.add("timeout_seconds")
        if request.keys() & {"agent", "runtime_id"}:
            required.update({"agent", "runtime_id"})
            allowed.update(required)
            allowed.add("level")
            if "level" in request and request["level"] not in (
                "live",
                "active",
                "ready",
            ):
                raise ProtocolError()
        if "timeout_seconds" in request and (
            type(request["timeout_seconds"]) not in (int, float)
            or not 0 < request["timeout_seconds"] <= sys.float_info.max
        ):
            raise ProtocolError()
    if not required <= request.keys() or not request.keys() <= allowed:
        raise ProtocolError()
    for field in ("agent", "runtime_id", "request_id"):
        if field in request and (
            not isinstance(request[field], str)
            or not request[field].strip()
            or "\x00" in request[field]
        ):
            raise ProtocolError()
    if operation == "start":
        config = request["config"]
        if not isinstance(config, dict):
            raise ProtocolError()
        metadata = config.get("metadata")
        if not isinstance(metadata, dict) or metadata.get("name") != request["agent"]:
            raise ProtocolError("wrong_agent")
    if (
        operation == "invoke"
        and "request" in request
        and not isinstance(request["request"], dict)
    ):
        raise ProtocolError()
    return operation


def decode_json(encoded: bytes) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError("non-finite JSON number")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON field")
            result[key] = value
        return result

    return json.loads(
        encoded.decode("utf-8"),
        parse_constant=reject_constant,
        object_pairs_hook=unique_object,
    )


def decode_object(encoded: bytes) -> dict[str, Any]:
    value = decode_json(encoded)
    if not isinstance(value, dict):
        raise ValueError("expected one JSON object")
    return value


def _encode(value: dict[str, Any]) -> bytes:
    return (
        json.dumps(
            value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")
        + b"\n"
    )


def encode_request(request: dict[str, Any]) -> bytes:
    validate_request(request)
    try:
        encoded = _encode(request)
    except (ValueError, TypeError, RecursionError) as error:
        raise ProtocolError() from error
    if len(encoded) > request_transport_limit(request.get("operation")):
        raise ProtocolError("request_too_large")
    return encoded


def encode_response(response: dict[str, Any], *, limit: int = RESPONSE_LIMIT) -> bytes:
    try:
        encoded = _encode(response)
        if len(encoded) <= limit:
            return encoded
    except (ValueError, TypeError, RecursionError):
        pass
    return _encode(
        envelope(
            response["operation"],
            changed=False
            if response["operation"] in ("check", "status", "result")
            else None,
            error=ProtocolError("response_too_large", "transport"),
            effects="none"
            if response["operation"] in ("check", "status", "result")
            else "unknown",
        )
    )


def validate_response(response: dict[str, Any], operation: str) -> None:
    invalid = ProtocolError("invalid_response", "transport")
    if (
        operation not in OPERATIONS
        or set(response) != {"operation", "status", "changed", "result", "error"}
        or response["operation"] != operation
        or response["status"] not in ("succeeded", "failed", "unsupported")
        or not (response["changed"] is None or type(response["changed"]) is bool)
        or not (response["result"] is None or isinstance(response["result"], dict))
        or (response["status"] == "succeeded") != (response["error"] is None)
    ):
        raise invalid
    error = response["error"]
    if error is not None:
        if (
            not isinstance(error, dict)
            or not {"code", "stage", "message", "effects"}
            <= set(error)
            <= {"code", "stage", "message", "effects", "details"}
            or not isinstance(error["code"], str)
            or error["code"] not in MESSAGES
            or error["stage"]
            not in (
                "request",
                "validation",
                "start",
                "stop",
                "invoke",
                "check",
                "status",
                "result",
                "steer",
                "cancel",
                "transport",
            )
            or error["effects"] not in ("none", "applied", "unknown")
        ):
            raise invalid
        details = (
            timeout_details(error.get("details"))
            if error["code"] in ("timeout", "invocation_deadline_elapsed")
            and error["stage"] == "invoke"
            else start_failure_details(error.get("details"))
            if error["code"] == "start_failed" and error["stage"] == "start"
            else {}
        )
        if details:
            error["details"] = details
        else:
            error.pop("details", None)
        # Replace server text with the fixed message, keeping only its cause code.
        cause = (
            CAUSE_SUFFIX.search(error["message"])
            if isinstance(error["message"], str)
            else None
        )
        error["message"] = str(
            ProtocolError(error["code"], cause=cause[1] if cause else None)
        )
        if operation in ("status", "result"):
            if (
                response["changed"] is not False
                or error["effects"] != "none"
                or response["result"] is not None
            ):
                raise invalid
            return
        if operation in {"steer", "cancel"} and response["result"] is not None:
            raise invalid
        if operation != "check":
            return
    result = response["result"]
    try:
        if operation == "check":
            validate_check_response(response)
        elif operation == "cancel":
            from nemo_fabric.cancel import CancelReport

            if response["changed"] is not None:
                raise invalid
            response["result"] = CancelReport.from_mapping(result).to_mapping()
        elif operation == "steer":
            from nemo_fabric.steer import SteerReport

            if response["changed"] is not None:
                raise invalid
            response["result"] = SteerReport.from_mapping(result).to_mapping()
        elif operation == "status":
            report = RuntimeStatusReport.from_mapping(result)
            if response["changed"] is not False or report.server_state is None:
                raise invalid
            response["result"] = report.to_mapping()
        elif operation == "result":
            if result is not None:
                RunResult.from_mapping(result)
            if response["changed"] is not False:
                raise invalid
        elif operation == "invoke":
            RunResult.from_mapping(result)
            if response["changed"] is not None:
                raise invalid
        elif operation == "start":
            RuntimeHandle.from_mapping(result)
            if type(response["changed"]) is not bool:
                raise invalid
        elif operation == "stop":
            if result is not None or type(response["changed"]) is not bool:
                raise invalid
        else:
            raise invalid
    except (
        FabricConfigError,
        TypeError,
        ValueError,
        KeyError,
        RecursionError,
    ) as error:
        raise invalid from error
