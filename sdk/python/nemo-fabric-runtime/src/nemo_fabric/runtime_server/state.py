# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Manage independently addressed SDK runtimes in one sandbox."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from nemo_fabric import (
    Fabric,
    FabricConfig,
    FabricConfigError,
    FabricStateError,
    FabricRuntimeError,
    CheckRequest,
    EnvironmentHandle,
    RunRequest,
    Runtime,
    RuntimeStatus,
    SessionRef,
)
from nemo_fabric.runtime_server.protocol import (
    OPERATIONS,
    ProtocolError,
    response_transport_limit,
    envelope,
    validate_request,
)
from nemo_fabric.runtime_server.health import (
    check_response,
    runtime_report,
    server_report,
)
from nemo_fabric.runtime import _run_request_payload

MAX_STOPPED_RUNTIME_RECORDS = 128
START_REJECTIONS = frozenset(
    {
        "invocation_storage_unavailable",
        "state_in_use",
        "session_not_found",
        "session_incompatible",
        "session_adapter_mismatch",
        "session_ref_invalid",
        "session_storage_required",
        "session_resume_unsupported",
    }
)


def _start_cleaned_up(error: FabricRuntimeError) -> bool:
    """Return whether a failed start left nothing running.

    Fabric reports a start whose cleanup it could not confirm as
    ``cleanup_unconfirmed`` with a cleanup handle; any other coded start
    failure stopped the adapter host and its native children.
    """
    return (
        isinstance(error.code, str)
        and error.code != "cleanup_unconfirmed"
        and error.cleanup_runtime is None
        and getattr(error, "_fabric_cleanup_runtime_handle", None) is None
    )


def _expired_invoke(deadline: int) -> ProtocolError:
    return ProtocolError(
        "invocation_deadline_elapsed",
        "invoke",
        details={"owner": "fabric_runtime", "deadline_millis": deadline},
    )


@dataclass
class OwnedRuntime:
    runtime: Runtime | None
    agent: str
    state: str = "running"
    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    generation: int = 0
    response_limit_bytes: int = response_transport_limit()
    stop_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    artifacts: str | None = None


class RuntimeServer:
    """Route commands to independently managed runtimes owned by this server."""

    def __init__(
        self, *, directory: Path = Path("/sandbox"), fabric: Fabric | None = None
    ):
        self.directory = directory
        self.fabric = fabric if fabric is not None else Fabric()
        self.fabric._set_execution_participant("guest_sdk")
        self.runtimes: dict[str, OwnedRuntime] = {}
        self.shutting_down = False
        # Sticky after any successful or uncertain start. The transport uses this
        # to retain its sandbox ownership marker after runtimes are stopped.
        self.has_used_runtime = False
        # An uncertain SDK start may have created an unaddressable runtime. Do not
        # issue another start until the enclosing sandbox is replaced.
        self.start_uncertain = False
        self._start_lock = asyncio.Lock()

    def response_limit_bytes(self, request: dict[str, Any]) -> int:
        runtime_id = request.get("runtime_id")
        owned = self.runtimes.get(runtime_id) if isinstance(runtime_id, str) else None
        return (
            owned.response_limit_bytes
            if owned is not None
            else response_transport_limit()
        )

    def _owned(self, request: dict[str, Any]) -> OwnedRuntime:
        owned = self.runtimes.get(request["runtime_id"])
        if owned is None:
            raise ProtocolError("runtime_unavailable")
        if owned.agent != request["agent"]:
            raise ProtocolError("wrong_agent")
        return owned

    async def _stop(self, owned: OwnedRuntime) -> None:
        owned.generation += 1
        owned.state = "stopping"
        runtime = owned.runtime
        try:
            if runtime is not None:
                await runtime.stop()
        except BaseException:
            owned.state = "unknown"
            raise
        owned.runtime = None
        owned.state = "stopped"
        runtime_id = runtime.runtime_id if runtime is not None else None
        if runtime_id is not None:
            self.runtimes.pop(runtime_id, None)
            self.runtimes[runtime_id] = owned
        stopped_ids = [
            runtime_id
            for runtime_id, record in self.runtimes.items()
            if record.state == "stopped"
        ]
        for runtime_id in stopped_ids[:-MAX_STOPPED_RUNTIME_RECORDS]:
            self.runtimes.pop(runtime_id, None)

    async def handle(self, request: Any) -> dict[str, Any]:
        started = time.monotonic()
        operation = (
            request.get("operation", "unknown")
            if isinstance(request, dict)
            else "unknown"
        )
        if operation not in OPERATIONS:
            operation = "unknown"
        result = None
        changed, effects, stage = False, "none", "request"
        try:
            validate_request(request)
            if operation == "serve":
                raise ProtocolError()
            if operation == "check":
                if "runtime_id" in request:
                    return await self._check_runtime(request, started)
                return envelope(
                    operation,
                    server_report(
                        "stopping" if self.shutting_down else "responding", started
                    ),
                    error=ProtocolError("server_stopping", "check")
                    if self.shutting_down
                    else None,
                )
            if operation == "result":
                owned = self._owned(request)
                stage = "result"
                result = await self.fabric.invocation_result(
                    agent_name=request["agent"],
                    runtime_id=request["runtime_id"],
                    request_id=request["request_id"],
                    artifacts=owned.artifacts,
                )
                return envelope(
                    operation, result.to_mapping() if result is not None else None
                )
            if operation == "cancel":
                if self.shutting_down:
                    raise ProtocolError("host_stopping")
                owned = self._owned(request)
                stage = "cancel"
                if owned.runtime is None or owned.state != "running":
                    raise ProtocolError("runtime_unavailable", stage)
                timeout = request.get("timeout_seconds", 3.0)
                if "deadline_monotonic" in request:
                    timeout = min(
                        timeout, request["deadline_monotonic"] - time.monotonic()
                    )
                if timeout <= 0:
                    raise ProtocolError("cancel_failed", stage)
                changed, effects = None, "unknown"
                report = await owned.runtime._cancel(
                    request_id=request["request_id"],
                    timeout_seconds=timeout,
                    deadline_monotonic=request.get("deadline_monotonic"),
                )
                return envelope(operation, report.to_mapping(), changed=None)
            if operation == "steer":
                if self.shutting_down:
                    raise ProtocolError("host_stopping")
                owned = self._owned(request)
                stage = "steer"
                if owned.runtime is None or owned.state != "running":
                    raise ProtocolError("runtime_unavailable", stage)
                timeout = request.get("timeout_seconds", 3.0)
                if "deadline_monotonic" in request:
                    timeout = min(
                        timeout, request["deadline_monotonic"] - time.monotonic()
                    )
                if timeout <= 0:
                    raise ProtocolError("steer_failed", stage)
                changed, effects = None, "unknown"
                report = await owned.runtime._steer(
                    request_id=request["request_id"],
                    message=request["message"],
                    timeout_seconds=timeout,
                    deadline_monotonic=request.get("deadline_monotonic"),
                )
                return envelope(operation, report.to_mapping(), changed=None)
            if operation == "status":
                owned = self._owned(request)
                stage = "status"
                report = await self.fabric.runtime_status(
                    runtime_id=request["runtime_id"], agent_name=request["agent"]
                )
                return envelope(
                    operation,
                    {
                        **report.to_mapping(),
                        "server_state": owned.state,
                    },
                )
            if self.shutting_down:
                raise ProtocolError("host_stopping")

            if operation == "start":
                async with self._start_lock:
                    if self.shutting_down:
                        raise ProtocolError("host_stopping")
                    if any(
                        owned.agent == request["agent"]
                        and owned.state in ("stopping", "unknown")
                        for owned in self.runtimes.values()
                    ):
                        raise ProtocolError("cleanup_unconfirmed", "start")
                    if self.start_uncertain:
                        raise ProtocolError("start_uncertain", "start")
                    stage = "validation"
                    config = FabricConfig.model_validate(request["config"])
                    session_arguments = (
                        {"session_ref": SessionRef.from_mapping(request["session_ref"])}
                        if "session_ref" in request
                        else {}
                    )
                    previously_used = self.has_used_runtime
                    # Keep the sandbox marker if this request is cancelled while
                    # native start is running. A known validation rejection has
                    # no effects and restores the prior marker state.
                    self.has_used_runtime = True
                    self.start_uncertain = True
                    changed, effects, stage = None, "unknown", "start"
                    try:
                        runtime = await self.fabric.start_runtime(
                            config, base_dir=self.directory, **session_arguments
                        )
                    except FabricStateError as error:
                        if error.code != "runtime_limit_reached":
                            raise
                        self.has_used_runtime = previously_used
                        self.start_uncertain = False
                        changed, effects = False, "none"
                        raise ProtocolError("runtime_limit_reached", "start") from None
                    except FabricConfigError:
                        self.has_used_runtime = previously_used
                        self.start_uncertain = False
                        changed, effects = False, "none"
                        raise
                    except FabricRuntimeError as error:
                        if error.code in START_REJECTIONS:
                            self.has_used_runtime = previously_used
                            self.start_uncertain = False
                            changed, effects = False, "none"
                            raise ProtocolError(error.code, "start") from error
                        if _start_cleaned_up(error):
                            # Fabric confirmed that the adapter host and its
                            # children exited, so the sandbox can retry. The
                            # harness may already have served native turns or
                            # changed retained state, so effects stay unknown
                            # and the sandbox stays marked as used. The
                            # cause code tells the caller cleanup finished.
                            self.start_uncertain = False
                            raise ProtocolError(
                                "start_failed",
                                "start",
                                cause=error.code,
                                details={
                                    "cause_code": error.code,
                                    "retryable": error.retryable,
                                },
                            ) from error
                        raise

                    if runtime.runtime_id in self.runtimes:
                        # A duplicate SDK identity cannot be safely routed to
                        # one of two runtime objects; keep the start outcome
                        # uncertain and retain sandbox ownership.
                        raise ProtocolError("runtime_id_conflict", "start")
                    # The caller owns replacement lifecycle IDs. Return the
                    # ordinary adapter pause result over the existing transport.
                    runtime._automatic_plugin_resume = False
                    owned = OwnedRuntime(runtime, request["agent"], "unknown")
                    if config.runtime.response_limits is not None:
                        owned.response_limit_bytes = response_transport_limit(
                            config.runtime.response_limits.max_response_bytes
                        )
                    configured = (
                        config.runtime.artifacts
                        or runtime.handle.environment.get("artifacts")
                    )
                    owned.artifacts = (
                        str(self.directory / configured)
                        if configured is not None
                        else None
                    )
                    self.runtimes[runtime.runtime_id] = owned
                    # The runtime is addressable; stop can clean it up.
                    self.start_uncertain = False
                    if runtime.status != RuntimeStatus.ACTIVE:
                        result = {"runtime_id": runtime.runtime_id}
                        raise ProtocolError("start_failed", "start")
                    owned.state = "running"
                    response = envelope(
                        operation, runtime.handle.to_mapping(), changed=True
                    )
                    self.start_uncertain = False
                    return response

            owned = self._owned(request)
            if operation == "stop" and owned.state != "stopped":
                owned.generation += 1
                owned.state = "stopping"
            if operation == "stop":
                async with owned.stop_lock:
                    if owned.state == "stopped":
                        return envelope(operation, result)
                    changed, effects, stage = None, "unknown", "stop"
                    await self._stop(owned)
                    return envelope(operation, result, changed=True)
            deadline = request.get("deadline_millis")
            remaining = None
            if deadline is not None:
                remaining = (deadline - time.time_ns() // 1_000_000) / 1000
                if remaining <= 0:
                    raise _expired_invoke(deadline)
            try:
                async with asyncio.timeout(remaining):
                    await owned.lock.acquire()
            except TimeoutError:
                assert deadline is not None
                raise _expired_invoke(deadline) from None
            try:
                if self.shutting_down:
                    raise ProtocolError("host_stopping")
                stage = "invoke"
                if (
                    owned.state != "running"
                    or owned.runtime is None
                    or owned.runtime.status != RuntimeStatus.ACTIVE
                ):
                    raise ProtocolError("runtime_unavailable", stage)
                stage = "validation"
                if "request" in request:
                    invoke_arguments = {
                        "request": RunRequest.model_validate(request["request"])
                    }
                else:
                    RunRequest(input=request["input"])
                    invoke_arguments = {"input": request["input"]}
                if deadline is None:
                    changed, effects, stage = None, "unknown", "invoke"
                    invoked = await owned.runtime.invoke(**invoke_arguments)
                else:
                    payload = _run_request_payload(
                        input=invoke_arguments.get("input"),
                        request=invoke_arguments.get("request"),
                    )
                    if deadline <= time.time_ns() // 1_000_000:
                        raise _expired_invoke(deadline)
                    changed, effects, stage = None, "unknown", "invoke"
                    invoked = await owned.runtime._invoke_payload(
                        payload, deadline_millis=deadline
                    )
                result = invoked.to_mapping()
                return envelope(operation, result, changed=None)
            finally:
                owned.lock.release()
        except Exception as error:
            if isinstance(error, FabricStateError) and error.code in (
                "wrong_agent",
                "runtime_unavailable",
                "runtime_id_conflict",
            ):
                error = ProtocolError(
                    error.code,
                    "start" if error.code == "runtime_id_conflict" else "status",
                )
            if not isinstance(error, ProtocolError):
                if isinstance(error, (FabricConfigError, ValidationError)):
                    code = (
                        "validation_unavailable"
                        if getattr(error, "code", None)
                        == "adapter_capability_unverified"
                        else "validation_failed"
                    )
                    error = ProtocolError(code, "validation")
                elif (
                    stage == "invoke"
                    and isinstance(error, FabricRuntimeError)
                    and error.code == "invocation_deadline_elapsed"
                ):
                    changed, effects = False, "none"
                    error = (
                        _expired_invoke(deadline)
                        if deadline is not None
                        else ProtocolError(error.code, stage)
                    )
                elif (
                    stage == "invoke"
                    and isinstance(error, FabricRuntimeError)
                    and error.code == "timeout"
                ):
                    error = ProtocolError("timeout", stage, details=error.details)
                else:
                    error = ProtocolError(
                        f"{stage}_failed", stage, cause=getattr(error, "code", None)
                    )
            return envelope(
                operation, result, changed=changed, error=error, effects=effects
            )

    async def _check_runtime(
        self, command: dict[str, Any], started: float
    ) -> dict[str, Any]:
        """Report known lifecycle state or probe health without invoking the agent."""
        request = CheckRequest(
            scope="runtime",
            runtime_id=command["runtime_id"],
            level=command.get("level", "live"),
            timeout_seconds=command.get("timeout_seconds", 3.0),
        )
        owned = self.runtimes.get(request.runtime_id)
        if owned is None:
            return check_response(
                runtime_report(request, "runtime_unavailable", started)
            )
        if owned.agent != command["agent"]:
            raise ProtocolError("wrong_agent", "check")
        runtime = owned.runtime
        if owned.state in {"stopping", "unknown"}:
            pending = owned.state == "stopping"
            report = runtime_report(
                request, "runtime_busy" if pending else "cleanup_unconfirmed", started
            )
            report["runtime"] = {
                "state": "unknown" if pending else "failed",
                "activity": "stopping" if pending else "unknown",
            }
            return check_response(report)
        if (
            self.shutting_down
            or owned.state != "running"
            or runtime is None
            or runtime.status != RuntimeStatus.ACTIVE
        ):
            report = runtime_report(request, "runtime_unavailable", started)
            if owned.state == "stopped" or (
                runtime is not None and runtime.status == RuntimeStatus.STOPPED
            ):
                report["runtime"] = {"state": "stopped", "activity": "stopped"}
            elif runtime is not None and runtime.status == RuntimeStatus.FAILED:
                report["runtime"] = {"state": "failed", "activity": "unknown"}
            return check_response(report)
        generation = owned.generation
        remaining = request.timeout_seconds - (time.monotonic() - started)
        if remaining <= 0:
            return check_response(runtime_report(request, "probe_timeout", started))
        try:
            report = await asyncio.wait_for(
                self.fabric.check(
                    environment=EnvironmentHandle.from_mapping(
                        runtime.handle.environment
                    ),
                    request=request.model_copy(update={"timeout_seconds": remaining}),
                ),
                remaining,
            )
            report = report._complete(started).to_mapping()
        except Exception:
            report = runtime_report(request, "probe_error", started)
        if (
            self.shutting_down
            or self.runtimes.get(request.runtime_id) is not owned
            or owned.runtime is not runtime
            or owned.generation != generation
        ):
            report = runtime_report(request, "observation_changed", started)
        elif time.monotonic() - started >= request.timeout_seconds:
            report = runtime_report(request, "probe_timeout", started)
        return check_response(report)

    async def shutdown(self) -> None:
        """Stop idle runtimes. The enclosing sandbox owns descendant cleanup."""
        self.shutting_down = True
        if self._start_lock.locked() or self.start_uncertain:
            raise ProtocolError("cleanup_unconfirmed", "stop")
        if any(owned.lock.locked() for owned in self.runtimes.values()):
            raise ProtocolError("runtime_busy", "stop")
        cleanup_failures: list[Exception] = []
        async with self._start_lock:
            for owned in tuple(self.runtimes.values()):
                async with owned.stop_lock, owned.lock:
                    if owned.state != "stopped":
                        try:
                            await self._stop(owned)
                        except Exception as error:
                            cleanup_failures.append(error)
        if cleanup_failures:
            raise ProtocolError("cleanup_unconfirmed", "stop")
