# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Python client for resolving and running NVIDIA NeMo Fabric agents."""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import math
import os
import re
import time
from threading import Lock, RLock
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import AsyncExitStack
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from nemo_fabric._collector_client import _AtofCollectorClient
from nemo_fabric.check import CheckReport, CheckRequest, _timeout_report
from nemo_fabric.capabilities import _verify_adapter_descriptor
from nemo_fabric.errors import (
    FabricConfigError,
    FabricError,
    FabricNativeUnavailableError,
    FabricRuntimeError,
    FabricStateError,
    _runtime_error,
)
from nemo_fabric.models import FabricConfig, RunRequest
from nemo_fabric.runtime import (
    Runtime,
    RuntimeStatus,
    _PI_ADAPTER_ID,
    _call_blocking,
    _json_mapping,
    _run_native_lifecycle,
    _run_request_payload,
)
from nemo_fabric.service import Service
from nemo_fabric.types import SessionRef
from nemo_fabric.service import ServiceStatus
from nemo_fabric.streaming import (
    _configured_stream_sink,
    _relay_enabled,
    _with_stream_sink,
)
from nemo_fabric.types import (
    DoctorReport,
    EnvironmentHandle,
    EnvironmentReference,
    RunPlan,
    RunResult,
    ServiceHandle,
    ServiceReference,
    RuntimeStatusReport,
    RuntimeHandle,
)

try:
    _native = importlib.import_module("nemo_fabric._native")
except ImportError:
    _native = None


_COLLECTOR_CONTROL_TIMEOUT_MARGIN_SECONDS = 1.0
# Dedicated workers run health requests during invocations.
_CHECK_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="fabric-health")
logger = logging.getLogger(__name__)
_MAX_RUNTIME_RECORDS = 128


class Fabric:
    """Primary Python entrypoint for NeMo Fabric.

    Every config-dependent lifecycle method accepts a complete, typed
    ``FabricConfig`` plus an optional ``base_dir`` used to resolve relative
    paths. Compose variants in Python before calling the SDK. The ``doctor()``,
    ``plan()``, and ``run()`` results are typed, read-only mapping models.
    ``start_runtime()`` returns an active local ``Runtime`` handle. Explicit
    environment users call either ``prepare_environment()`` or
    ``attach_environment()``, then ``start_runtime_in()`` and
    ``release_environment()`` separately.

    Software capture is deferred until enabled initialization so configuration
    can disable all lookups. A new Fabric instance refreshes the SDK snapshot.
    Embedded guest servers label their own SDK observations ``guest_sdk``.

    ``Fabric`` uses the native Rust extension. SDK calls raise
    ``FabricNativeUnavailableError`` when the native extension is not
    installed.

    See the Getting Started overview for runnable single-invocation,
    typed-config, and multi-turn examples.
    """

    def __init__(self) -> None:
        self._execution_participant = "caller_sdk"
        self._software_snapshot = None
        self._software_snapshot_lock = Lock()
        self._runtime_records_lock = RLock()
        self._pending_runtime_starts: set[object] = set()
        self._runtimes: dict[str, Runtime] = {}
        self._stopped_status: OrderedDict[
            str, tuple[tuple[str, str], RuntimeStatusReport, str | None]
        ] = OrderedDict()

    async def invocation_result(
        self,
        *,
        agent_name: str,
        runtime_id: str,
        request_id: str,
        artifacts: str | os.PathLike[str] | None = None,
        environment: EnvironmentHandle | None = None,
    ) -> RunResult | None:
        """Retrieve a saved invocation without executing or repeating work.

        Supply the request identifier for the selected runtime. After cold resume,
        use the runtime and request identifiers on the returned RunResult to
        retrieve the continuation. A null result means no completed result is
        available. Check for effects before retrying a request with no saved
        result. Local reads use the configured artifact root. OpenShell reads
        use the owning runtime server through ``fabric-agent-ctl result``.
        Files survive only while their artifact storage survives.
        """
        if any(
            not isinstance(value, str) or not value.strip() or "\0" in value
            for value in (agent_name, runtime_id, request_id)
        ):
            raise FabricConfigError("The invocation result target is invalid.")
        environment_json = (
            _environment_json(environment) if environment is not None else None
        )
        native = self._require_native_module("invocation_result")
        if environment is not None and environment.provider == "openshell":
            if artifacts is not None:
                raise FabricConfigError(
                    "Remote lookup uses the runtime's artifact storage."
                )
            operation = lambda: native.invocation_result_environment(
                environment_json, agent_name, runtime_id, request_id
            )
        else:
            if environment is not None and environment.provider != "local":
                raise FabricConfigError(
                    "Result lookup supports local and OpenShell environments."
                )
            runtime = self._runtimes.get(runtime_id)
            record = self._stopped_status.get(runtime_id)
            if runtime is not None:
                environment_identity = (
                    runtime.handle.environment["provider"],
                    runtime.handle.environment["environment_id"],
                )
                configured_artifacts = self._runtime_artifacts(runtime)
            elif record is not None:
                environment_identity, _, configured_artifacts = record
            else:
                environment_identity, configured_artifacts = None, None
            if environment is not None and environment_identity != (
                environment.provider,
                environment.environment_id,
            ):
                raise FabricStateError(
                    "The selected environment does not own this runtime.",
                    stage="result",
                    code="runtime_unavailable",
                )
            if artifacts is None:
                artifacts = configured_artifacts
            artifact_path = os.fspath(artifacts) if artifacts is not None else None
            operation = lambda: native.invocation_result(
                artifact_path, agent_name, runtime_id, request_id
            )
        try:
            encoded = await asyncio.get_running_loop().run_in_executor(
                _CHECK_EXECUTOR, operation
            )
            raw = json.loads(encoded)
            if raw is None:
                return None
            result = RunResult.from_mapping(raw)
            if (result.agent_name, result.runtime_id, result.request_id) != (
                agent_name,
                runtime_id,
                request_id,
            ):
                raise ValueError()
            return result
        except Exception as error:
            code = getattr(error, "code", None)
            if (
                not isinstance(code, str)
                or re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code) is None
            ):
                code = "result_unavailable"
            raise FabricRuntimeError(
                "The invocation result could not be retrieved; do not replay uncertain work.",
                stage="result",
                code=code,
            ) from None

    async def runtime_status(
        self,
        *,
        runtime_id: str,
        agent_name: str,
        environment: EnvironmentHandle | None = None,
    ) -> RuntimeStatusReport:
        """Read recorded runtime state and rediscover a safe handle by identifier.

        Without an environment, read runtimes created by this ``Fabric`` instance
        and retain each ``Runtime`` until successful stop. Each client holds at
        most 128 runtime records, including pending starts. New starts evict the
        oldest stopped records first and fail with ``runtime_limit_reached`` if
        active, failed, and pending runtimes fill the limit. A stopped record has
        a null handle. A local environment also selects its exact identifier.

        An OpenShell environment routes ``fabric-agent-ctl status`` to the owning
        server, including from a later client process. The returned handle belongs
        to that server's local environment. Records do not survive server restart.
        This operation never starts, invokes, stops, or probes a runtime. Recorded
        ``active`` state does not establish current harness health; use ``check()``
        for a fresh observation.

        Args:
            runtime_id: Runtime identifier returned by start.
            agent_name: Exact owning agent name.
            environment: Optional local selector or verified OpenShell binding.

        Returns:
            An immutable ``RuntimeStatusReport`` with a discovery-only handle.
            Handle environment variables and arbitrary provider metadata are omitted.

        Raises:
            FabricConfigError: If the target or returned report is invalid.
            FabricStateError: If the runtime or selected ownership is unavailable.
            FabricNativeUnavailableError: If remote routing needs a missing extension.
            FabricRuntimeError: If the status transport fails.
        """
        for value in (runtime_id, agent_name):
            if not isinstance(value, str) or not value.strip() or "\0" in value:
                raise FabricConfigError("The runtime status target is invalid.")
        if environment is not None:
            environment_json = _environment_json(environment)
            if environment.provider == "openshell":
                native = self._require_native_module("runtime_status")
                try:
                    raw = await asyncio.get_running_loop().run_in_executor(
                        _CHECK_EXECUTOR,
                        native.runtime_status_environment,
                        environment_json,
                        agent_name,
                        runtime_id,
                    )
                except Exception as error:
                    code = getattr(error, "code", None)
                    if code in ("wrong_agent", "runtime_unavailable"):
                        raise FabricStateError(
                            "The selected runtime is unavailable.",
                            stage="status",
                            code=code,
                        ) from None
                    raise FabricRuntimeError(
                        "The runtime status transport failed.", stage="status"
                    ) from None
                try:
                    encoded = raw.encode("utf-8")
                    if len(encoded) > 4 * 1024 * 1024:
                        raise ValueError()

                    def unique(pairs):
                        result = {}
                        for key, value in pairs:
                            if key in result:
                                raise ValueError("duplicate runtime status field")
                            result[key] = value
                        return result

                    report = RuntimeStatusReport.from_mapping(
                        json.loads(encoded, object_pairs_hook=unique)
                    )
                    if (report.runtime_id, report.agent_name) != (
                        runtime_id,
                        agent_name,
                    ):
                        raise ValueError()
                    if report.server_state is None or (
                        report.handle is not None
                        and report.handle.environment["provider"] != "local"
                    ):
                        raise ValueError()
                    return report
                except (
                    FabricConfigError,
                    ValueError,
                    TypeError,
                    AttributeError,
                    RecursionError,
                ):
                    raise FabricConfigError(
                        "The runtime status report is invalid."
                    ) from None
            if environment.provider != "local":
                raise FabricConfigError(
                    "Runtime status supports local and OpenShell environments."
                )
        with self._runtime_records_lock:
            runtime = self._runtimes.get(runtime_id)
            if runtime is not None:
                handle = runtime.handle
                environment_identity = (
                    handle.environment["provider"],
                    handle.environment["environment_id"],
                )
                status = runtime.status
                report = RuntimeStatusReport.from_mapping(
                    {
                        "runtime_id": runtime_id,
                        "agent_name": handle.agent_name,
                        "status": status.value,
                        "handle": None
                        if status is RuntimeStatus.STOPPED
                        else handle.to_mapping(),
                        "server_state": None,
                    }
                )
            else:
                record = self._stopped_status.get(runtime_id)
                if record is None:
                    raise FabricStateError(
                        "The selected runtime is unavailable.",
                        stage="status",
                        code="runtime_unavailable",
                    )
                environment_identity, report, _ = record
        if report.agent_name != agent_name:
            raise FabricStateError(
                "The request does not identify this agent.",
                stage="status",
                code="wrong_agent",
            )
        if (
            environment is not None
            and (environment.provider, environment.environment_id)
            != environment_identity
        ):
            raise FabricStateError(
                "The selected environment does not own this runtime.",
                stage="status",
                code="runtime_unavailable",
            )
        return report

    @staticmethod
    def _runtime_artifacts(runtime: Runtime) -> str | None:
        mapping = runtime._plan.to_mapping()
        configured = mapping["config"].get("runtime", {}).get(
            "artifacts"
        ) or runtime.handle.environment.get("artifacts")
        if configured is None:
            return None
        from pathlib import Path

        return str(Path(mapping["base_dir"]) / configured)

    def _evict_stopped_runtime_records(self, *, reserve: int = 0) -> int:
        """Caller holds the registry lock through admission or replacement."""
        occupied = (
            len(self._runtimes)
            + len(self._stopped_status)
            + len(self._pending_runtime_starts)
        )
        while occupied + reserve > _MAX_RUNTIME_RECORDS and self._stopped_status:
            self._stopped_status.popitem(last=False)
            occupied -= 1
        return occupied

    def _record_stopped_runtime(
        self, runtime: Runtime, *, replaced: bool = False
    ) -> None:
        with self._runtime_records_lock:
            if (
                not replaced and runtime.status is not RuntimeStatus.STOPPED
            ) or self._runtimes.get(runtime.runtime_id) is not runtime:
                return
            handle = runtime.handle
            self._stopped_status[runtime.runtime_id] = (
                (handle.environment["provider"], handle.environment["environment_id"]),
                RuntimeStatusReport.from_mapping(
                    {
                        "runtime_id": runtime.runtime_id,
                        "agent_name": handle.agent_name,
                        "status": "stopped",
                        "handle": None,
                        "server_state": None,
                    }
                ),
                self._runtime_artifacts(runtime),
            )
            self._stopped_status.move_to_end(runtime.runtime_id)
            self._runtimes.pop(runtime.runtime_id, None)

    def _set_execution_participant(self, participant: str) -> None:
        """Relabel only this instance's own cached observations when embedded."""
        from nemo_fabric_evidence.evidence import ExecutionEvidence

        with self._software_snapshot_lock:
            snapshot = self._software_snapshot
            if snapshot is not None:
                snapshot = ExecutionEvidence.from_mapping(snapshot.to_mapping())
                for environment in snapshot.software_environments:
                    environment.participants = [
                        participant if value == self._execution_participant else value
                        for value in environment.participants
                    ]
                self._software_snapshot = snapshot
            self._execution_participant = participant

    def _with_provenance(self, config: FabricConfig) -> FabricConfig:
        if not isinstance(config, FabricConfig):
            _config_json(config)
        if not config.provenance.enabled:
            return config
        from nemo_fabric.provenance import sdk_snapshot, with_snapshot

        with self._software_snapshot_lock:
            snapshot = self._software_snapshot
            if snapshot is None:
                snapshot = sdk_snapshot(self._execution_participant)
                # Another SDK instance may temporarily own the process-wide
                # collector. Retry initialization later instead of caching
                # that transient gap for this instance's entire lifetime.
                if not any(
                    env.reason == "collector_busy"
                    for env in snapshot.software_environments
                ):
                    self._software_snapshot = snapshot
        return with_snapshot(config, snapshot)

    async def check(
        self,
        *,
        request: CheckRequest,
        environment: EnvironmentHandle | None = None,
        service: ServiceHandle | None = None,
    ) -> CheckReport:
        """Check server, runtime, or service health.

        OpenShell checks execute ``fabric-agent-ctl check`` inside the selected
        sandbox. Runtime checks then use the local SDK and an independent
        adapter health channel. Local server checks return unsupported.
        The request's single deadline covers routing, all levels, and decoding.
        Timeouts return ``unknown`` with reason ``probe_timeout``.
        Service checks use the selected process-local ``ServiceHandle``.

        Args:
            environment: Prepared or attached environment for server or runtime scope.
            service: Prepared or attached service handle for service scope.
            request: Typed scope, runtime or service target, highest level, and timeout.

        Returns:
            An immutable ``CheckReport`` with ordered health observations.

        Raises:
            FabricConfigError: If arguments or returned evidence are invalid.
            FabricNativeUnavailableError: If the native extension is missing.
            FabricRuntimeError: If transport fails before a report can be formed.
        """
        started = time.monotonic()
        if not isinstance(request, CheckRequest):
            raise FabricConfigError("request must be a CheckRequest")
        if request.scope == "service":
            if environment is not None or not isinstance(service, ServiceHandle):
                raise FabricConfigError(
                    "service checks require a ServiceHandle and no environment"
                )
            if service.service_id != request.service_id:
                raise FabricConfigError(
                    "service handle does not match the requested service ID"
                )
            target_json = json.dumps(service.to_mapping())
        else:
            if service is not None:
                raise FabricConfigError(
                    "server and runtime checks cannot select a service"
                )
            target_json = _environment_json(environment)
        native = self._require_native_module("check")
        remaining = request.timeout_seconds - (time.monotonic() - started)
        if remaining <= 0:
            return _timeout_report(request, started)

        def probe() -> str | None:
            budget = request.timeout_seconds - (time.monotonic() - started)
            if budget <= 0:
                return None
            payload = request.to_mapping()
            payload["timeout_seconds"] = budget
            check = (
                native.check_service
                if request.scope == "service"
                else native.check_environment
            )
            return check(target_json, json.dumps(payload, allow_nan=False))

        try:
            raw = await asyncio.wait_for(
                asyncio.get_running_loop().run_in_executor(_CHECK_EXECUTOR, probe),
                remaining,
            )
        except TimeoutError:
            return _timeout_report(request, started)
        except Exception:
            raise FabricRuntimeError(
                "The health transport failed.", stage="check"
            ) from None
        if raw is None:
            return _timeout_report(request, started)
        try:

            def unique(pairs):
                value = {}
                for key, item in pairs:
                    if key in value:
                        raise ValueError("duplicate check field")
                    value[key] = item
                return value

            decoded = json.loads(raw, object_pairs_hook=unique)
            report = CheckReport.from_mapping(decoded)
        except (ValueError, TypeError):
            raise FabricConfigError("The check report is invalid.") from None
        if (
            report.scope,
            report.runtime_id,
            report.service_id,
            report.requested_level,
        ) != (
            request.scope,
            request.runtime_id,
            request.service_id,
            request.level,
        ):
            raise FabricConfigError(
                "The check report does not match the requested target."
            )
        if time.monotonic() - started >= request.timeout_seconds:
            return _timeout_report(request, started)
        report._complete(started)
        if report.elapsed_ms >= request.timeout_seconds * 1000:
            return _timeout_report(request, started)
        return report

    def plan(
        self,
        config: FabricConfig,
        *,
        base_dir: str | os.PathLike[str] | None = None,
    ) -> RunPlan:
        """Resolve a complete typed configuration into an immutable execution plan.

        Planning resolves the selected adapter and reports optional runtime
        capabilities such as streaming, updates, and cancellation. Planning
        does not start the runtime.

        Args:
            config: Complete typed ``FabricConfig``. Raw mappings are not
                accepted.
            base_dir: Base directory for resolving relative paths.

        Returns:
            A ``RunPlan`` containing the canonical config, path context,
            adapter, and declared runtime capabilities.

        Raises:
            FabricConfigError: If the config or adapter resolution is invalid.
            FabricNativeUnavailableError: If the native extension is not
                installed.
        """

        native = self._require_native_module("plan")
        try:
            raw = native.plan_config(
                _config_json(config),
                _base_dir_arg(base_dir),
            )
            mapping = json.loads(raw)
            if config.tools is not None and config.tools.guard is not None:
                projected = (
                    mapping.get("agent_config", {}).get("tools", {}).get("guard")
                )
                if (
                    not isinstance(projected, dict)
                    or projected.get("contract_version") != "fabric.tool_guard/v1alpha1"
                ):
                    raise FabricConfigError(
                        "Native runtime did not project tools.guard; install matching guard-aware Fabric packages"
                    )
            return RunPlan.from_mapping(mapping)
        except FabricError:
            raise
        except Exception as error:
            raise FabricConfigError(str(error)) from error

    async def doctor(
        self,
        config: FabricConfig,
        *,
        base_dir: str | os.PathLike[str] | None = None,
    ) -> DoctorReport:
        """Diagnose a planned agent without starting its runtime.

        Doctor checks the resolved adapter, capability mappings, and declared
        environment requirements using the native NeMo Fabric core.

        Args:
            config: Complete typed ``FabricConfig``.
            base_dir: Base directory for resolving relative paths.

        Returns:
            A ``DoctorReport`` with aggregate status and ordered checks.

        Raises:
            FabricConfigError: If inputs or native diagnostic output are
                invalid.
            FabricNativeUnavailableError: If the native extension is not
                installed.
        """

        native = self._require_native_module("doctor")

        def diagnose() -> DoctorReport:
            raw = native.doctor_config(
                _config_json(config),
                _base_dir_arg(base_dir),
            )
            return DoctorReport.from_mapping(json.loads(raw))

        try:
            return await _call_blocking(diagnose)
        except FabricError:
            raise
        except Exception as error:
            raise FabricConfigError(str(error)) from error

    async def run(
        self,
        config: FabricConfig,
        *,
        base_dir: str | os.PathLike[str] | None = None,
        input: Any = None,
        request: RunRequest | None = None,
        session_ref: SessionRef | None = None,
        expected_descriptor_sha256: str | None = None,
    ) -> RunResult:
        """Execute one complete start, invoke, and stop lifecycle.

        ``input`` and ``request`` are mutually exclusive. Omitting both produces
        an empty text input. Use ``RunRequest`` when the invocation needs a
        caller-owned request ID, context, or overrides.
        NeMo Fabric attempts to stop a started runtime even when invocation fails.
        Unconfirmed cleanup raises an error with ``cleanup_runtime`` for an
        explicit stop retry in the same process.

        Args:
            config: Complete typed ``FabricConfig``.
            base_dir: Base directory for resolving relative paths.
            session_ref: Native session to resume. Durable sessions
                require retained storage and adapter support. Omission starts fresh.
            input: JSON-compatible invocation input.
            request: Complete validated ``RunRequest``.
            expected_descriptor_sha256: Optional host-inspection fingerprint.
                Reject descriptor drift before starting the runtime.

        Returns:
            The normalized ``RunResult``, including output, artifacts,
            telemetry references, lifecycle events, and structured error data.

        Raises:
            FabricConfigError: If input and request are combined, request data is not
                JSON-compatible, or config resolution fails.
            FabricNativeUnavailableError: If the native extension is not
                installed.
            FabricRuntimeError: If the native runtime lifecycle fails before a
                normalized result can be returned.
        """

        plan = await _call_blocking(
            lambda: self.plan(self._with_provenance(config), base_dir=base_dir)
        )
        if expected_descriptor_sha256 is not None:
            _verify_adapter_descriptor(plan, expected_descriptor_sha256)
        request_payload = _run_request_payload(
            input=input,
            request=request,
        )
        plan = _with_session_ref(plan, session_ref)
        native = self._require_native_module("run")
        try:
            return RunResult.from_mapping(
                await _run_native_lifecycle(native, plan.to_mapping(), request_payload)
            )
        except (FabricError, asyncio.CancelledError) as error:
            self._attach_cleanup_runtime(error, plan)
            # The selected report already includes the caller and guest SDK facts.
            # Optional evidence must not change the lifecycle exception or cause.
            if isinstance(error, FabricError):
                evidence = error.details.get("runtime_evidence")
                if not isinstance(evidence, dict):
                    evidence = error.details["runtime_evidence"] = {}
            else:
                evidence = getattr(error, "_fabric_runtime_evidence", {})
                error._fabric_runtime_evidence = evidence
            evidence["execution"] = (
                plan.to_mapping()["config"].get("provenance", {}).get("reports")
            )
            raise

    def _attach_cleanup_runtime(self, error: BaseException, plan: RunPlan) -> None:
        cleanup = getattr(error, "_fabric_cleanup_runtime_handle", None)
        if cleanup is not None:
            cleanup_plan = getattr(error, "_fabric_cleanup_runtime_plan", None)
            with self._runtime_records_lock:
                existing = self._runtimes.get(cleanup["runtime_id"])
                recovery = (
                    existing
                    if existing is not None
                    and existing.handle == RuntimeHandle.from_mapping(cleanup)
                    else Runtime(
                        client=self, plan=cleanup_plan or plan, runtime=cleanup
                    )
                )
            if cleanup_plan is not None:
                del error._fabric_cleanup_runtime_plan
            recovery._status = RuntimeStatus.FAILED
            if isinstance(error, FabricError):
                error._cleanup_runtime = recovery
            else:
                error.cleanup_runtime = recovery
            del error._fabric_cleanup_runtime_handle

    async def _call_start_with_cleanup(self, start: Any, plan: RunPlan) -> Any:
        cleanup = None

        def call():
            nonlocal cleanup
            try:
                return start()
            except Exception as error:
                cleanup = getattr(error, "_fabric_cleanup_runtime_handle", None)
                raise

        try:
            return await _call_blocking(call)
        except BaseException as error:
            if cleanup is not None:
                failure = (
                    error
                    if isinstance(error, (FabricError, asyncio.CancelledError))
                    else _runtime_error(error, stage="start")
                )
                failure._fabric_cleanup_runtime_handle = cleanup
                self._attach_cleanup_runtime(failure, plan)
                if failure is not error:
                    raise failure from error
            raise

    async def start_runtime(
        self,
        config: FabricConfig,
        *,
        base_dir: str | os.PathLike[str] | None = None,
        overrides: Mapping[str, Any] | None = None,
        session_ref: SessionRef | None = None,
        streaming: bool = False,
        launch_collector: bool | None = None,
        completion_wait_timeout: float = 1.0,
        service: Service | None = None,
        expected_descriptor_sha256: str | None = None,
    ) -> Runtime:
        """Start a stateful runtime for one or more ordered invocations.

        Each call starts a new logical runtime. Runtime-scoped overrides are
        recursively merged below invocation-scoped overrides. With NVIDIA NeMo
        Relay enabled, ``streaming=True`` uses collector-backed streaming.
        By default, streaming starts an embedded collector. Set
        ``launch_collector=False`` to use an externally managed collector. Pi
        requires the embedded collector because its ATOF records do not carry
        NeMo Fabric request IDs.

        Args:
            config: Complete typed ``FabricConfig``.
            base_dir: Base directory for resolving relative paths.
            session_ref: Native session to resume. Durable sessions
                require retained storage and adapter support. Omission starts fresh.
            overrides: JSON-compatible overrides applied to every invocation
                in the runtime unless superseded by invocation overrides.
            streaming: Whether to enable collector-backed NeMo Relay ATOF
                streaming for ``Runtime.invoke_stream()``.
            launch_collector: Whether to launch an embedded collector. ``None``
                defaults to ``True`` when streaming is enabled. ``False`` uses
                an externally managed collector. Pi does not support ``False``.
                This argument cannot be set unless ``streaming=True``.
            completion_wait_timeout: Maximum seconds the embedded collector
                waits for a Pi ``agent_settled`` marker after invocation. Increase
                this value when Relay delivery can be delayed. This value is
                ignored unless Pi streaming uses the embedded collector.
            service: Optional prepared or attached service. When supplied, the
                runtime connects to that service instead of creating its own.
            expected_descriptor_sha256: Optional descriptor fingerprint from host
                inspection. Matching metadata does not qualify an attached service's
                deployment-owned skills or MCP configuration.

        Returns:
            An active ``Runtime``. Use it as an asynchronous context
            manager to guarantee runtime shutdown.

        Raises:
            FabricConfigError: If inputs or overrides are invalid, streaming is
                requested without NeMo Relay enabled, ``launch_collector`` is
                set without streaming, Pi is configured with an external
                collector, or an external collector has no sink.
            FabricStateError: If active, failed, and pending runtimes fill the
                client's 128-record limit (``runtime_limit_reached``).
            FabricNativeUnavailableError: If the native extension is not
                installed.
            FabricRuntimeError: If runtime startup fails.
        """

        return await self._start_runtime(
            config,
            session_ref=session_ref,
            base_dir=base_dir,
            overrides=overrides,
            streaming=streaming,
            launch_collector=launch_collector,
            completion_wait_timeout=completion_wait_timeout,
            service=service,
            expected_descriptor_sha256=expected_descriptor_sha256,
        )

    async def prepare_environment(
        self,
        config: FabricConfig,
        *,
        base_dir: str | os.PathLike[str] | None = None,
    ) -> EnvironmentHandle:
        """Prepare an execution environment.

        The returned local handle is independent of any runtime session. The
        caller owns the lifecycle decision and must eventually pass it to
        ``release_environment()``. Non-local providers must add their own
        preparation support before they can be used here.

        Args:
            config: Complete typed ``FabricConfig`` describing the environment.
            base_dir: Base directory for resolving relative paths.

        Returns:
            A typed, immutable ``EnvironmentHandle``.

        Raises:
            FabricConfigError: If config resolution or the returned handle is invalid.
            FabricNativeUnavailableError: If the native extension is not installed.
            FabricRuntimeError: If environment preparation fails.
        """

        plan = await _call_blocking(
            lambda: self.plan(self._with_provenance(config), base_dir=base_dir)
        )
        native = self._require_native_module("prepare_environment")
        prepared: str | None = None

        def prepare() -> str:
            nonlocal prepared
            prepared = native.prepare_environment(json.dumps(plan.to_mapping()))
            return prepared

        try:
            raw = await _call_blocking(prepare)
            return EnvironmentHandle.from_mapping(json.loads(raw))
        except asyncio.CancelledError as cancelled:
            if prepared is not None:
                cleanup = asyncio.create_task(
                    asyncio.to_thread(native.release_environment, prepared)
                )
                try:
                    while not cleanup.done():
                        try:
                            await asyncio.sleep(0.01)
                        except asyncio.CancelledError:
                            continue
                    cleanup.result()
                except Exception as cleanup_error:
                    try:
                        details = json.loads(prepared)
                    except (TypeError, ValueError):
                        details = {}
                    if not isinstance(details, dict):
                        details = {}
                    identity = {
                        key: details[key]
                        for key in ("provider", "environment_id")
                        if key in details
                    }
                    connection = details.get("connection", {})
                    if isinstance(connection, dict):
                        identity.update(
                            (key, connection[key])
                            for key in ("sandbox_id", "sandbox_name")
                            if key in connection
                        )
                    message = (
                        "environment cleanup failed after preparation was cancelled "
                        f"for {json.dumps(identity, sort_keys=True)}: {cleanup_error}"
                    )
                    cancelled.add_note(message)
                    logger.error("%s", message, exc_info=True)
            raise
        except FabricError:
            raise
        except Exception as error:
            raise FabricRuntimeError(str(error), stage="environment_prepare") from error

    async def attach_environment(
        self,
        config: FabricConfig,
        reference: EnvironmentReference,
        *,
        base_dir: str | os.PathLike[str] | None = None,
    ) -> EnvironmentHandle:
        """Verify and attach to an existing caller-owned environment.

        Attachment does not create the provider resource and does not grant
        Fabric deletion authority. Attachment is available only when the
        selected provider implements it. The returned handle can be passed to
        ``start_runtime_in()`` and later to ``release_environment()`` to detach.

        Args:
            config: Complete typed ``FabricConfig`` with caller-owned environment settings.
            reference: Provider-specific identity of the existing resource.
            base_dir: Base directory for resolving relative paths.

        Returns:
            A verified, immutable ``EnvironmentHandle``.

        Raises:
            FabricConfigError: If config, reference, or returned handle is invalid.
            FabricNativeUnavailableError: If the native extension is not installed.
            FabricRuntimeError: If environment verification or attachment fails.
        """

        reference_json = _environment_reference_json(reference)
        plan = await _call_blocking(
            lambda: self.plan(self._with_provenance(config), base_dir=base_dir)
        )
        native = self._require_native_module("attach_environment")
        try:
            raw = await _call_blocking(
                lambda: native.attach_environment(
                    json.dumps(plan.to_mapping()), reference_json
                )
            )
            return EnvironmentHandle.from_mapping(json.loads(raw))
        except FabricError:
            raise
        except Exception as error:
            raise FabricRuntimeError(str(error), stage="environment_attach") from error

    async def start_runtime_in(
        self,
        config: FabricConfig,
        environment: EnvironmentHandle,
        *,
        base_dir: str | os.PathLike[str] | None = None,
        overrides: Mapping[str, Any] | None = None,
        session_ref: SessionRef | None = None,
        streaming: bool = False,
    ) -> Runtime:
        """Start one stateful runtime in an explicitly prepared or attached environment.

        Starting or stopping the runtime does not release ``environment``.
        Runtime and reuse limits depend on the provider. Release the environment
        separately after stopping the runtime and collecting results. Runtime
        startup is supported by local environments and the OpenShell command
        bridge. OpenShell invocation is buffered and supports multiple runtime
        IDs per sandbox.

        Args:
            config: Complete typed ``FabricConfig`` matching the environment.
            environment: Handle returned by ``prepare_environment()`` or
                ``attach_environment()``.
            base_dir: Base directory for resolving relative paths.
            session_ref: Native session to resume. Durable sessions
                require retained storage and adapter support. Omission starts fresh.
            overrides: JSON-compatible runtime-scoped invocation overrides.
            streaming: Whether to provision NeMo Relay ATOF streaming.

        Returns:
            An active ``Runtime`` bound to ``environment``.

        Raises:
            FabricConfigError: If inputs are invalid or the handle does not match the plan.
            FabricStateError: If active, failed, and pending runtimes fill the
                client's 128-record limit (``runtime_limit_reached``).
            FabricNativeUnavailableError: If the native extension is not installed.
            FabricRuntimeError: If runtime startup fails.
        """

        _environment_json(environment)
        if environment.provider == "openshell" and streaming:
            raise FabricConfigError(
                "OpenShell supports buffered invocation; streaming is unavailable"
            )
        return await self._start_runtime(
            config,
            environment=environment,
            session_ref=session_ref,
            base_dir=base_dir,
            overrides=overrides,
            streaming=streaming,
        )

    async def release_environment(self, environment: EnvironmentHandle) -> None:
        """Release or detach a prepared environment through its provider.

        Local and externally owned environments detach without deletion.
        Provider-managed, Fabric-owned environments may be deleted according
        to their normalized ownership contract.

        Args:
            environment: Handle returned by ``prepare_environment()`` or
                ``attach_environment()``.

        Raises:
            FabricConfigError: If ``environment`` is not a typed handle.
            FabricNativeUnavailableError: If the native extension is not installed.
            FabricRuntimeError: If release or detach fails.
        """

        environment_json = _environment_json(environment)
        native = self._require_native_module("release_environment")
        try:
            await _call_blocking(lambda: native.release_environment(environment_json))
        except FabricError:
            raise
        except Exception as error:
            raise FabricRuntimeError(str(error), stage="environment_release") from error

    async def _start_runtime(
        self,
        config: FabricConfig,
        *,
        environment: EnvironmentHandle | None = None,
        base_dir: str | os.PathLike[str] | None = None,
        overrides: Mapping[str, Any] | None = None,
        session_ref: SessionRef | None = None,
        streaming: bool = False,
        launch_collector: bool | None = None,
        completion_wait_timeout: float = 1.0,
        service: Service | None = None,
        expected_descriptor_sha256: str | None = None,
    ) -> Runtime:
        reservation = object()
        with self._runtime_records_lock:
            occupied = self._evict_stopped_runtime_records(reserve=1)
            if occupied >= _MAX_RUNTIME_RECORDS:
                raise FabricStateError(
                    "The client runtime limit has been reached; stop an owned runtime before starting another.",
                    stage="start",
                    code="runtime_limit_reached",
                )
            self._pending_runtime_starts.add(reservation)
        try:
            return await self._start_runtime_reserved(
                config,
                reservation=reservation,
                environment=environment,
                session_ref=session_ref,
                base_dir=base_dir,
                overrides=overrides,
                streaming=streaming,
                launch_collector=launch_collector,
                completion_wait_timeout=completion_wait_timeout,
                service=service,
                expected_descriptor_sha256=expected_descriptor_sha256,
            )
        finally:
            with self._runtime_records_lock:
                self._pending_runtime_starts.discard(reservation)

    async def _start_runtime_reserved(
        self,
        config: FabricConfig,
        *,
        reservation: object,
        environment: EnvironmentHandle | None = None,
        base_dir: str | os.PathLike[str] | None = None,
        overrides: Mapping[str, Any] | None = None,
        session_ref: SessionRef | None = None,
        streaming: bool = False,
        launch_collector: bool | None = None,
        completion_wait_timeout: float = 1.0,
        service: Service | None = None,
        expected_descriptor_sha256: str | None = None,
    ) -> Runtime:
        runtime_overrides = _json_mapping(overrides, "runtime overrides")
        if service is not None and not isinstance(service, Service):
            raise FabricConfigError("service must be a Service")
        collector: AsyncExitStack | None = None
        collector_client: _AtofCollectorClient | None = None
        runtime_config = config
        uses_pi_adapter = (
            config.harness is not None and config.harness.adapter_id == _PI_ADAPTER_ID
        )

        async def close_streaming_resources() -> None:
            try:
                if collector_client is not None:
                    await collector_client.aclose()
            finally:
                if collector is not None:
                    await collector.aclose()

        if streaming and config.tools is not None and config.tools.guard is not None:
            raise FabricConfigError("tools.guard currently requires buffered execution")
        if launch_collector is not None and not streaming:
            raise FabricConfigError("launch_collector requires streaming=True")
        if streaming and not _relay_enabled(config):
            raise FabricConfigError("streaming requires Relay telemetry to be enabled")
        if (
            streaming
            and launch_collector is not False
            and uses_pi_adapter
            and (
                isinstance(completion_wait_timeout, bool)
                or not isinstance(completion_wait_timeout, (int, float))
                or not math.isfinite(completion_wait_timeout)
                or completion_wait_timeout <= 0
            )
        ):
            raise FabricConfigError(
                "completion_wait_timeout must be a finite number greater than zero"
            )
        effective_completion_wait_timeout = (
            float(completion_wait_timeout)
            if streaming and launch_collector is not False and uses_pi_adapter
            else 1.0
        )
        if streaming and launch_collector is False and uses_pi_adapter:
            raise FabricConfigError(
                "Pi Relay streaming requires the embedded collector; "
                "launch_collector=False is not supported"
            )
        service_guard = AsyncExitStack()
        service_handle: dict[str, Any] | None = None

        async def close_start_resources() -> None:
            try:
                await close_streaming_resources()
            finally:
                await service_guard.aclose()

        try:
            if service is not None:
                await service_guard.enter_async_context(service._runtime_start())
                if service.status is not ServiceStatus.ACTIVE:
                    raise FabricConfigError("service must be active")
                service_handle = service.handle.to_mapping()
        except BaseException:
            await service_guard.aclose()
            raise
        if streaming:
            try:
                if launch_collector is not False:
                    try:
                        from nemo_fabric_collector import serve_collector
                    except ImportError as error:
                        raise FabricConfigError(
                            "local adapter streaming requires the collector; "
                            "install nemo-fabric[streaming]"
                        ) from error
                    collector = AsyncExitStack()
                    collector_base_url = await collector.enter_async_context(
                        serve_collector(
                            host="127.0.0.1",
                            port=0,
                            standalone=True,
                            completion_wait_timeout=effective_completion_wait_timeout,
                        )
                    )
                    runtime_config = _with_stream_sink(config, collector_base_url)
                    stream_sink = _configured_stream_sink(runtime_config)
                    if stream_sink is None:
                        raise RuntimeError("failed to configure the ATOF collector")
                else:
                    stream_sink = _configured_stream_sink(config)
                    if stream_sink is None:
                        raise FabricConfigError(
                            "external collector streaming requires a configured "
                            "nemo-fabric-stream collector sink"
                        )
                collector_client = _AtofCollectorClient.from_sink(
                    stream_sink,
                    timeout_seconds=(
                        max(
                            stream_sink.timeout_millis / 1000,
                            effective_completion_wait_timeout
                            + _COLLECTOR_CONTROL_TIMEOUT_MARGIN_SECONDS,
                        )
                        if launch_collector is not False
                        else None
                    ),
                )
                if runtime_config is config:
                    runtime_config = config.model_copy(deep=True)
                runtime_stream_sink = _configured_stream_sink(runtime_config)
                if runtime_stream_sink is not None:
                    runtime_stream_sink.url = f"{collector_client.base_url}/v1/atof"
            except asyncio.CancelledError:
                await close_start_resources()
                raise
            except FabricError:
                await close_start_resources()
                raise
            except Exception as error:
                await close_start_resources()
                raise FabricRuntimeError(
                    str(error),
                    stage="start",
                    code="collector_start_failed",
                ) from error
            except BaseException:
                await close_start_resources()
                raise

        try:
            plan = await _call_blocking(
                lambda: self.plan(
                    self._with_provenance(runtime_config), base_dir=base_dir
                )
            )
            if expected_descriptor_sha256 is not None:
                _verify_adapter_descriptor(plan, expected_descriptor_sha256)
            plan = _with_session_ref(plan, session_ref)
            method = "start_runtime_in" if environment is not None else "start_runtime"
            native = self._require_native_module(method)
        except BaseException:
            await close_start_resources()
            raise
        started_runtime: dict[str, Any] | None = None

        def start() -> dict[str, Any]:
            nonlocal started_runtime
            plan_json = json.dumps(plan.to_mapping())
            if environment is not None:
                raw = native.start_runtime_in(plan_json, _environment_json(environment))
            elif service_handle is not None:
                raw = native.start_runtime_with_service(
                    plan_json, json.dumps(service_handle)
                )
            else:
                raw = native.start_runtime(plan_json)
            started_runtime = json.loads(raw)
            return started_runtime

        try:
            runtime = await self._call_start_with_cleanup(start, plan)
        except asyncio.CancelledError:
            if started_runtime is not None:
                try:
                    await _call_blocking(
                        lambda: json.loads(
                            native.stop_runtime(
                                json.dumps(plan.to_mapping()),
                                json.dumps(started_runtime),
                            )
                        )
                    )
                except Exception:
                    pass
            await close_start_resources()
            raise
        except FabricError:
            await close_start_resources()
            raise
        except Exception as error:
            await close_start_resources()
            raise _runtime_error(error, stage="start") from error
        except BaseException:
            await close_start_resources()
            raise
        await service_guard.aclose()
        owned_runtime = Runtime(
            client=self,
            plan=plan,
            runtime=runtime,
            overrides=runtime_overrides,
            collector=collector,
            collector_client=collector_client,
        )
        with self._runtime_records_lock:
            duplicate = (
                owned_runtime.runtime_id in self._runtimes
                or owned_runtime.runtime_id in self._stopped_status
            )
            if not duplicate:
                self._runtimes[owned_runtime.runtime_id] = owned_runtime
                self._pending_runtime_starts.remove(reservation)
        if duplicate:
            # A duplicate native identity cannot safely replace an existing owner
            # or be stopped independently. The enclosing server retains its
            # uncertain-start marker so the supervisor can replace the sandbox.
            await close_start_resources()
            raise FabricStateError(
                "Fabric returned a runtime identifier that is already owned.",
                stage="start",
                code="runtime_id_conflict",
            )
        return owned_runtime

    async def prepare_service(
        self,
        config: FabricConfig,
        *,
        base_dir: str | os.PathLike[str] | None = None,
    ) -> Service:
        """Create and supervise a Fabric-owned long-lived service.

        The selected adapter maps the normalized configuration into its service
        configuration. The returned handle is process-local and can be shared
        by multiple runtimes created from the same resolved plan.

        Args:
            config: Complete typed ``FabricConfig``.
            base_dir: Base directory for resolving relative paths.

        Returns:
            An active Fabric-owned ``Service``. Use it as an asynchronous
            context manager to guarantee shutdown.

        Raises:
            FabricConfigError: If planning or adapter configuration is invalid.
            FabricNativeUnavailableError: If the native extension is not
                installed.
            FabricRuntimeError: If service startup fails.
        """

        plan = await _call_blocking(
            lambda: self.plan(self._with_provenance(config), base_dir=base_dir)
        )
        native = self._require_native_module("prepare_service")
        started_service: dict[str, Any] | None = None

        def prepare() -> dict[str, Any]:
            nonlocal started_service
            started_service = json.loads(
                native.prepare_service(json.dumps(plan.to_mapping()))
            )
            return started_service

        try:
            handle = ServiceHandle.from_mapping(
                await self._call_start_with_cleanup(prepare, plan)
            )
        except BaseException as error:
            await _release_registered_service(native, plan, started_service)
            if isinstance(error, (asyncio.CancelledError, FabricError)):
                raise
            if isinstance(error, Exception):
                raise _runtime_error(error, stage="start") from error
            raise
        return Service(client=self, plan=plan, service=handle)

    async def attach_service(
        self,
        config: FabricConfig,
        reference: ServiceReference,
        *,
        base_dir: str | os.PathLike[str] | None = None,
    ) -> Service:
        """Validate and attach to a caller-owned long-lived service.

        The adapter validates the reference against the normalized
        configuration and writes any resolved credentials only to private,
        process-local connection material. Releasing the returned service
        detaches NeMo Fabric without stopping the caller-owned service.

        Args:
            config: Complete typed ``FabricConfig``.
            reference: Adapter-specific endpoint and credential references.
                Do not include credential values.
            base_dir: Base directory for resolving relative paths.

        Returns:
            An active caller-owned ``Service``. Use it as an asynchronous
            context manager to guarantee detach.

        Raises:
            FabricConfigError: If the reference, plan, or adapter configuration
                is invalid.
            FabricNativeUnavailableError: If the native extension is not
                installed.
            FabricRuntimeError: If attachment or validation fails.
        """

        if not isinstance(reference, ServiceReference):
            raise FabricConfigError("reference must be a ServiceReference")
        plan = await _call_blocking(
            lambda: self.plan(self._with_provenance(config), base_dir=base_dir)
        )
        native = self._require_native_module("attach_service")
        attached_service: dict[str, Any] | None = None

        def attach() -> dict[str, Any]:
            nonlocal attached_service
            attached_service = json.loads(
                native.attach_service(
                    json.dumps(plan.to_mapping()),
                    json.dumps(reference.to_mapping()),
                )
            )
            return attached_service

        try:
            handle = ServiceHandle.from_mapping(
                await self._call_start_with_cleanup(attach, plan)
            )
        except BaseException as error:
            await _release_registered_service(native, plan, attached_service)
            if isinstance(error, (asyncio.CancelledError, FabricError)):
                raise
            if isinstance(error, Exception):
                raise _runtime_error(error, stage="start") from error
            raise
        return Service(client=self, plan=plan, service=handle)

    def _native_module(self) -> Any | None:
        return _native

    def _require_native_module(self, method: str) -> Any:
        native = self._native_module()
        if native is None:
            raise FabricNativeUnavailableError(
                f"{method} requires the nemo_fabric native extension",
                stage=method,
                code="native_unavailable",
            )
        return native


def _config_json(config: FabricConfig) -> str:
    if not isinstance(config, FabricConfig):
        if isinstance(config, Mapping):
            raise FabricConfigError(
                "config mappings are not accepted directly; "
                "use FabricConfig.from_mapping(...) first"
            )
        raise FabricConfigError("config must be a FabricConfig")
    return json.dumps(config.to_mapping())


def _environment_json(environment: EnvironmentHandle) -> str:
    if not isinstance(environment, EnvironmentHandle):
        if isinstance(environment, Mapping):
            raise FabricConfigError(
                "environment mappings are not accepted directly; "
                "use EnvironmentHandle.from_mapping(...) first"
            )
        raise FabricConfigError("environment must be an EnvironmentHandle")
    return json.dumps(environment.to_mapping())


def _environment_reference_json(reference: EnvironmentReference) -> str:
    if not isinstance(reference, EnvironmentReference):
        if isinstance(reference, Mapping):
            raise FabricConfigError(
                "reference mappings are not accepted directly; "
                "use EnvironmentReference.from_mapping(...) first"
            )
        raise FabricConfigError("reference must be an EnvironmentReference")
    return json.dumps(reference.to_mapping())


def _base_dir_arg(base_dir: str | os.PathLike[str] | None) -> str | None:
    return None if base_dir is None else os.fspath(base_dir)


def _with_session_ref(plan: RunPlan, session_ref: SessionRef | None) -> RunPlan:
    if session_ref is None:
        return plan
    if not isinstance(session_ref, SessionRef):
        raise FabricConfigError("session_ref must be a SessionRef")
    return RunPlan.from_mapping(
        {**plan.to_mapping(), "session_ref": session_ref.to_mapping()}
    )


async def _release_registered_service(
    native: Any,
    plan: RunPlan,
    service: dict[str, Any] | None,
) -> None:
    """Best-effort cleanup after native registration but before SDK handoff."""

    if service is None:
        return
    try:
        await _call_blocking(
            lambda: json.loads(
                native.release_service(
                    json.dumps(plan.to_mapping()),
                    json.dumps(service),
                )
            )
        )
    except Exception:
        pass
