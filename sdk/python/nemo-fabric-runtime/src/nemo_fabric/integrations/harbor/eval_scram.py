# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structured guard failures and an opt-in consumer that stops a Harbor job."""

from __future__ import annotations

import asyncio
import math
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from nemo_fabric.errors import FabricConfigError
from nemo_fabric.types import RunResult

__all__ = ["EvalScram", "EvalScramError", "EvalScramFailure", "configure_eval_scram"]

if TYPE_CHECKING:
    from harbor.job import Job
    from harbor.models.job.config import JobConfig
    from harbor.models.job.result import JobResult
    from harbor.trial.hooks import TrialHookEvent


class EvalScramFailure(BaseModel):
    """Consumer-facing execution error; never a verifier reward."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    contract_version: Literal["fabric.eval_scram/v1alpha1"] = (
        "fabric.eval_scram/v1alpha1"
    )
    code: Literal["tool_guard_trip", "eval_scram_signal_invalid"] = "tool_guard_trip"
    retryable: Literal[False] = False
    reason_code: str = Field(min_length=1, max_length=160)
    assessment_status: Literal["valid", "error"]
    shutdown_status: Literal["pending", "confirmed", "failed", "unknown"]
    runtime_id: str | None = None
    invocation_id: str | None = None
    request_id: str | None = None
    tool_call_id: str | None = Field(default=None, max_length=256)
    policy_digest: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    trial_id: str | None = None
    trial_name: str | None = None
    job_id: str | None = None
    evidence_refs: list[str] = Field(default_factory=list, max_length=4)
    job_shutdown_status: Literal["not_requested", "pending", "settled"] = (
        "not_requested"
    )
    evidence_error: Literal["write_failed"] | None = None
    job_cleanup_error_type: str | None = None

    @model_validator(mode="after")
    def _identity(self):
        if self.code == "tool_guard_trip" and any(
            not value or not value.strip()
            for value in (self.runtime_id, self.invocation_id, self.request_id)
        ):
            raise ValueError(
                "guard trip requires runtime, invocation and request identity"
            )
        if (
            self.code == "eval_scram_signal_invalid"
            and self.assessment_status != "error"
        ):
            raise ValueError("invalid signals are assessment errors")
        return self

    @classmethod
    def from_result(cls, result: RunResult) -> EvalScramFailure | None:
        """Use outer result identity; invalid evidence cannot become a valid assessment."""
        if result.error is None or result.error.code != "tool_guard_trip":
            return None
        record = result.error.metadata.get("tool_guard", {})
        identity = dict(
            runtime_id=result.runtime_id,
            invocation_id=result.invocation_id,
            request_id=result.request_id,
        )
        try:
            return cls(
                **identity,
                **{
                    key: record.get(key)
                    for key in (
                        "reason_code",
                        "assessment_status",
                        "shutdown_status",
                        "tool_call_id",
                        "policy_digest",
                    )
                },
            )
        except (ValidationError, AttributeError, TypeError):
            return cls(
                **identity,
                code="eval_scram_signal_invalid",
                reason_code="trip_evidence_invalid",
                assessment_status="error",
                shutdown_status="unknown",
            )


class EvalScramError(RuntimeError):
    """A latched guard failure, available without parsing an exception message."""

    def __init__(self, eval_error: EvalScramFailure):
        self.eval_error = eval_error
        self.retryable = False
        super().__init__(f"{eval_error.code}: {eval_error.reason_code}")


def configure_eval_scram(config: JobConfig) -> JobConfig:
    """Copy a Harbor JobConfig with nonretryable, ungraded bridge execution errors.

    Harbor 0.28 chooses policy by exception class name. RuntimeRequestError also
    covers lost/malformed runner responses: replay is unsafe in an armed job.
    """
    from harbor.models.job.config import JobConfig
    from harbor.models.trial.error_policy import ErrorPolicyOverride

    if not isinstance(config, JobConfig):
        raise FabricConfigError("config must be a Harbor JobConfig")

    result = config.model_copy(deep=True)
    overrides = dict(result.override_error_policy or {})
    prior = overrides.get("RuntimeRequestError")
    if prior is not None and (
        prior.should_grade is True
        or prior.has_valid_reward is True
        or prior.should_retry is True
    ):
        raise FabricConfigError(
            "Eval SCRAM conflicts with the job's RuntimeRequestError policy"
        )
    overrides["RuntimeRequestError"] = ErrorPolicyOverride(
        should_retry=False, should_grade=False, has_valid_reward=False
    )
    result.override_error_policy = overrides
    result.retry = result.retry.model_copy(
        update={
            "exclude_exceptions": set(result.retry.exclude_exceptions or ())
            | {"RuntimeRequestError"}
        }
    )
    return result


def _contexts(result: Any):
    yield result, getattr(result, "agent_result", None)
    for step in getattr(result, "step_results", None) or ():
        yield step, getattr(step, "agent_result", None)


class EvalScram:
    """Consumer-owned fail-fast controller for a fresh Harbor job.

    A trip cancels the owned Job.run task, which cancels its TaskGroup. The
    bridge never fabricates asyncio cancellation from an invocation outcome.
    """

    def __init__(self, *, shutdown_timeout_seconds: float = 30):
        if (
            isinstance(shutdown_timeout_seconds, bool)
            or not math.isfinite(shutdown_timeout_seconds)
            or not 0 < shutdown_timeout_seconds <= 300
        ):
            raise ValueError("shutdown_timeout_seconds must be finite and in (0,300]")
        self.shutdown_timeout_seconds = shutdown_timeout_seconds
        self.failure: EvalScramFailure | None = None
        self._tripped = asyncio.Event()
        self._job_task: asyncio.Task | None = None
        self._job_dir: Path | None = None
        self._running = False

    def reset(self) -> None:
        """Explicitly acknowledge a trip before a new job; never reset active cleanup."""
        if self._running or (self._job_task is not None and not self._job_task.done()):
            raise FabricConfigError(
                "Cannot reset Eval SCRAM while job shutdown is pending"
            )
        self._settle_shutdown()
        self.failure = None
        self._tripped = asyncio.Event()
        self._job_task = None
        self._job_dir = None

    def _settle_shutdown(self) -> None:
        if self._job_task is None or not self._job_task.done():
            return
        try:
            self._job_task.result()
        except asyncio.CancelledError:
            pass
        except Exception as error:
            if self.failure is not None:
                self.failure = self.failure.model_copy(
                    update={"job_cleanup_error_type": type(error).__name__}
                )
        if self.failure is not None:
            self.failure = self.failure.model_copy(
                update={"job_shutdown_status": "settled"}
            )
            self._persist()

    async def wait_for_shutdown(self) -> bool:
        """Wait up to the configured budget for pending owned-job cleanup."""
        if self._job_task is None:
            return True
        settled, _ = await asyncio.wait(
            {self._job_task}, timeout=self.shutdown_timeout_seconds
        )
        if settled:
            self._settle_shutdown()
        return bool(settled)

    def _persist(self) -> None:
        if self.failure is None or self._job_dir is None:
            return
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                prefix=".eval-scram-",
                dir=self._job_dir,
                delete=False,
            ) as file:
                temporary = file.name
                file.write(self.failure.model_dump_json(indent=2))
            os.replace(temporary, self._job_dir / "eval-scram.json")
        except OSError:
            self.failure = self.failure.model_copy(
                update={"evidence_error": "write_failed"}
            )
        finally:
            if temporary is not None:
                try:
                    Path(temporary).unlink(missing_ok=True)
                except OSError:
                    pass

    async def observe_trial(self, event: TrialHookEvent) -> None:
        """Observe AGENT_END promptly and END as a fallback, including step contexts."""
        if self.failure is not None:
            return
        for target, context in _contexts(event.result):
            metadata = getattr(context, "metadata", None)
            fabric = metadata.get("fabric") if isinstance(metadata, Mapping) else None
            raw = fabric.get("eval_error") if isinstance(fabric, Mapping) else None
            if raw is None:
                continue
            try:
                failure = EvalScramFailure.model_validate(raw)
            except (ValidationError, TypeError):
                failure = EvalScramFailure(
                    code="eval_scram_signal_invalid",
                    reason_code="eval_signal_invalid",
                    assessment_status="error",
                    shutdown_status="unknown",
                )
            self.failure = failure.model_copy(
                update={
                    "trial_id": str(event.trial_id),
                    "trial_name": event.trial_name,
                    "job_id": str(event.config.job_id)
                    if event.config.job_id is not None
                    else None,
                    "job_shutdown_status": "pending"
                    if self._job_task is not None
                    else "not_requested",
                }
            )
            # Preserve the initiating error before consumer cancellation reaches
            # Harbor's outer exception path. This uses Harbor's public result model.
            from harbor.models.trial.result import ExceptionInfo
            from nemo_fabric.integrations.harbor.fabric_agent import (
                _HarborEvalScramError,
            )

            prior = getattr(target, "exception_info", None)
            if prior is not None and context is not None:
                context.metadata["fabric"]["preceding_exception_type"] = (
                    prior.exception_type
                )
            target.exception_info = ExceptionInfo.from_exception(
                _HarborEvalScramError(self.failure),
                override_error_policy=event.config.override_error_policy,
            )
            self._persist()
            self._tripped.set()
            if self._job_task is not None:
                self._job_task.cancel()
            return

    async def _admit_trial(self, _event: Any) -> None:
        if self.failure is not None:
            from nemo_fabric.integrations.harbor.fabric_agent import RuntimeRequestError

            raise RuntimeRequestError("Eval SCRAM job admission is latched closed")

    async def run_job(self, job: Job) -> JobResult:
        """Run an owned job with explicit policy and return its result or typed trip.

        Pending cleanup remains owned by this controller; reset is refused until
        it settles. Reopening an existing job directory is intentionally rejected.
        """
        if self.failure is not None:
            raise EvalScramError(self.failure)
        if self._running or (self._job_task is not None and not self._job_task.done()):
            raise FabricConfigError("Eval SCRAM already owns a job or pending cleanup")
        from harbor.models.trial.error_policy import policy_for

        policy = policy_for(
            "RuntimeRequestError",
            (job.config.override_error_policy or {}).get("RuntimeRequestError"),
        )
        if (
            job.config.retry.is_retryable("RuntimeRequestError")
            or policy.should_retry
            or policy.should_grade
            or policy.has_valid_reward
        ):
            raise FabricConfigError(
                "Use configure_eval_scram before creating the Harbor job"
            )
        directory = Path(job.job_dir)
        if (
            (directory / "eval-scram.json").exists()
            or (directory / "result.json").exists()
            or any(directory.glob("*/result.json"))
        ):
            raise FabricConfigError(
                "Eval SCRAM requires a fresh job directory; inspect prior results before starting a new job"
            )
        self._job_dir = directory
        job.on_trial_started(self._admit_trial)
        job.on_agent_ended(self.observe_trial)
        job.on_trial_ended(self.observe_trial)
        self._running = True
        watcher = asyncio.create_task(self._tripped.wait())
        self._job_task = asyncio.create_task(job.run())
        try:
            await asyncio.wait(
                {self._job_task, watcher}, return_when=asyncio.FIRST_COMPLETED
            )
            if self.failure is None:
                return await self._job_task
            # The observer already cancelled once; a second cancel can abort cleanup.
            if not await self.wait_for_shutdown():
                # Observe a later failure without losing ownership of the task.
                self._job_task.add_done_callback(
                    lambda task: None if task.cancelled() else task.exception()
                )
            self._persist()
            raise EvalScramError(self.failure)
        except asyncio.CancelledError:
            if self.failure is None:
                self._job_task.cancel()
            self._job_task.add_done_callback(
                lambda task: None if task.cancelled() else task.exception()
            )
            raise
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
            self._running = False
