# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public exception hierarchy for the NeMo Fabric Python SDK."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .runtime import Runtime


class FabricError(RuntimeError):
    """Base class for structured SDK-level NeMo Fabric errors.

    Catch this type to handle any SDK failure while preserving machine-readable
    stage, code, retryability, and detail fields.

    Attributes:
        stage: Lifecycle stage that failed, when known.
        code: Stable machine-readable error code, when available.
        retryable: Whether retrying may succeed without changing the request.
        details: Detached structured error details.
    """

    def __init__(
        self,
        message: str,
        *,
        stage: str | None = None,
        code: str | None = None,
        retryable: bool = False,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        """Initialize a structured NeMo Fabric exception.

        Args:
            message: Human-readable failure description.
            stage: Optional lifecycle stage that failed.
            code: Optional stable machine-readable error code.
            retryable: Whether callers may safely retry unchanged input.
            details: Optional structured diagnostic context. The exception
                stores a deep copy.
        """

        super().__init__(message)
        self.stage = stage
        self.code = code
        self.retryable = retryable
        self.details = deepcopy(dict(details or {}))
        self._cleanup_runtime: Runtime | None = None

    @property
    def cleanup_runtime(self) -> Runtime | None:
        """Owned runtime for a failed lifecycle cleanup retry, or ``None``.

        This in-memory capability is excluded from error text and structured details.
        """
        return self._cleanup_runtime


class FabricConfigError(FabricError):
    """Invalid SDK input, request shape, factory, or resolved config."""


class FabricRuntimeError(FabricError):
    """Failure while starting, invoking, stopping, or otherwise driving a runtime."""


def _runtime_error(error: Exception, *, stage: str) -> FabricRuntimeError:
    """Preserve native deadline identity and adapter codes without parsing text."""
    if isinstance(error, FabricRuntimeError):
        return error
    code = (
        "timeout" if isinstance(error, TimeoutError) else getattr(error, "code", None)
    )
    retryable = getattr(error, "retryable", False)
    details = getattr(error, "details", None)
    failure = FabricRuntimeError(
        str(error),
        stage=stage,
        code=code if isinstance(code, str) else None,
        retryable=retryable if isinstance(retryable, bool) else False,
        details=details if isinstance(details, Mapping) else None,
    )
    cleanup = getattr(error, "_fabric_cleanup_runtime_handle", None)
    if cleanup is not None:
        failure._fabric_cleanup_runtime_handle = cleanup
    return failure


class FabricStateError(FabricRuntimeError):
    """Operation rejected because a local runtime is in the wrong state."""


class FabricCapabilityError(FabricRuntimeError):
    """Operation rejected by resolved runtime capabilities or implementation status."""


class FabricNativeUnavailableError(FabricRuntimeError):
    """SDK call requires the PyO3 extension, but it is not installed or importable."""


class ResourceObservationUnavailableError(FabricRuntimeError):
    """Runtime resources cannot be read now.

    The runtime stopped, is stopping, its adapter host process exited, a live
    process in its tree or the process table cannot be read, or the process
    tree kept changing during the read.
    """


class ResourceObservationUnsupportedError(FabricRuntimeError):
    """Runtime resources have no reader.

    The runtime's adapter kind, environment provider, or operating system has
    no resource reader.
    """
