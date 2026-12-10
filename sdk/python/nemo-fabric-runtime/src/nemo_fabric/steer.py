# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed request and report for controlling one original invocation."""

from typing import Literal, Self
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SteerRequest(BaseModel):
    """Select the original request and bound the control operation's wait."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )
    request_id: str = Field(
        min_length=1,
        pattern=r"^[^\u0000]*[^\u0000\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000][^\u0000]*$",
    )
    timeout_seconds: float = Field(default=3.0, gt=0, le=300)
    message: str = Field(
        min_length=1,
        max_length=2048,
        pattern=r"^[\s\S]*[^\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000][\s\S]*$",
        repr=False,
    )

    @field_validator("request_id")
    @classmethod
    def _valid_id(cls, value):
        if not value.strip() or "\0" in value:
            raise ValueError("invalid request identifier")
        return value

    @field_validator("timeout_seconds", mode="before")
    @classmethod
    def _valid_timeout(cls, value):
        if isinstance(value, bool):
            raise ValueError("invalid timeout")
        return value


class SteerReport(BaseModel):
    """Outcome for the selected invocation.

    ``accepted`` confirms receipt. Hermes may discard an unconsumed correction
    when the turn ends. ``applied`` confirms observation in the turn context.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    agent_name: str = Field(min_length=1)
    runtime_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    invocation_id: str | None = Field(min_length=1)
    outcome: Literal["accepted", "applied", "rejected", "unsupported", "unknown"]
    reason_code: str | None = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")

    @model_validator(mode="after")
    def _resolved_target(self) -> Self:
        if self.outcome in ("accepted", "applied") and self.invocation_id is None:
            raise ValueError("the reported outcome requires an invocation identifier")
        return self

    @classmethod
    def from_mapping(cls, value):
        """Validate a report returned by the owning runtime."""
        return cls.model_validate(value)

    def to_mapping(self):
        """Return a detached JSON-compatible report."""
        return self.model_dump(mode="json")
