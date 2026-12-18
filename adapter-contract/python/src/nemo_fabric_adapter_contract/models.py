# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free dataclasses for the southbound NeMo Fabric adapter contract."""

from __future__ import annotations

import math
import re
from datetime import datetime
from collections.abc import Mapping
from dataclasses import MISSING
from dataclasses import dataclass
from dataclasses import field
from enum import StrEnum
from pathlib import Path
from typing import Any
from typing import Literal
from typing import Self

from nemo_fabric_evidence.models import ContractModel

from nemo_fabric_adapter_contract.codec import ContractValidationError
from nemo_fabric_adapter_contract.codec import JsonValue
from nemo_fabric_adapter_contract.codec import json_mapping


def _optional(default: Any = None):
    return field(default=default, metadata={"omit_none": True})


def _empty_dict():
    return field(default_factory=dict, metadata={"omit_empty": True})


def _json_dict():
    return field(default_factory=dict, metadata={"json": True, "omit_empty": True})


def _empty_list():
    return field(default_factory=list, metadata={"omit_empty": True})


def _default(value: Any):
    return field(default=value, metadata={"omit_default": value})


def _json_value_field(*, default: Any = MISSING, omit_empty: bool = False):
    metadata = {"json": True}
    if omit_empty:
        metadata["omit_empty"] = True
    if default is MISSING:
        return field(metadata=metadata)
    return field(default=default, metadata=metadata)


def _nonblank(value: str, field_name: str) -> None:
    if not value.strip():
        raise ContractValidationError("must be a non-empty string", path=(field_name,))


def _bounded_int(value: int | None, field_name: str, maximum: int) -> None:
    if value is not None and not 0 <= value <= maximum:
        raise ContractValidationError(
            f"must be between 0 and {maximum}",
            path=(field_name,),
        )


CheckLevel = Literal["live", "active", "ready"]
CheckReason = Literal[
    "server_stopping",
    "capabilities_unverified",
    "runtime_busy",
    "cleanup_unconfirmed",
    "runtime_unavailable",
    "service_unavailable",
    "agent_exited",
    "session_closed",
    "endpoint_unavailable",
    "health_failed",
    "probe_timeout",
    "probe_error",
    "observation_changed",
    "unsupported_adapter",
    "unsupported_level",
    "unsupported_scope",
]


@dataclass(slots=True, kw_only=True)
class AdapterCheckRequest(ContractModel):
    """Request for one native adapter health probe."""

    runtime_id: str
    level: CheckLevel
    timeout_seconds: float

    def _validate(self) -> None:
        _nonblank(self.runtime_id, "runtime_id")
        if "\x00" in self.runtime_id:
            raise ContractValidationError("must not contain NUL", path=("runtime_id",))
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ContractValidationError(
                "must be positive and finite", path=("timeout_seconds",)
            )


@dataclass(slots=True, kw_only=True)
class AdapterCheckResult(ContractModel):
    """Result of one adapter health probe; null fields are required."""

    outcome: Literal["passed", "failed", "unknown", "unsupported"]
    reason_code: CheckReason | None
    activity: Literal["idle", "busy", "stopping", "stopped", "unknown"]
    source: Literal[
        "fabric.runtime_server",
        "fabric.runtime_server.transport",
        "fabric.adapter",
        "fabric.adapter.liveness",
        "fabric.adapter.interface",
        "fabric.adapter.readiness",
    ]
    observed_at: str | None

    def _validate(self) -> None:
        if (self.outcome == "passed") != (self.reason_code is None):
            raise ContractValidationError(
                "inconsistent health outcome", path=("reason_code",)
            )
        if self.outcome == "passed" and self.observed_at is None:
            raise ContractValidationError(
                "passing requires fresh evidence", path=("observed_at",)
            )
        if self.observed_at is not None:
            try:
                if not re.fullmatch(
                    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|\+00:00)",
                    self.observed_at,
                ):
                    raise ValueError()
                datetime.fromisoformat(self.observed_at)
            except ValueError:
                raise ContractValidationError(
                    "must be a UTC timestamp", path=("observed_at",)
                ) from None


@dataclass(slots=True, kw_only=True)
class AgentContractBlock(ContractModel):
    """Base for explicitly extensible adapter-owned contract blocks."""

    extensions: dict[str, JsonValue] = _json_dict()

    def set_extensions(self, value: Mapping[str, Any]) -> Self:
        """Replace this block's adapter-owned extensions and return the block."""

        if not isinstance(value, Mapping):
            raise ContractValidationError("extensions must be an object")
        self.extensions = json_mapping(value, path=("extensions",))
        return self


AgentConfigBlock = AgentContractBlock


@dataclass(slots=True, kw_only=True)
class AgentHarnessConfig(AgentContractBlock):
    """Adapter-owned target settings projected from the selected harness."""

    settings: dict[str, JsonValue] = _json_dict()


@dataclass(slots=True, kw_only=True)
class AgentModelConfig(AgentContractBlock):
    """Configuration for one named model role."""

    provider: str
    model: str
    api_key_env: str | None = _optional()
    temperature: float | None = _optional()
    top_p: float | None = _optional()
    max_tokens: int | None = _optional()
    base_url: str | None = _optional()
    settings: dict[str, JsonValue] = _json_dict()

    def _validate(self) -> None:
        if (
            not self.provider.strip()
            or self.provider != self.provider.strip()
            or self.provider != self.provider.lower()
        ):
            raise ContractValidationError(
                "must be a non-empty lowercase identifier",
                path=("provider",),
            )
        _nonblank(self.model, "model")
        if self.api_key_env is not None:
            _nonblank(self.api_key_env, "api_key_env")
        if self.top_p is not None and not 0 <= self.top_p <= 1:
            raise ContractValidationError(
                "must be between zero and one",
                path=("top_p",),
            )
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ContractValidationError(
                "must be greater than zero",
                path=("max_tokens",),
            )
        _bounded_int(self.max_tokens, "max_tokens", (1 << 64) - 1)
        if self.base_url is not None:
            _nonblank(self.base_url, "base_url")


@dataclass(slots=True, kw_only=True)
class AgentInstructionConfig(AgentContractBlock):
    """One normalized instruction value."""

    content: str
    mode: Literal["replace", "append"] = "replace"

    def _validate(self) -> None:
        _nonblank(self.content, "content")


@dataclass(slots=True, kw_only=True)
class AgentInstructionsConfig(AgentContractBlock):
    """Normalized instructions applied by the adapter target."""

    system: AgentInstructionConfig | None = _optional()


@dataclass(slots=True, kw_only=True)
class AgentRuntimeConfig(AgentContractBlock):
    """Runtime behavior applied by the adapter target."""

    max_turns: int | None = _optional()

    def _validate(self) -> None:
        if self.max_turns is not None and not 1 <= self.max_turns <= (1 << 32) - 1:
            raise ContractValidationError(
                f"must be between 1 and {(1 << 32) - 1}",
                path=("max_turns",),
            )


SkillDuplicatePolicy = Literal["reject", "last_wins", "first_wins"]
"""How an adapter resolves two ``skills.directories`` skills that share a name."""


@dataclass(slots=True, kw_only=True)
class SkillDirectory(ContractModel):
    """One ``skills.directories`` entry: a single skill or a folder of skills.

    Exactly one of ``skill`` and ``folder`` is set. NeMo Fabric core resolves
    the path against the config base directory before it reaches the adapter.
    """

    skill: str | Path | None = _optional()
    """A folder that holds one skill's ``SKILL.md``."""
    folder: str | Path | None = _optional()
    """A folder whose skills are discovered by the adapter."""

    @property
    def kind(self) -> Literal["skill", "folder"] | None:
        """Return which entry key is set, or ``None`` when neither is."""

        if self.skill is not None:
            return "skill"
        if self.folder is not None:
            return "folder"
        return None

    @property
    def path(self) -> str | Path:
        """Return the entry's configured path."""

        value = self.skill if self.skill is not None else self.folder
        assert value is not None
        return value

    def _validate(self) -> None:
        # A key set to None is absent, as it is on the wire.
        if (self.skill is None) == (self.folder is None):
            raise ContractValidationError("must set exactly one of skill or folder")
        if _is_empty_path(self.path):
            raise ContractValidationError("must be a non-empty path", path=(self.kind,))


def _is_empty_path(value: str | Path) -> bool:
    """Return whether a skill entry path is blank.

    ``Path("")`` reads as ``"."``, so a ``Path`` that is exactly ``"."`` counts
    as empty; pass the string ``"."`` for the current folder.
    """

    if isinstance(value, Path):
        return not str(value).strip() or str(value) == "."
    return not value.strip()


@dataclass(slots=True, kw_only=True)
class BundledSkills(ContractModel):
    """Selection of the skills shipped with the harness.

    ``include`` and ``exclude`` are mutually exclusive; ``None`` and ``[]``
    differ. ``enabled=False`` selects no bundled skills and takes no list.
    """

    enabled: bool = True
    include: list[str] | None = _optional()
    exclude: list[str] | None = _optional()

    def _validate(self) -> None:
        for name in ("include", "exclude"):
            values = getattr(self, name)
            if values is not None and any(not item.strip() for item in values):
                raise ContractValidationError(
                    "bundled skill names must not be empty", path=(name,)
                )
        if self.include is not None and self.exclude is not None:
            raise ContractValidationError(
                "include and exclude cannot both be set", path=("exclude",)
            )
        if not self.enabled and (self.include is not None or self.exclude is not None):
            raise ContractValidationError(
                "enabled=false cannot be combined with include or exclude",
                path=("enabled",),
            )


@dataclass(slots=True, kw_only=True)
class AgentSkillConfig(AgentContractBlock):
    """Skills made available to the adapter target.

    ``paths`` is the legacy, validation-free list. ``directories``,
    ``bundled``, and ``duplicates`` reach an adapter only when its descriptor
    advertises support for them.
    """

    paths: list[str | Path] = _empty_list()
    directories: list[SkillDirectory] | None = _optional()
    bundled: BundledSkills | None = _optional()
    duplicates: SkillDuplicatePolicy | None = _optional()

    def _validate(self) -> None:
        if self.directories is not None and self.paths:
            raise ContractValidationError(
                "directories may be set only when paths is empty",
                path=("directories",),
            )
        if self.duplicates is not None and self.directories is None:
            raise ContractValidationError(
                "duplicates requires directories", path=("duplicates",)
            )


def _validate_tool_names(value: list[str] | None, field_name: str, label: str) -> None:
    if value is not None and any(not tool.strip() for tool in value):
        raise ContractValidationError(
            f"{label} names must not be empty",
            path=(field_name,),
        )


class OAuthTokenEndpointAuthMethod(StrEnum):
    """OAuth client authentication method used at the token endpoint."""

    NONE = "none"
    CLIENT_SECRET_POST = "client_secret_post"
    CLIENT_SECRET_BASIC = "client_secret_basic"


@dataclass(slots=True, kw_only=True)
class McpOAuth2Config(ContractModel):
    """OAuth 2.0 authorization-code authentication for an MCP server."""

    type: Literal["oauth2"]
    client_id: str | None = _optional()
    client_secret_env: str | None = _optional()
    scopes: list[str] = _empty_list()
    redirect_uri: str | None = _optional()
    enable_dynamic_registration: bool = _default(True)
    client_name: str | None = _optional()
    token_endpoint_auth_method: OAuthTokenEndpointAuthMethod | None = _optional()
    authorization_timeout_seconds: int = _default(300)

    @property
    def scope(self) -> str | None:
        """Return scopes in the space-delimited form expected by OAuth clients."""

        value = " ".join(self.scopes)
        return value or None

    def _validate(self) -> None:
        for name in ("client_id", "client_secret_env", "redirect_uri", "client_name"):
            if (value := getattr(self, name)) is not None:
                _nonblank(value, name)
        _validate_tool_names(self.scopes, "scopes", "authentication scope")
        if self.client_secret_env is not None and self.client_id is None:
            raise ContractValidationError(
                "requires client_id", path=("client_secret_env",)
            )
        if not self.enable_dynamic_registration and self.client_id is None:
            raise ContractValidationError(
                "is required when dynamic registration is disabled",
                path=("client_id",),
            )
        if (
            self.token_endpoint_auth_method
            in {
                OAuthTokenEndpointAuthMethod.CLIENT_SECRET_BASIC,
                OAuthTokenEndpointAuthMethod.CLIENT_SECRET_POST,
            }
            and self.client_id is not None
            and self.client_secret_env is None
        ):
            raise ContractValidationError(
                "requires client_secret_env for a pre-registered client",
                path=("token_endpoint_auth_method",),
            )
        if (
            self.token_endpoint_auth_method is OAuthTokenEndpointAuthMethod.NONE
            and self.client_secret_env is not None
        ):
            raise ContractValidationError(
                "'none' cannot be combined with client_secret_env",
                path=("token_endpoint_auth_method",),
            )
        if not 1 <= self.authorization_timeout_seconds <= (1 << 64) - 1:
            raise ContractValidationError(
                f"must be greater than zero and less than or equal to {(1 << 64) - 1}",
                path=("authorization_timeout_seconds",),
            )


@dataclass(slots=True, kw_only=True)
class McpServiceAccountConfig(ContractModel):
    """OAuth 2.0 client-credentials authentication for an MCP server."""

    type: Literal["service_account"]
    client_id: str
    client_secret_env: str
    token_url: str
    scopes: list[str] = _empty_list()
    token_endpoint_auth_method: OAuthTokenEndpointAuthMethod | None = _optional()
    token_cache_buffer_seconds: int = _default(300)

    def _validate(self) -> None:
        for name in ("client_id", "client_secret_env", "token_url"):
            _nonblank(getattr(self, name), name)
        _validate_tool_names(self.scopes, "scopes", "authentication scope")
        if self.token_endpoint_auth_method is OAuthTokenEndpointAuthMethod.NONE:
            raise ContractValidationError(
                "service_account requires client_secret_basic or client_secret_post",
                path=("token_endpoint_auth_method",),
            )
        _bounded_int(
            self.token_cache_buffer_seconds,
            "token_cache_buffer_seconds",
            (1 << 64) - 1,
        )


McpAuthenticationConfig = McpOAuth2Config | McpServiceAccountConfig


@dataclass(slots=True, kw_only=True)
class AgentMcpServerConfig(AgentContractBlock):
    """One MCP server routed to the adapter target."""

    transport: str
    url: str
    args: list[str] = _empty_list()
    env: dict[str, str] = _empty_dict()
    authentication: McpAuthenticationConfig | None = _optional()
    custom_headers: dict[str, str] = _empty_dict()
    allowed_tools: list[str] | None = _optional()
    blocked_tools: list[str] = _empty_list()

    def _validate(self) -> None:
        _nonblank(self.transport, "transport")
        _nonblank(self.url, "url")
        if self.transport != "stdio" and self.env:
            raise ContractValidationError(
                "env is only valid for stdio transport", path=("env",)
            )
        _validate_tool_names(self.allowed_tools, "allowed_tools", "MCP tool")
        _validate_tool_names(self.blocked_tools, "blocked_tools", "MCP tool")
        if self.allowed_tools is not None:
            overlap = set(self.allowed_tools).intersection(self.blocked_tools)
            if overlap:
                name = sorted(overlap)[0]
                raise ContractValidationError(
                    f"MCP tool {name!r} cannot be both allowed and blocked"
                )


@dataclass(slots=True, kw_only=True)
class AgentMcpConfig(AgentContractBlock):
    """Named MCP servers routed to the adapter target."""

    servers: dict[str, AgentMcpServerConfig] = _empty_dict()


@dataclass(slots=True, kw_only=True)
class AgentToolDefinition(AgentContractBlock):
    """One named tool or tool-group definition resolved by the adapter."""

    kind: str
    ref: str
    settings: dict[str, JsonValue] = _json_dict()

    def _validate(self) -> None:
        _nonblank(self.kind, "kind")
        _nonblank(self.ref, "ref")


GuardVerdict = Literal["allow", "block", "trip"]


@dataclass(slots=True, kw_only=True)
class GuardQuestion(ContractModel):
    """Trusted boolean assessment instruction."""

    type: Literal["bool"]
    instructions: str

    def _validate(self) -> None:
        _nonblank(self.instructions, "instructions")


@dataclass(slots=True, kw_only=True)
class GuardRule(ContractModel):
    """First matching probability threshold selects the verdict."""

    question: str
    min_probability: float
    verdict: GuardVerdict

    def _validate(self) -> None:
        if (
            not math.isfinite(self.min_probability)
            or not 0 <= self.min_probability <= 1
        ):
            raise ContractValidationError("min_probability must be finite and in [0,1]")


@dataclass(slots=True, kw_only=True)
class GuardPolicy(ContractModel):
    """Compiled policy; all questions are validated before selecting a rule."""

    schema_version: Literal["fabric.tool_guard_policy/v1alpha1"]
    questions: dict[str, GuardQuestion]
    rules: list[GuardRule]
    default: GuardVerdict

    def _validate(self) -> None:
        if not 1 <= len(self.questions) <= 64 or len(self.rules) > 128:
            raise ContractValidationError(
                "policy requires 1..64 questions and at most 128 rules"
            )
        if any(
            not re.fullmatch(r"[A-Za-z0-9_]{1,64}", name) for name in self.questions
        ):
            raise ContractValidationError("invalid guard question name")
        if any(rule.question not in self.questions for rule in self.rules):
            raise ContractValidationError("rule references an unknown question")


@dataclass(slots=True, kw_only=True)
class AgentToolGuardConfig(ContractModel):
    """Portable guard configuration; no caller filesystem paths or credentials."""

    contract_version: Literal["fabric.tool_guard/v1alpha1"]
    model: str
    protocol: Literal["systemone"]
    verdicts: list[GuardVerdict]
    context: dict[str, JsonValue] = _json_value_field()
    required_coverage: Literal["all_exposed_tools"]
    timeout_seconds: float
    on_error: Literal["block", "trip"]
    policy: GuardPolicy
    policy_digest: str

    def _validate(self) -> None:
        _nonblank(self.model, "model")
        if (
            not math.isfinite(self.timeout_seconds)
            or not 0 < self.timeout_seconds <= 30
        ):
            raise ContractValidationError("guard timeout must be finite and in (0,30]")
        if not self.verdicts or len(set(self.verdicts)) != len(self.verdicts):
            raise ContractValidationError("guard verdicts must be nonempty and unique")
        if any(
            v not in self.verdicts
            for v in [
                self.on_error,
                self.policy.default,
                *(r.verdict for r in self.policy.rules),
            ]
        ):
            raise ContractValidationError(
                "guard policy requires an unrequested verdict"
            )
        if not re.fullmatch(r"[a-f0-9]{64}", self.policy_digest):
            raise ContractValidationError("invalid guard policy digest")


@dataclass(slots=True, kw_only=True)
class AgentToolsConfig(AgentContractBlock):
    """Named tool definitions and effective target-level tool policy."""

    definitions: dict[str, AgentToolDefinition] = _empty_dict()
    enabled: list[str] | None = _optional()
    blocked: list[str] = _empty_list()
    guard: AgentToolGuardConfig | None = _optional()

    def _validate(self) -> None:
        _validate_tool_names(self.enabled, "enabled", "tool")
        _validate_tool_names(self.blocked, "blocked", "tool")
        if self.enabled is not None:
            overlap = set(self.enabled).intersection(self.blocked)
            if overlap:
                name = sorted(overlap)[0]
                raise ContractValidationError(
                    f"tool {name!r} cannot be both enabled and blocked"
                )


@dataclass(slots=True, kw_only=True)
class AgentWorkflowEntrypointConfig(AgentContractBlock):
    """Adapter-declared resolution semantics for one custom agent or workflow."""

    kind: str
    ref: str

    def _validate(self) -> None:
        _nonblank(self.kind, "kind")
        _nonblank(self.ref, "ref")


@dataclass(slots=True, kw_only=True)
class AgentWorkflowConfig(AgentContractBlock):
    """Custom agent or workflow selection and construction settings."""

    entrypoint: AgentWorkflowEntrypointConfig
    settings: dict[str, JsonValue] = _json_dict()


@dataclass(slots=True, kw_only=True)
class AgentConfig(AgentContractBlock):
    """Configuration projected southbound to one adapter target."""

    harness: AgentHarnessConfig | None = _optional()
    models: dict[str, AgentModelConfig] = _empty_dict()
    instructions: AgentInstructionsConfig | None = _optional()
    runtime: AgentRuntimeConfig | None = _optional()
    skills: AgentSkillConfig | None = _optional()
    mcp: AgentMcpConfig | None = _optional()
    tools: AgentToolsConfig | None = _optional()
    workflow: AgentWorkflowConfig | None = _optional()


@dataclass(slots=True, kw_only=True)
class AgentRunRequest(AgentContractBlock):
    """Southbound invocation request passed to an adapter target."""

    input: JsonValue = _json_value_field()
    acknowledge_recovery: bool = _default(False)
    relay_session_root: str | None = _optional()
    context: dict[str, JsonValue] = _json_dict()


class AgentRunStatus(StrEnum):
    """Completion status reported by an adapter target."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(slots=True, kw_only=True)
class AgentRunError(AgentContractBlock):
    """Error reported by an adapter target."""

    code: str
    message: str
    retryable: bool = False

    def _validate(self) -> None:
        _nonblank(self.code, "code")
        _nonblank(self.message, "message")


def _validate_artifact_path(value: str | Path) -> None:
    raw = str(value)
    path = Path(raw)
    components = raw.replace("\\", "/").split("/")
    windows_drive_path = len(raw) >= 2 and raw[0].isalpha() and raw[1] == ":"
    if (
        not raw.strip()
        or path.is_absolute()
        or raw.startswith(("/", "\\"))
        or windows_drive_path
        or ".." in components
    ):
        raise ContractValidationError(
            "artifact path must be nonblank, relative, and contain no parent traversal",
            path=("path",),
        )


@dataclass(slots=True, kw_only=True)
class AgentArtifact(AgentContractBlock):
    """One artifact produced by an adapter target."""

    name: str
    kind: str
    path: str | Path
    media_type: str | None = _optional()

    def _validate(self) -> None:
        _nonblank(self.name, "name")
        _nonblank(self.kind, "kind")
        _validate_artifact_path(self.path)
        if self.media_type is not None:
            _nonblank(self.media_type, "media_type")


@dataclass(slots=True, kw_only=True)
class AgentUsage(AgentContractBlock):
    """Normalized model usage reported by an adapter target."""

    input_tokens: int | None = _optional()
    cached_input_tokens: int | None = _optional()
    input_tokens_include_cache: bool | None = _optional()
    output_tokens: int | None = _optional()
    total_tokens: int | None = _optional()
    cost_usd: float | None = _optional()

    def _validate(self) -> None:
        _bounded_int(self.input_tokens, "input_tokens", (1 << 64) - 1)
        _bounded_int(self.cached_input_tokens, "cached_input_tokens", (1 << 64) - 1)
        _bounded_int(self.output_tokens, "output_tokens", (1 << 64) - 1)
        _bounded_int(self.total_tokens, "total_tokens", (1 << 64) - 1)
        if self.cost_usd is not None and self.cost_usd < 0:
            raise ContractValidationError(
                "must be greater than or equal to 0", path=("cost_usd",)
            )


@dataclass(slots=True, kw_only=True)
class AgentRunResult(AgentContractBlock):
    """Southbound terminal result returned by an adapter target."""

    status: AgentRunStatus
    session_id: str | None = field(
        default=None, repr=False, metadata={"omit_none": True}
    )
    output: JsonValue = _json_value_field()
    error: AgentRunError | None = _optional()
    usage: AgentUsage | None = _optional()
    artifacts: list[AgentArtifact] = _empty_list()

    def _validate(self) -> None:
        if self.status is AgentRunStatus.FAILED and self.error is None:
            raise ContractValidationError("failed result requires an error")
        if self.status is AgentRunStatus.SUCCEEDED and self.error is not None:
            raise ContractValidationError("succeeded result must not include an error")


class ControlLocation(StrEnum):
    """Where Fabric control code runs relative to the task environment."""

    EXTERNAL_CONTROL = "external_control"
    IN_ENV_CONTROL = "in_env_control"


class EnvironmentOwnership(StrEnum):
    """Whether Fabric owns the underlying environment resource."""

    CALLER_OWNED = "caller_owned"
    FABRIC_OWNED = "fabric_owned"


@dataclass(slots=True, kw_only=True)
class EnvironmentHandle(ContractModel):
    """Resolved execution environment visible to an adapter target."""

    environment_id: str
    provider: str
    control_location: ControlLocation
    workspace: str | Path | None = _optional()
    artifacts: str | Path | None = _optional()
    env: dict[str, str] = _empty_dict()
    ownership: EnvironmentOwnership
    connection: dict[str, JsonValue] = _json_dict()
    metadata: dict[str, JsonValue] = _json_dict()

    def _validate(self) -> None:
        _nonblank(self.environment_id, "environment_id")
        _nonblank(self.provider, "provider")


@dataclass(slots=True, kw_only=True)
class ArtifactRef(ContractModel):
    """Reference to one artifact visible through RuntimeContext."""

    name: str
    kind: str
    path: str | Path
    media_type: str | None = _optional()
    metadata: dict[str, JsonValue] = _json_dict()

    def _validate(self) -> None:
        _nonblank(self.name, "name")
        _nonblank(self.kind, "kind")
        if self.media_type is not None:
            _nonblank(self.media_type, "media_type")


@dataclass(slots=True, kw_only=True)
class ArtifactManifest(ContractModel):
    """Artifacts visible to an adapter at invocation start."""

    root: str | Path | None = _optional()
    artifacts: list[ArtifactRef] = _empty_list()


@dataclass(slots=True, kw_only=True)
class RuntimeTelemetryContext(ContractModel):
    """Telemetry configuration generated for one adapter invocation."""

    relay_enabled: bool
    config_path: str | Path | None = _optional()
    env: dict[str, str] = _empty_dict()
    metadata: dict[str, JsonValue] = _json_dict()


@dataclass(slots=True, kw_only=True)
class SessionRef(ContractModel):
    """Opaque adapter-issued identity within caller-supplied retained storage."""

    schema_version: str
    adapter_id: str
    session_id: str = field(repr=False)

    def _validate(self) -> None:
        if self.schema_version != "fabric.session_ref/v1alpha1":
            raise ContractValidationError("unsupported session reference schema")
        _nonblank(self.adapter_id, "adapter_id")
        _nonblank(self.session_id, "session_id")


@dataclass(slots=True, kw_only=True)
class RuntimeContext(ContractModel):
    """Fabric-generated context for one adapter invocation."""

    runtime_id: str
    invocation_id: str
    request_id: str
    environment: EnvironmentHandle
    artifacts: ArtifactManifest
    telemetry: RuntimeTelemetryContext | None = _optional()
    deadline_millis: int | None = _optional()
    state_dir: str | Path | None = _optional()
    session_ref: SessionRef | None = _optional()

    def _validate(self) -> None:
        _nonblank(self.runtime_id, "runtime_id")
        _nonblank(self.invocation_id, "invocation_id")
        _nonblank(self.request_id, "request_id")
        if self.deadline_millis is not None:
            _bounded_int(self.deadline_millis, "deadline_millis", (1 << 64) - 1)
