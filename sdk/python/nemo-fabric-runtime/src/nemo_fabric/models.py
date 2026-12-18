# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pydantic SDK models for NVIDIA NeMo Fabric configuration and requests.

The Rust core remains the source of truth for persisted schema snapshots. These
models provide the Python SDK's typed authoring surface and intentionally keep
extension fields so consumers can carry adapter- or application-owned data
without waiting for a schema release.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated
from typing import Any
from typing import Literal
from typing import Self

from nemo_fabric_evidence.evidence import ExecutionEvidence

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import SerializerFunctionWrapHandler
from pydantic import field_validator
from pydantic import model_serializer
from pydantic import model_validator

from nemo_fabric.types import SkillDuplicatePolicy


_LEGACY_FLAT_OTEL_FIELDS = frozenset(
    {
        "attribute_mappings",
        "capture_content",
        "endpoint",
        "header_env",
        "headers",
        "instrumentation_scope",
        "mark_exclude_names",
        "mark_projection",
        "resource_attributes",
        "semantic_selector",
        "service_name",
        "service_namespace",
        "service_version",
        "timeout_millis",
        "transport",
    }
)


def _json_value(value: Any, name: str) -> Any:
    """Validate and detach a JSON-compatible value."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must contain only finite JSON numbers")
        return value
    if isinstance(value, list):
        return [_json_value(item, name) for item in value]
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{name} JSON object keys must be strings")
            result[key] = _json_value(item, name)
        return result
    raise ValueError(f"{name} must be JSON-compatible")


class FabricBaseModel(BaseModel):
    """Base class for SDK-facing Pydantic models."""

    model_config = ConfigDict(
        extra="allow",
        validate_assignment=True,
        populate_by_name=True,
        use_enum_values=True,
        allow_inf_nan=False,
    )

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> Self:
        """Validate a mapping using this Pydantic model."""

        return cls.model_validate(value)

    @property
    def extra_fields(self) -> dict[str, Any]:
        """Return fields preserved by the extension point for this model."""

        return dict(self.model_extra or {})

    def to_mapping(self) -> dict[str, Any]:
        """Return a detached JSON-compatible mapping for Rust/core calls."""

        data = self.model_dump(mode="json", exclude_none=True)
        return {key: item for key, item in data.items() if item not in ({}, [])}


class MetadataConfig(FabricBaseModel):
    """Human-readable agent identity."""

    name: str = Field(min_length=1)
    description: str | None = None


class HarnessConfig(FabricBaseModel):
    """Harness adapter selection plus adapter-owned settings."""

    adapter_id: str = Field(min_length=1)
    resolution: (
        Literal[
            "preinstalled",
            "image_provided",
            "pip_uv",
            "npm",
            "source",
            "service",
            "native_plugin",
        ]
        | None
    ) = None
    settings: dict[str, Any] = Field(
        default_factory=dict,
        exclude_if=lambda value: not value,
    )


class WorkflowConfig(FabricBaseModel):
    """Registered workflow target and immutable construction settings."""

    target_id: str = Field(min_length=1, pattern=r"\S")
    settings: dict[str, Any] = Field(default_factory=dict)

    @field_validator("target_id")
    @classmethod
    def _validate_target_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("workflow target_id must be a non-empty string")
        return value

    @model_serializer(mode="wrap")
    def _serialize_workflow(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        data = handler(self)
        if not self.settings:
            data.pop("settings", None)
        return data


class DiscoveryConfig(FabricBaseModel):
    """Explicit local descriptor discovery paths."""

    local_paths: list[str | Path] = Field(default_factory=list)

    @field_validator("local_paths")
    @classmethod
    def _validate_local_paths(cls, value: list[str | Path]) -> list[str | Path]:
        if any(not str(path).strip() for path in value):
            raise ValueError("discovery local paths must not be empty")
        return value


class InstructionConfig(FabricBaseModel):
    """One portable instruction value."""

    content: str = Field(min_length=1, pattern=r"\S")
    mode: Literal["replace", "append"] = "replace"

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("instruction content must be a non-empty string")
        return value


class InstructionsConfig(FabricBaseModel):
    """Harness-neutral agent instructions."""

    system: InstructionConfig | None = None


class ResponseLimits(FabricBaseModel):
    """Inclusive byte and file budgets, enforced by the SDK in every environment."""

    model_config = ConfigDict(extra="forbid")

    max_response_bytes: int = Field(
        default=4 * 1024 * 1024, strict=True, gt=0, le=(1 << 32) - 1
    )
    max_artifact_bytes: int = Field(
        default=2 * 1024 * 1024, strict=True, gt=0, le=(1 << 32) - 1
    )
    max_artifact_files: int = Field(default=16, strict=True, gt=0, le=(1 << 32) - 1)
    max_artifact_file_bytes: int = Field(
        default=1024 * 1024, strict=True, gt=0, le=(1 << 32) - 1
    )


class RuntimeConfig(FabricBaseModel):
    """Invocation runtime contract."""

    input_schema: str | None = None
    output_schema: str | None = None
    artifacts: str | Path | None = None
    timeout_seconds: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
    )
    max_turns: int | None = Field(default=None, gt=0, le=(1 << 32) - 1)
    response_limits: ResponseLimits | None = None


class EnvironmentConfig(FabricBaseModel):
    """Execution environment configuration supplied by the consumer.

    ``provider`` selects the environment implementation. ``workspace`` is the
    path visible to the harness, while ``artifacts`` is the provider-specific
    output location. ``settings`` configures the selected provider;
    ``connection`` describes how NeMo Fabric reaches an existing environment; and
    ``metadata`` carries consumer-owned values that NeMo Fabric does not interpret.
    ``ownership`` identifies who tears the environment down, and
    ``control_location`` identifies whether NeMo Fabric control code runs inside or
    outside it.
    """

    provider: str = Field(
        default="local",
        min_length=1,
        description="Environment provider, such as local, docker, opensandbox, or k8s.",
    )
    workspace: str | Path | None = Field(
        default=None,
        description="Workspace path visible to the harness.",
    )
    artifacts: str | Path | None = Field(
        default=None,
        description="Environment-specific artifact path.",
    )
    env: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Environment variables visible to the harness and its tools. Values are "
            "serialized into configuration and run plans; prefer api_key_env-style "
            "environment-variable-name indirection for credentials."
        ),
        json_schema_extra={"propertyNames": {"pattern": r"\S"}},
    )
    env_names: list[Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]] = Field(
        default_factory=list,
        description=(
            "Names of environment variables visible to the harness and its tools, "
            "with values read from the NeMo Fabric process environment. Only the "
            "names are serialized into configuration and run plans. Values must "
            "remain unchanged while a runtime or service is active; restart the "
            "runtime and any associated service to use changed values."
        ),
    )
    settings: dict[str, Any] = Field(
        default_factory=dict,
        description="Provider-specific configuration interpreted by the environment provider.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Consumer-owned environment metadata passed through without NeMo Fabric semantics.",
    )
    connection: dict[str, Any] = Field(
        default_factory=dict,
        description="Connection data for an existing environment, such as URL, namespace, or credential reference.",
    )
    ownership: Literal["caller_owned", "fabric_owned"] = Field(
        default="caller_owned",
        description="Whether the caller or NeMo Fabric owns environment teardown.",
    )
    control_location: Literal["external_control", "in_env_control"] = Field(
        default="in_env_control",
        description="Whether NeMo Fabric control code runs outside or inside the environment.",
    )

    @model_validator(mode="after")
    def _validate_task_paths(self) -> Self:
        if self.provider == "openshell":
            for field in ("workspace", "artifacts"):
                value = getattr(self, field)
                if value is not None and (
                    not isinstance(value, str)
                    or not value.startswith("/")
                    or "\\" in value
                    or "\0" in value
                    or ".." in value.split("/")
                ):
                    raise ValueError(
                        f"environment.{field} must be an absolute POSIX task path"
                    )
        return self

    @field_validator("env")
    @classmethod
    def _validate_env_names(cls, value: dict[str, str]) -> dict[str, str]:
        if any(not name.strip() for name in value):
            raise ValueError("environment.env variable names must not be empty")
        return value

    @model_validator(mode="after")
    def _reject_env_names_set_in_env(self) -> Self:
        for name in self.env_names:
            if name in self.env:
                raise ValueError(
                    f"environment.env_names entry `{name}` is also set in environment.env"
                )
        return self


class ModelConfig(FabricBaseModel):
    """Configuration for one model role."""

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    api_key_env: str | None = None
    temperature: float | None = None
    top_p: float | None = Field(default=None, strict=True, ge=0, le=1)
    max_tokens: int | None = Field(
        default=None,
        strict=True,
        gt=0,
        le=(1 << 64) - 1,
    )
    base_url: str | None = Field(default=None, min_length=1)
    settings: dict[str, Any] = Field(default_factory=dict)

    @field_validator("provider")
    @classmethod
    def _validate_provider(cls, value: str) -> str:
        if not value.strip() or value != value.strip() or value != value.lower():
            raise ValueError("provider must be a non-empty lowercase identifier")
        return value

    @field_validator("max_tokens", mode="before")
    @classmethod
    def _normalize_integral_max_tokens(cls, value: Any) -> Any:
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value

    @field_validator("model", "api_key_env")
    @classmethod
    def _validate_nonempty_model_fields(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("model fields must be non-empty strings")
        return value

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("base_url must be a non-empty string")
        return value


class SkillDirectory(FabricBaseModel):
    """One structured skill entry: a single skill or a folder of skills.

    Set exactly one of ``skill`` (a folder holding ``SKILL.md``) or
    ``folder`` (a folder whose skills the adapter discovers). Relative paths
    resolve against the config base directory.
    """

    model_config = ConfigDict(extra="forbid")

    skill: str | Path | None = None
    folder: str | Path | None = None

    @field_validator("skill", "folder")
    @classmethod
    def _validate_path(cls, value: str | Path | None) -> str | Path | None:
        # Path("") reads as ".", so a Path of exactly "." is empty too; pass
        # the string "." for the current folder.
        if value is not None and (
            not str(value).strip() or (isinstance(value, Path) and str(value) == ".")
        ):
            raise ValueError("skill directory paths must be non-empty")
        return value

    @model_validator(mode="after")
    def _validate_one_kind(self) -> Self:
        if (self.skill is None) == (self.folder is None):
            raise ValueError(
                "a skill directory must set exactly one of skill or folder"
            )
        return self


class BundledSkills(FabricBaseModel):
    """Selection of the skills shipped with the harness.

    ``BundledSkills()`` enables every eligible bundled skill. ``include`` loads
    only the named skills and ``exclude`` loads all but them; ``[]`` and
    ``None`` differ, and the two lists cannot be combined. ``enabled=False``
    loads no bundled skills and takes no list.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    include: list[str] | None = None
    exclude: list[str] | None = None

    @field_validator("include", "exclude")
    @classmethod
    def _validate_names(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and any(not name.strip() for name in value):
            raise ValueError("bundled skill names must be non-empty strings")
        return value

    @model_validator(mode="after")
    def _validate_selection(self) -> Self:
        if self.include is not None and self.exclude is not None:
            raise ValueError("skills.bundled cannot set both include and exclude")
        if not self.enabled and (self.include is not None or self.exclude is not None):
            raise ValueError(
                "skills.bundled with enabled=false cannot set include or exclude"
            )
        return self

    def to_mapping(self) -> dict[str, Any]:
        """Return the selection mapping without collapsing an explicit empty list."""

        data = super().to_mapping()
        for key in ("include", "exclude"):
            if getattr(self, key) == []:
                data[key] = []
        return data


class SkillConfig(FabricBaseModel):
    """Skill capability configuration.

    ``paths`` is the existing, adapter-interpreted list of skill paths.
    ``directories`` is the structured alternative and may be set only when
    ``paths`` is empty; ``directories=[]`` loads no external skills.
    ``bundled`` selects harness-shipped skills (``None`` keeps the harness
    default), and ``duplicates`` (``"reject"``, ``"last_wins"``, or
    ``"first_wins"``) sets how skills that share a name across
    ``directories`` entries resolve (``None`` keeps the harness behavior).
    """

    paths: list[str | Path] = Field(default_factory=list)
    directories: list[SkillDirectory] | None = None
    bundled: BundledSkills | None = None
    duplicates: SkillDuplicatePolicy | None = None

    @model_validator(mode="after")
    def _validate_skill_sources(self) -> Self:
        if self.directories is not None and self.paths:
            raise ValueError(
                "skills.directories may be set only when skills.paths is empty"
            )
        if self.duplicates is not None and self.directories is None:
            raise ValueError("skills.duplicates requires skills.directories")
        return self

    def to_mapping(self) -> dict[str, Any]:
        """Return the skill mapping without collapsing an explicit empty list."""

        data = super().to_mapping()
        if self.directories == []:
            data["directories"] = []
        return data

    def add_path(self, path: str | Path) -> Self:
        """Add a skill path if absent."""

        if self.directories is not None:
            raise ValueError(
                "skills.paths cannot be combined with skills.directories; "
                "add a SkillDirectory entry instead"
            )
        value = str(path)
        paths = [str(item) for item in self.paths]
        if value not in paths:
            self.paths = [*paths, value]
        return self

    def remove_path(self, path: str | Path) -> Self:
        """Remove a skill path if present."""

        value = str(path)
        self.paths = [item for item in self.paths if str(item) != value]
        return self


class McpAuthenticationConfig(FabricBaseModel):
    """MCP server authentication configuration."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["oauth2", "service_account"]
    client_id: str | None = None
    client_secret_env: str | None = None
    scopes: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    redirect_uri: str | None = None
    enable_dynamic_registration: bool = Field(
        default=True, exclude_if=lambda value: value
    )
    client_name: str | None = None
    token_endpoint_auth_method: (
        Literal["none", "client_secret_post", "client_secret_basic"] | None
    ) = None
    authorization_timeout_seconds: int = Field(
        default=300, gt=0, exclude_if=lambda value: value == 300
    )
    token_url: str | None = None
    token_cache_buffer_seconds: int = Field(
        default=300, ge=0, exclude_if=lambda value: value == 300
    )

    @field_validator(
        "client_id",
        "client_secret_env",
        "redirect_uri",
        "client_name",
        "token_url",
    )
    @classmethod
    def _validate_optional_nonblank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("authentication values must not be empty")
        return value

    @field_validator("scopes")
    @classmethod
    def _validate_scopes(cls, value: list[str]) -> list[str]:
        if any(not scope.strip() for scope in value):
            raise ValueError("authentication scopes must not be empty")
        return value

    @model_validator(mode="after")
    def _validate_authentication_type(self) -> Self:
        if self.type == "oauth2":
            service_account_fields = self.model_fields_set.intersection(
                {"token_url", "token_cache_buffer_seconds"}
            )
            if service_account_fields:
                name = sorted(service_account_fields)[0]
                raise ValueError(
                    f"{name} is only valid for service_account authentication"
                )
            if self.client_secret_env and not self.client_id:
                raise ValueError("client_secret_env requires client_id")
            if not self.client_id and not self.enable_dynamic_registration:
                raise ValueError(
                    "oauth2 authentication requires client_id when dynamic registration is disabled"
                )
            if (
                self.token_endpoint_auth_method
                in {
                    "client_secret_basic",
                    "client_secret_post",
                }
                and self.client_id is not None
                and not self.client_secret_env
            ):
                raise ValueError(
                    "token_endpoint_auth_method requires client_secret_env for a pre-registered client"
                )
            if (
                self.token_endpoint_auth_method == "none"
                and self.client_secret_env is not None
            ):
                raise ValueError(
                    "token_endpoint_auth_method 'none' cannot use client_secret_env"
                )
            return self

        oauth2_fields = self.model_fields_set.intersection(
            {
                "redirect_uri",
                "enable_dynamic_registration",
                "client_name",
                "authorization_timeout_seconds",
            }
        )
        if oauth2_fields:
            name = sorted(oauth2_fields)[0]
            raise ValueError(f"{name} is only valid for oauth2 authentication")
        missing = [
            name
            for name, value in (
                ("client_id", self.client_id),
                ("client_secret_env", self.client_secret_env),
                ("token_url", self.token_url),
            )
            if not value
        ]
        if missing:
            raise ValueError(
                "service_account authentication requires " + ", ".join(missing)
            )
        if self.token_endpoint_auth_method == "none":
            raise ValueError(
                "service_account authentication requires client_secret_basic or client_secret_post"
            )
        return self


class McpServerConfig(FabricBaseModel):
    """MCP server configuration."""

    transport: Literal["stdio", "sse", "streamable-http"]
    url: str = Field(
        min_length=1,
        description=("MCP server URL for network transports or executable for stdio."),
    )
    args: list[str] = Field(
        default_factory=list,
        exclude_if=lambda value: not value,
        description="Command-line arguments passed to an MCP stdio server process.",
    )
    env: dict[str, str] = Field(
        default_factory=dict,
        exclude_if=lambda value: not value,
        description="Environment variables passed to an MCP stdio server process.",
    )
    authentication: McpAuthenticationConfig | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    custom_headers: dict[str, str] = Field(
        default_factory=dict,
        exclude_if=lambda value: not value,
        description=(
            "HTTP headers passed to an MCP server when transport is sse or "
            "streamable-http."
        ),
    )
    exposure: Literal["harness_native", "fabric_managed"] = "harness_native"
    allowed_tools: list[str] | None = Field(
        default=None,
        description=(
            "MCP tools to expose. None exposes every discovered tool; an empty "
            "list exposes no tools."
        ),
    )
    blocked_tools: list[str] = Field(
        default_factory=list,
        description="MCP tools to block after applying the optional allowlist.",
    )

    @model_serializer(mode="wrap")
    def _serialize_tool_policy(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        data = handler(self)
        if self.allowed_tools is None:
            data.pop("allowed_tools", None)
        if not self.blocked_tools:
            data.pop("blocked_tools", None)
        return data

    @field_validator("allowed_tools", "blocked_tools")
    @classmethod
    def _validate_tool_names(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and any(not tool.strip() for tool in value):
            raise ValueError("MCP tool names must not be empty")
        return value

    @model_validator(mode="after")
    def _validate_tool_policy(self) -> Self:
        if self.transport != "stdio" and self.env:
            raise ValueError("env is only valid for stdio transport")
        if self.allowed_tools is not None:
            overlap = set(self.allowed_tools).intersection(self.blocked_tools)
            if overlap:
                name = sorted(overlap)[0]
                raise ValueError(
                    f"MCP tool {name!r} cannot be both allowed and blocked"
                )
        return self

    def to_mapping(self) -> dict[str, Any]:
        """Return the server mapping without collapsing an explicit empty allowlist."""

        data = super().to_mapping()
        if self.allowed_tools == []:
            data["allowed_tools"] = []
        return data


class McpConfig(FabricBaseModel):
    """MCP capability configuration."""

    servers: dict[str, McpServerConfig] = Field(default_factory=dict)

    def add_server(
        self,
        name: str,
        *,
        transport: str,
        url: str,
        args: Sequence[str] | None = None,
        env: Mapping[str, str] | None = None,
        authentication: McpAuthenticationConfig | None = None,
        custom_headers: Mapping[str, str] | None = None,
        exposure: Literal["harness_native", "fabric_managed"] = "harness_native",
        allowed_tools: Sequence[str] | None = None,
        blocked_tools: Sequence[str] = (),
        extra_fields: Mapping[str, Any] | None = None,
    ) -> Self:
        """Add or replace a named MCP server.

        For stdio, set ``url`` to the executable and pass each command-line
        argument as a separate ``args`` element.
        """

        extensions = dict(extra_fields or {})
        legacy_args = extensions.pop("args", ())
        legacy_env = extensions.pop("env", None)
        legacy_authentication = extensions.pop("authentication", None)
        legacy_custom_headers = extensions.pop("custom_headers", None)
        if isinstance(allowed_tools, str):
            raise TypeError("allowed_tools must be a sequence of strings, not a string")
        if isinstance(blocked_tools, str):
            raise TypeError("blocked_tools must be a sequence of strings, not a string")

        self.servers[name] = McpServerConfig(
            transport=transport,
            url=url,
            args=list(args if args is not None else legacy_args),
            env=env if env is not None else legacy_env or {},
            authentication=(
                authentication if authentication is not None else legacy_authentication
            ),
            custom_headers=(
                custom_headers
                if custom_headers is not None
                else legacy_custom_headers or {}
            ),
            exposure=exposure,
            allowed_tools=None if allowed_tools is None else list(allowed_tools),
            blocked_tools=list(blocked_tools),
            **extensions,
        )
        return self

    def remove_server(self, name: str) -> Self:
        """Remove a named MCP server if present."""

        self.servers.pop(name, None)
        return self


class RelayConfigPolicy(FabricBaseModel):
    """NVIDIA NeMo Relay config validation policy."""

    unknown_component: Literal["ignore", "warn", "error"] = "warn"
    unknown_field: Literal["ignore", "warn", "error"] = "warn"
    unsupported_value: Literal["ignore", "warn", "error"] = "error"


class RelayAtofFileSinkConfig(FabricBaseModel):
    """NeMo Relay ATOF file sink configuration."""

    type: Literal["file"] = "file"
    output_directory: str | Path | None = None
    filename: str | None = None
    mode: Literal["append", "overwrite"] = "append"


class RelayAtofStreamSinkConfig(FabricBaseModel):
    """NeMo Relay ATOF stream sink configuration."""

    type: Literal["stream"] = "stream"
    url: str
    transport: Literal["http_post", "websocket", "ndjson"] = "http_post"
    headers: dict[str, str] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    header_env: dict[str, str] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    timeout_millis: int = 3000
    field_name_policy: Literal["preserve", "replace_dots"] = "preserve"
    name: str | None = None


class RelayAtofConfig(FabricBaseModel):
    """NeMo Relay ATOF export configuration."""

    enabled: bool = False
    sinks: (
        list[
            Annotated[
                RelayAtofFileSinkConfig | RelayAtofStreamSinkConfig,
                Field(discriminator="type"),
            ]
            | dict[str, Any]
        ]
        | None
    ) = None


class RelayS3StorageConfig(FabricBaseModel):
    """NeMo Relay ATIF S3 storage configuration."""

    type: Literal["s3"] = "s3"
    bucket: str = ""
    key_prefix: str | None = None
    access_key_id: str | None = None
    secret_access_key_var: str | None = None
    session_token_var: str | None = None
    region: str | None = None
    endpoint_url: str | None = None
    allow_http: bool | None = None


class RelayHttpStorageConfig(FabricBaseModel):
    """NeMo Relay ATIF HTTP storage configuration."""

    type: Literal["http"] = "http"
    endpoint: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    header_env: dict[str, str] = Field(default_factory=dict)
    timeout_millis: int = 3000


class RelayAtifConfig(FabricBaseModel):
    """NeMo Relay ATIF export configuration."""

    enabled: bool = False
    include_observed_events: bool | None = None
    include_llm_requests: bool | None = None
    agent_name: str = "NeMo Relay"
    agent_version: str | None = None
    model_name: str | None = None
    tool_definitions: list[dict[str, Any]] | None = None
    extra: dict[str, Any] | None = None
    output_directory: str | Path | None = None
    filename_template: str = "nemo-relay-atif-{session_id}.json"
    storage: (
        list[
            Annotated[
                RelayS3StorageConfig | RelayHttpStorageConfig,
                Field(discriminator="type"),
            ]
            | dict[str, Any]
        ]
        | None
    ) = None


class RelayOpenTelemetryEndpointConfig(FabricBaseModel):
    """One typed NeMo Relay OpenTelemetry destination."""

    type: Literal["full", "gen_ai", "openinference"]
    endpoint: str = Field(min_length=1, pattern=r"\S")
    mark_projection: Literal["inherit", "event", "tool"] = "inherit"
    mark_exclude_names: list[str] = Field(default_factory=lambda: ["llm.chunk"])
    attribute_mappings: list[dict[str, str]] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    transport: Literal["http_binary", "grpc"] = "http_binary"
    headers: dict[str, str] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    header_env: dict[str, str] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    resource_attributes: dict[str, str] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    service_name: str = "unknown_service"
    service_namespace: str | None = None
    service_version: str | None = None
    instrumentation_scope: str = "opentelemetry"
    timeout_millis: int = 3000


class RelayOpenTelemetryConfig(FabricBaseModel):
    """NeMo Relay typed OpenTelemetry destination configuration."""

    enabled: bool = False
    endpoints: list[RelayOpenTelemetryEndpointConfig] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )

    @model_validator(mode="after")
    def _validate_v4_shape(self) -> Self:
        extra = self.model_extra or {}
        legacy_fields = _LEGACY_FLAT_OTEL_FIELDS.intersection(extra)
        if legacy_fields:
            fields = ", ".join(sorted(legacy_fields))
            raise ValueError(
                "NeMo Relay observability config version 4 requires exporter "
                f"fields inside opentelemetry.endpoints: {fields}"
            )
        file_sinks = extra.get("file_sinks")
        if "file_sinks" in extra and not isinstance(file_sinks, list):
            raise ValueError("NeMo Relay opentelemetry.file_sinks must be a list")
        if self.enabled and not self.endpoints and not file_sinks:
            raise ValueError(
                "enabled NeMo Relay OpenTelemetry requires at least one endpoint "
                "or file sink"
            )
        return self


class RelayObservabilityConfig(FabricBaseModel):
    """NeMo Relay observability component configuration."""

    version: Literal[4] = 4
    atof: RelayAtofConfig | dict[str, Any] | None = None
    atif: RelayAtifConfig | dict[str, Any] | None = None
    opentelemetry: RelayOpenTelemetryConfig | None = None
    policy: RelayConfigPolicy | dict[str, Any] | None = None
    enable_full_payloads: bool = False

    @field_validator("version", mode="before")
    @classmethod
    def _validate_version(cls, value: Any) -> Any:
        if not isinstance(value, int) or isinstance(value, bool) or value != 4:
            raise ValueError(
                "NeMo Fabric requires Relay observability config version 4"
            )
        return value

    @model_validator(mode="after")
    def _reject_legacy_openinference_section(self) -> Self:
        if "openinference" in (self.model_extra or {}):
            raise ValueError(
                "NeMo Relay observability config version 4 requires OpenInference "
                "as an opentelemetry endpoint"
            )
        return self


class RelayComponentConfig(FabricBaseModel):
    """Generic NeMo Relay plugin component configuration."""

    kind: str = Field(min_length=1)
    enabled: bool = True
    config: dict[str, Any] = Field(default_factory=dict)


class RelayConfig(FabricBaseModel):
    """First-class NeMo Relay integration configuration."""

    project: str | None = None
    output_dir: str | Path | None = None
    observability: RelayObservabilityConfig | None = None
    components: list[RelayComponentConfig | dict[str, Any]] = Field(
        default_factory=list
    )
    policy: RelayConfigPolicy | dict[str, Any] | None = None

    @model_validator(mode="after")
    def _validate_observability_component_versions(self) -> Self:
        for index, component in enumerate(self.components):
            if isinstance(component, RelayComponentConfig):
                kind = component.kind
                config = component.config
            else:
                kind = component.get("kind")
                config = component.get("config", {})
            if kind != "observability":
                continue
            if not isinstance(config, Mapping):
                raise ValueError(
                    "NeMo Relay observability component config must be an object "
                    f"for relay.components[{index}]"
                )
            if "version" in config:
                version = config["version"]
                if (
                    not isinstance(version, int)
                    or isinstance(version, bool)
                    or version != 4
                ):
                    raise ValueError(
                        "NeMo Fabric requires Relay observability config version 4 "
                        f"for relay.components[{index}]"
                    )
            if "openinference" in config:
                raise ValueError(
                    "NeMo Relay observability config version 4 requires OpenInference "
                    f"as an opentelemetry endpoint for relay.components[{index}]"
                )
            if "opentelemetry" not in config:
                continue
            opentelemetry = config["opentelemetry"]
            if not isinstance(opentelemetry, Mapping):
                raise ValueError(
                    "NeMo Relay opentelemetry config must be an object for "
                    f"relay.components[{index}]"
                )
            legacy_fields = sorted(_LEGACY_FLAT_OTEL_FIELDS.intersection(opentelemetry))
            if legacy_fields:
                fields = ", ".join(legacy_fields)
                raise ValueError(
                    "NeMo Relay observability config version 4 requires exporter "
                    "fields inside opentelemetry.endpoints for "
                    f"relay.components[{index}]: {fields}"
                )
            enabled = opentelemetry.get("enabled", False)
            if not isinstance(enabled, bool):
                raise ValueError(
                    "NeMo Relay opentelemetry.enabled must be a boolean for "
                    f"relay.components[{index}]"
                )
            endpoints = opentelemetry.get("endpoints")
            if "endpoints" in opentelemetry and not isinstance(endpoints, list):
                raise ValueError(
                    "NeMo Relay opentelemetry.endpoints must be a list for "
                    f"relay.components[{index}]"
                )
            file_sinks = opentelemetry.get("file_sinks")
            if "file_sinks" in opentelemetry and not isinstance(file_sinks, list):
                raise ValueError(
                    "NeMo Relay opentelemetry.file_sinks must be a list for "
                    f"relay.components[{index}]"
                )
            if enabled and not endpoints and not file_sinks:
                raise ValueError(
                    "enabled NeMo Relay OpenTelemetry requires at least one "
                    f"endpoint or file sink for relay.components[{index}]"
                )
            for endpoint_index, endpoint_config in enumerate(endpoints or []):
                if not isinstance(endpoint_config, Mapping):
                    raise ValueError(
                        "NeMo Relay OpenTelemetry endpoint must be an object for "
                        f"relay.components[{index}].config.opentelemetry."
                        f"endpoints[{endpoint_index}]"
                    )
                endpoint_type = endpoint_config.get("type")
                if not isinstance(endpoint_type, str) or endpoint_type not in {
                    "full",
                    "gen_ai",
                    "openinference",
                }:
                    raise ValueError(
                        "NeMo Relay OpenTelemetry endpoint type must be one of "
                        "'full', 'gen_ai', or 'openinference' for "
                        f"relay.components[{index}].config.opentelemetry."
                        f"endpoints[{endpoint_index}].type"
                    )
                endpoint = endpoint_config.get("endpoint")
                if not isinstance(endpoint, str) or not endpoint.strip():
                    raise ValueError(
                        "NeMo Relay OpenTelemetry endpoint must be a non-empty "
                        "string for "
                        f"relay.components[{index}].config.opentelemetry."
                        f"endpoints[{endpoint_index}].endpoint"
                    )
        return self


class TelemetryProviderConfig(FabricBaseModel):
    """Provider-specific telemetry configuration."""

    config: dict[str, Any] | None = None


class TelemetryConfig(FabricBaseModel):
    """Telemetry configuration."""

    providers: dict[
        Literal["relay", "native"], TelemetryProviderConfig | dict[str, Any]
    ] = Field(default_factory=dict)

    def enable_relay(
        self,
    ) -> Self:
        """Enable NeMo Relay telemetry for subsequently started runtimes."""

        self.providers["relay"] = TelemetryProviderConfig()
        return self

    def enable_native(self, *, config: Mapping[str, Any] | None = None) -> Self:
        """Let the selected adapter handle telemetry natively."""

        provider_config = self.providers.get("native", TelemetryProviderConfig())
        if not isinstance(provider_config, TelemetryProviderConfig):
            provider_config = TelemetryProviderConfig.model_validate(provider_config)
        if config is not None:
            provider_config.config = dict(config)
        self.providers["native"] = provider_config
        return self

    def remove_provider(self, provider: Literal["relay", "native"]) -> Self:
        """Remove a configured telemetry provider."""

        self.providers.pop(provider, None)
        return self


class ToolDefinitionConfig(FabricBaseModel):
    """One named normalized tool or tool-group definition."""

    kind: str = Field(min_length=1, pattern=r"\S")
    ref: str = Field(min_length=1, pattern=r"\S")
    settings: dict[str, Any] = Field(
        default_factory=dict,
        exclude_if=lambda value: not value,
    )

    @field_validator("kind", "ref")
    @classmethod
    def _validate_identity(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("tool definition values must be non-empty strings")
        return value


class ToolGuardConfig(FabricBaseModel):
    """Versioned pre-tool assessment; unsupported enforcement is rejected at planning."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1, pattern=r"\S")
    protocol: Literal["systemone"] = "systemone"
    policy_file: Path
    verdicts: list[Literal["allow", "block", "trip"]] = Field(min_length=1)
    context: dict[str, Any] = Field(default_factory=dict)
    required_coverage: Literal["all_exposed_tools"] = "all_exposed_tools"
    timeout_seconds: float = Field(default=3, gt=0, le=30, allow_inf_nan=False)
    on_error: Literal["block", "trip"] = "block"

    @model_validator(mode="after")
    def _validate_guard(self) -> Self:
        if len(set(self.verdicts)) != len(self.verdicts):
            raise ValueError("guard verdicts must be unique")
        if self.on_error not in self.verdicts:
            raise ValueError("on_error must be a requested verdict")
        return self


class ToolsConfig(FabricBaseModel):
    """Harness-neutral tool capability configuration."""

    guard: ToolGuardConfig | None = None

    definitions: dict[str, ToolDefinitionConfig] = Field(
        default_factory=dict,
        exclude_if=lambda value: not value,
        description="Named normalized tool and tool-group definitions.",
    )

    enabled: list[str] | None = Field(
        default=None,
        description=(
            "Adapter-native tools to expose. None preserves the harness default; "
            "an empty list exposes no tools."
        ),
    )
    blocked: list[str] = Field(
        default_factory=list,
        exclude_if=lambda value: not value,
        description="Adapter-native tool names to deny.",
    )

    @field_validator("definitions")
    @classmethod
    def _validate_definition_names(
        cls, value: dict[str, ToolDefinitionConfig]
    ) -> dict[str, ToolDefinitionConfig]:
        if any(not name.strip() for name in value):
            raise ValueError("tool definition names must not be empty")
        return value

    @field_validator("enabled", "blocked")
    @classmethod
    def _validate_tools(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and any(not tool.strip() for tool in value):
            raise ValueError("tool names must not be empty")
        return value

    @model_validator(mode="after")
    def _validate_policy(self) -> Self:
        if self.enabled is not None:
            overlap = set(self.enabled).intersection(self.blocked)
            if overlap:
                name = sorted(overlap)[0]
                raise ValueError(f"tool {name!r} cannot be both enabled and blocked")
        return self

    def to_mapping(self) -> dict[str, Any]:
        """Return the tool mapping without collapsing an explicit empty policy."""

        data = super().to_mapping()
        if self.enabled == []:
            data["enabled"] = []
        return data

    def add_definition(
        self,
        name: str,
        *,
        kind: str,
        ref: str,
        settings: Mapping[str, Any] | None = None,
        extra_fields: Mapping[str, Any] | None = None,
    ) -> Self:
        """Add or replace one named definition and return this tools config."""

        if not name.strip():
            raise ValueError("tool definition names must not be empty")
        extras = dict(extra_fields or {})
        overlap = {"kind", "ref", "settings"}.intersection(extras)
        if overlap:
            raise ValueError(
                "extra_fields duplicates known fields: " + ", ".join(sorted(overlap))
            )
        value = {
            "kind": kind,
            "ref": ref,
            "settings": dict(settings or {}),
            **extras,
        }
        self.definitions[name] = ToolDefinitionConfig.model_validate(value)
        return self

    def remove_definition(self, name: str) -> Self:
        """Remove one named definition and return this tools config."""

        self.definitions.pop(name, None)
        return self


class SystemStatsSamplingConfig(FabricBaseModel):
    """Opt-in periodic collection; bounds include both endpoint samples."""

    model_config = ConfigDict(extra="forbid")

    interval_ms: int = Field(default=1000, ge=100, le=60000, strict=True)
    max_samples: int = Field(default=10000, ge=2, le=100000, strict=True)


class SystemStatsConfig(FabricBaseModel):
    """Native invocation stats selection, independent of Relay and recording.

    All supported groups are selected by default. sampling=None collects only
    endpoints. Set FabricConfig.system_stats=None to disable invocation stats;
    the independent final resource_snapshot contract is preserved.
    """

    model_config = ConfigDict(extra="forbid")

    collect: list[
        Literal["process", "cgroup.cpu", "cgroup.memory", "cgroup.pressure"]
    ] = Field(
        default_factory=lambda: [
            "process",
            "cgroup.cpu",
            "cgroup.memory",
            "cgroup.pressure",
        ],
        min_length=1,
        json_schema_extra={"uniqueItems": True},
    )
    sampling: SystemStatsSamplingConfig | None = None

    @field_validator("collect")
    @classmethod
    def _validate_collect(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("collect must not contain duplicate groups")
        return value


class ProvenanceConfig(FabricBaseModel):
    """Default-on software collection and explicitly forwarded owner reports.

    Set enabled=False to prevent collector work in the caller and guest. Reports
    are snapshots captured by their owner at initialization, not callbacks.
    """

    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    reports: ExecutionEvidence | None = None

    @field_validator("reports", mode="before")
    @classmethod
    def _report(cls, value: Any) -> Any:
        if value is None:
            return None
        from nemo_fabric.types import ExecutionEvidence as Snapshot

        if isinstance(value, (ExecutionEvidence, Snapshot)):
            value = value.to_mapping()
        return ExecutionEvidence.receive(value, "reporter")


class FabricConfig(FabricBaseModel):
    """SDK-facing typed NeMo Fabric agent configuration.

    NeMo Fabric-owned fields apply uniformly. Adapter-translated fields are
    checked against the selected descriptor; refer to the [normalized
    configuration compatibility
    table](../../../sdk/python.mdx#normalized-configuration-compatibility).
    """

    schema_version: str = "fabric.agent/v1alpha1"
    metadata: MetadataConfig
    harness: HarnessConfig | None = None
    workflow: WorkflowConfig | None = None
    discovery: DiscoveryConfig | None = None
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    environment: EnvironmentConfig | None = None
    models: dict[str, ModelConfig] = Field(default_factory=dict)
    instructions: InstructionsConfig | None = None
    mcp: McpConfig | None = None
    skills: SkillConfig | None = None
    provenance: ProvenanceConfig = Field(default_factory=ProvenanceConfig)
    system_stats: SystemStatsConfig | None = Field(default_factory=SystemStatsConfig)
    telemetry: TelemetryConfig | None = None
    relay: RelayConfig | None = None
    tools: ToolsConfig | None = None

    @model_serializer(mode="wrap")
    def _serialize_stats_switch(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        data = handler(self)
        # Null disables collection; dropping it would restore the default on
        # the other side of an SDK, plan, or task-runner boundary.
        if self.system_stats is None:
            data["system_stats"] = None
        return data

    @model_validator(mode="after")
    def _validate_selector(self) -> Self:
        if self.harness is None and self.workflow is None:
            raise ValueError(
                "at least one of harness.adapter_id or workflow.target_id is required"
            )
        return self

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> Self:
        """Validate the public agent config mapping shape."""

        return cls.model_validate(value)

    def to_mapping(self) -> dict[str, Any]:
        """Return a detached mapping matching the Rust ``FabricConfig`` schema."""

        data = super().to_mapping()
        data.setdefault("schema_version", "fabric.agent/v1alpha1")
        data.setdefault("runtime", {})
        return data

    def add_mcp_server(
        self,
        name: str,
        *,
        transport: str,
        url: str,
        args: Sequence[str] | None = None,
        env: Mapping[str, str] | None = None,
        authentication: McpAuthenticationConfig | None = None,
        custom_headers: Mapping[str, str] | None = None,
        exposure: Literal["harness_native", "fabric_managed"] = "harness_native",
        allowed_tools: Sequence[str] | None = None,
        blocked_tools: Sequence[str] = (),
        extra_fields: Mapping[str, Any] | None = None,
    ) -> Self:
        """Add or replace a named MCP server and return this config.

        For stdio, set ``url`` to the executable and pass each command-line
        argument as a separate ``args`` element.
        """

        if self.mcp is None:
            self.mcp = McpConfig()
        self.mcp.add_server(
            name,
            transport=transport,
            url=url,
            args=args,
            env=env,
            authentication=authentication,
            custom_headers=custom_headers,
            exposure=exposure,
            allowed_tools=allowed_tools,
            blocked_tools=blocked_tools,
            extra_fields=extra_fields,
        )
        return self

    def remove_mcp_server(self, name: str) -> Self:
        """Remove a named MCP server and return this config."""

        if self.mcp is not None:
            self.mcp.remove_server(name)
            if not self.mcp.servers:
                self.mcp = None
        return self

    def add_skill_path(self, path: str | Path) -> Self:
        """Add a skill path and return this config.

        Raises:
            ValueError: If ``skills.directories`` is set; add a
                ``SkillDirectory`` entry instead.
        """

        if self.skills is None:
            self.skills = SkillConfig()
        self.skills.add_path(path)
        return self

    def remove_skill_path(self, path: str | Path) -> Self:
        """Remove a skill path and return this config.

        The skills section is dropped only when nothing else in it is set.
        """

        if self.skills is not None:
            self.skills.remove_path(path)
            skills = self.skills
            if (
                not skills.paths
                and skills.directories is None
                and skills.bundled is None
                and skills.duplicates is None
                and not skills.extra_fields
            ):
                self.skills = None
        return self

    def block_tools(self, *tools: str) -> Self:
        """Block adapter-native tool names and return this config."""

        if self.tools is None:
            self.tools = ToolsConfig()
        existing = list(self.tools.blocked)
        for tool in tools:
            if tool not in existing:
                existing.append(tool)
        self.tools.blocked = existing
        return self

    def add_tool_definition(
        self,
        name: str,
        *,
        kind: str,
        ref: str,
        settings: Mapping[str, Any] | None = None,
        extra_fields: Mapping[str, Any] | None = None,
    ) -> Self:
        """Add or replace one named tool definition and return this config."""

        if self.tools is None:
            self.tools = ToolsConfig()
        self.tools.add_definition(
            name,
            kind=kind,
            ref=ref,
            settings=settings,
            extra_fields=extra_fields,
        )
        return self

    def remove_tool_definition(self, name: str) -> Self:
        """Remove one named tool definition and return this config."""

        if self.tools is not None:
            self.tools.remove_definition(name)
            if (
                not self.tools.definitions
                and self.tools.enabled is None
                and not self.tools.blocked
                and not self.tools.model_extra
            ):
                self.tools = None
        return self

    def enable_relay(
        self,
        *,
        project: str | None = None,
        output_dir: str | Path | None = None,
        observability: RelayObservabilityConfig | Mapping[str, Any] | None = None,
        components: Sequence[RelayComponentConfig | Mapping[str, Any]] | None = None,
        policy: RelayConfigPolicy | Mapping[str, Any] | None = None,
    ) -> Self:
        """Enable NeMo Relay telemetry and return this config."""

        if self.relay is None:
            relay = RelayConfig()
        else:
            relay = self.relay.model_copy(deep=True)
        if project is not None:
            relay.project = project
        if output_dir is not None:
            relay.output_dir = output_dir
        if observability is not None:
            relay.observability = (
                observability
                if isinstance(observability, RelayObservabilityConfig)
                else RelayObservabilityConfig.model_validate(observability)
            )
        if components is not None:
            relay.components = [
                item
                if isinstance(item, RelayComponentConfig)
                else RelayComponentConfig.model_validate(item)
                for item in components
            ]
        if policy is not None:
            relay.policy = (
                policy
                if isinstance(policy, RelayConfigPolicy)
                else RelayConfigPolicy.model_validate(policy)
            )
        relay = RelayConfig.model_validate(relay.model_dump(mode="python"))
        if self.telemetry is None:
            self.telemetry = TelemetryConfig()
        self.telemetry.enable_relay()
        self.relay = relay
        return self


class RunRequest(FabricBaseModel):
    """One validated NeMo Fabric invocation request.

    Request identifiers must not be blank or contain NUL.
    """

    acknowledge_recovery: bool = Field(
        default=False,
        strict=True,
        description="Explicit acknowledgment before a new invocation on a restored session with uncertain earlier work.",
    )
    input: Any = ""
    relay_session_root: str | None = Field(
        default=None,
        description="UUID propagation root shared across conversation turns; unusable values fall back to the request ID.",
    )
    request_id: str = Field(
        default_factory=lambda: f"request-{uuid.uuid4().hex}",
        min_length=1,
    )
    context: dict[str, Any] = Field(default_factory=dict)
    overrides: dict[str, Any] | None = None

    @field_validator("request_id")
    @classmethod
    def _validate_request_id(cls, value: str) -> str:
        if not value.strip() or "\0" in value:
            raise ValueError("request_id must not be blank or contain NUL")
        return value

    @field_validator("input", mode="before")
    @classmethod
    def _validate_input(cls, value: Any) -> Any:
        return _json_value("" if value is None else value, "request input")

    @field_validator("context", mode="before")
    @classmethod
    def _validate_context(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            raise ValueError("request context must be a JSON object")
        return _json_value(value, "request context")

    @field_validator("overrides", mode="before")
    @classmethod
    def _validate_overrides(cls, value: Any) -> Any:
        if value is None:
            return None
        if not isinstance(value, Mapping):
            raise ValueError("request overrides must be a JSON object")
        return _json_value(value, "request overrides")

    @model_validator(mode="after")
    def _validate_extensions(self) -> Self:
        for name, value in (self.model_extra or {}).items():
            _json_value(value, f"request extension {name!r}")
        return self

    def to_mapping(self) -> dict[str, Any]:
        """Return a detached request mapping for the Rust runtime."""

        data = _json_value(
            self.model_dump(mode="python", exclude_none=True),
            "request",
        )
        assert isinstance(data, dict)
        if not self.acknowledge_recovery:
            data.pop("acknowledge_recovery", None)
        return data
