# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Harbor agent implementation backed by the Fabric Python SDK."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import shlex
import uuid
import warnings
from collections.abc import Mapping
from pathlib import Path
from pathlib import PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any
from typing import Literal
from typing import NoReturn
from typing import cast
from urllib.parse import parse_qsl
from urllib.parse import urlsplit

from pydantic import ConfigDict
from pydantic import Field
from pydantic import field_validator
from pydantic import model_validator

from nemo_fabric import AdapterCapabilityProfile
from nemo_fabric import EnvironmentConfig
from nemo_fabric import DiscoveryConfig
from nemo_fabric import FabricConfig
from nemo_fabric import FabricConfigError
from nemo_fabric import inspect_adapter
from nemo_fabric import HarnessConfig
from nemo_fabric import InstructionConfig
from nemo_fabric import InstructionsConfig
from nemo_fabric import MetadataConfig
from nemo_fabric import ModelConfig
from nemo_fabric import RelayAtifConfig
from nemo_fabric import RelayAtofConfig
from nemo_fabric import RelayAtofFileSinkConfig
from nemo_fabric import RelayObservabilityConfig
from nemo_fabric import RunRequest
from nemo_fabric import RunResult
from nemo_fabric import RuntimeConfig
from nemo_fabric import ProvenanceConfig
from nemo_fabric import SystemStatsConfig
from nemo_fabric import ToolsConfig
from nemo_fabric import WorkflowConfig
from nemo_fabric.models import ToolGuardConfig
from nemo_fabric.integrations.harbor.eval_scram import EvalScramError, EvalScramFailure
from nemo_fabric.integrations.harbor.models import FabricRunPayload
from nemo_fabric.integrations.harbor.models import FabricRunnerFailure
from nemo_fabric.integrations.harbor.models import HarborMcpServer
from nemo_fabric.integrations.harbor.models import HarborRelayExportOptions
from nemo_fabric.integrations.harbor.models import HarborTrajectoryOptions
from nemo_fabric.integrations.harbor.telemetry import TRAJECTORY_CODES
from nemo_fabric.integrations.harbor.telemetry import TRAJECTORY_PROMOTION_FAILED


def _inspect_adapter_profile(
    config: FabricConfig,
    descriptor: Mapping[str, Any] | None,
    *,
    target_descriptor: Mapping[str, Any] | None = None,
) -> AdapterCapabilityProfile:
    inspection = inspect_adapter(
        config, descriptor, target_descriptor=target_descriptor
    )
    if inspection.issues:
        raise FabricConfigError(
            "; ".join(f"{issue.field}: {issue.reason}" for issue in inspection.issues)
        )
    if inspection.capability_profile is None:
        raise FabricConfigError("Adapter inspection returned no capability profile")
    return inspection.capability_profile


INSTALL_ENV_NAMES = {
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "PIP_CERT",
    "PIP_CLIENT_CERT",
    "PIP_EXTRA_INDEX_URL",
    "PIP_FIND_LINKS",
    "PIP_INDEX_URL",
    "PIP_TRUSTED_HOST",
    "REQUESTS_CA_BUNDLE",
    "SSL_CERT_DIR",
    "SSL_CERT_FILE",
    "http_proxy",
    "https_proxy",
    "no_proxy",
}
HARBOR_ARTIFACT_ROOT = "/logs/agent/fabric-artifacts"
TASK_LOGS_DIR = PurePosixPath("/logs/agent")
HARBOR_DEFAULT_WORKSPACE = "/testbed"
_DETAILED_TOKEN_USAGE_V1_KEY = "nemo_fabric.detailed_token_usage.v1"
# Evidence the bridge records beside the result, kept when result metadata is replaced.
_BRIDGE_EVIDENCE_KEYS = (
    "atif_final_metrics",
    "harbor_atif_validation",
    "telemetry_validation",
    "trajectory_evidence",
)


class FabricTrajectoryError(RuntimeError):
    """A required ATIF trajectory is missing or unusable after a completed run.

    The bridge raises it under Harbor's ``RuntimeRequestError`` policy, so in
    single-step and multi-step trials Harbor records the error, skips the
    verifier, and excludes the attempt's reward. The completed invocation's
    usage accounting and trajectory evidence are kept.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{message} ({code})")
        self.code = code


try:
    from harbor.agents.base import BaseAgent
    from harbor.agents.capabilities import AgentCapabilities
    from harbor.agents.options import AgentOptions
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext
    from harbor.models.trial.result import AgentInfo
    from harbor.models.trial.result import ModelInfo
    from harbor.utils.env import get_required_host_vars
    from harbor.utils.env import is_sensitive_env_key
    from harbor.utils.env import resolve_env_vars
except (
    ModuleNotFoundError
) as error:  # pragma: no cover - exercised without harbor extra
    _HARBOR_IMPORT_ERROR = error
else:
    _HARBOR_IMPORT_ERROR = None


if _HARBOR_IMPORT_ERROR is not None:

    class FabricAgent:
        """Placeholder that reports the missing Harbor optional dependency."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ModuleNotFoundError(
                "nemo_fabric.integrations.harbor requires the Harbor optional "
                "dependency and a compatible Harbor release (0.28.x) on Python "
                "3.12 or later; install nemo-fabric[harbor] on a supported interpreter"
            ) from _HARBOR_IMPORT_ERROR

        @staticmethod
        def name() -> str:
            return "fabric"

else:

    class FabricAgentOptions(AgentOptions):
        """Harbor-facing options for the task-local Fabric runner."""

        model_config = ConfigDict(hide_input_in_errors=True)

        fabric_adapter_id: str = Field(description="Installed Fabric adapter ID.")
        fabric_config_base_dir: str | None = Field(
            default=None,
            description="Task-local base directory for relative Fabric paths.",
        )
        fabric_config_bundle: Path | None = Field(
            default=None,
            description="Host directory to upload into the task environment; its optional adapters directory is added to discovery when present.",
        )
        fabric_config_target: str = Field(
            default="/tmp/nemo-fabric-config",
            description="Task-local destination for the uploaded bundle.",
        )
        fabric_discovery_paths: list[str] | None = Field(
            default=None,
            description="Task-local adapter descriptor paths for Fabric discovery.",
        )
        fabric_adapter_descriptor: Path | None = Field(
            default=None,
            description="Host-readable canonical descriptor for an external adapter; task discovery remains separate.",
        )
        fabric_workflow_target_id: str | None = Field(
            default=None,
            strict=True,
            description="Registered workflow target ID for the selected adapter.",
        )
        fabric_workflow_settings: dict[str, Any] | None = Field(
            default=None,
            description="Construction settings validated by the workflow target descriptor.",
        )
        fabric_target_descriptor: Path | None = Field(
            default=None,
            description="Host-readable canonical descriptor for an external workflow target; task discovery remains separate.",
        )
        fabric_workspace: str = Field(
            default=HARBOR_DEFAULT_WORKSPACE,
            description="Absolute task workspace path.",
        )
        fabric_harness_settings: dict[str, Any] | None = Field(
            default=None, description="Selected adapter settings."
        )
        fabric_model_config: dict[str, Any] | ModelConfig | None = Field(
            default=None,
            description="Complete public Fabric ModelConfig, including descriptor-declared extensions; duplicate model options must agree.",
        )
        fabric_model_provider: str | None = Field(
            default=None,
            description="Fabric provider independent of the served model identifier.",
        )
        fabric_model_settings: dict[str, Any] | None = Field(
            default=None,
            description="Adapter-declared settings for the default model.",
        )
        fabric_model_base_url: str | None = Field(
            default=None,
            description="Model provider base URL; requires a Harbor model.",
        )
        fabric_model_api_key_env: str | None = Field(
            default=None,
            description="Name of a task-environment model credential variable recognized by Harbor's redaction policy.",
        )
        fabric_system_instruction: str | None = Field(
            default=None,
            description="System instruction passed to the selected adapter.",
        )
        fabric_max_turns: int | None = Field(
            default=None, gt=0, description="Maximum agent turns."
        )
        fabric_runtime_timeout_seconds: float | None = Field(
            default=None, gt=0, description="Fabric runtime timeout in seconds."
        )
        fabric_environment_env: dict[str, str] | None = Field(
            default=None,
            description="Task-local Fabric environment variables; credentials require host-variable references without inline defaults.",
        )
        fabric_blocked_tools: list[str] | None = Field(
            default=None, description="Tools to block in the selected adapter."
        )
        fabric_tool_guard: ToolGuardConfig | None = Field(
            default=None,
            description="Normalized guard; policy_file resolves inside the uploaded configuration bundle.",
        )
        fabric_auxiliary_models: dict[str, ModelConfig] = Field(
            default_factory=dict,
            description="Additional model roles such as decision; default cannot be overridden.",
        )
        fabric_enabled_tools: list[str] | None = Field(
            default=None, description="Tools to enable in the selected adapter."
        )
        fabric_telemetry: Literal["none", "relay"] | None = Field(
            default=None,
            description="Enable Relay-backed ATIF and ATOF telemetry; unset means none unless fabric_trajectory requires a trajectory.",
        )
        fabric_relay_export: HarborRelayExportOptions | None = Field(
            default=None,
            description="Override Relay ATIF sections and raw ATOF export.",
        )
        fabric_trajectory: HarborTrajectoryOptions | None = Field(
            default=None,
            description="Require a valid canonical ATIF trajectory (a single-step trial without one is unscored) and choose whether the Relay source is kept (diagnostic) or moved (canonical).",
        )
        fabric_provenance: ProvenanceConfig = Field(
            default_factory=ProvenanceConfig,
            description="Default-on software evidence; enabled=false skips host and guest collectors.",
        )
        fabric_system_stats: SystemStatsConfig | None = Field(
            default_factory=SystemStatsConfig,
            description="Invocation stats selection and optional sampling; null disables stats.",
        )
        fabric_python: str = Field(
            default="python3",
            description="Python executable inside the task environment.",
        )
        fabric_package: str | None = Field(
            default=None,
            description="Fabric package requirement to install in a task-local venv.",
        )
        fabric_venv_path: str = Field(
            default="/tmp/nemo-fabric-venv",
            description="Task-local virtual environment for fabric_package.",
        )
        fabric_install_command: str | None = Field(
            default=None,
            description="Deprecated custom task installation command; prefer fabric_package.",
        )
        fabric_cwd: str | None = Field(
            default=None,
            description="Task-local working directory for runner commands.",
        )
        fabric_timeout_sec: int | None = Field(
            default=None, gt=0, description="Task command timeout in seconds."
        )

        @field_validator("fabric_adapter_id")
        @classmethod
        def validate_adapter_id(cls, value: str) -> str:
            if not value.strip():
                raise ValueError("fabric_adapter_id must not be empty")
            return value

        @field_validator("fabric_model_config", mode="before")
        @classmethod
        def normalize_model_config(cls, value: Any) -> Any:
            """Keep the public model object and JSON inputs on the same wire path."""
            return (
                _model_config_mapping(value)
                if isinstance(value, ModelConfig)
                else value
            )

        @field_validator("fabric_model_provider")
        @classmethod
        def validate_model_provider(cls, value: str | None) -> str | None:
            if value is not None and (not value or value != value.strip()):
                raise ValueError(
                    "fabric_model_provider must be non-empty without surrounding whitespace"
                )
            return value

        @field_validator("fabric_workflow_target_id")
        @classmethod
        def validate_workflow_target_id(cls, value: str | None) -> str | None:
            if value is not None and (not value or value != value.strip()):
                raise ValueError(
                    "fabric_workflow_target_id must be non-empty without surrounding whitespace"
                )
            return value

        @field_validator("fabric_workflow_settings", mode="before")
        @classmethod
        def validate_workflow_settings(cls, value: Any) -> Any:
            if value is not None:
                if not isinstance(value, dict) or any(
                    not isinstance(key, str) for key in value
                ):
                    raise ValueError("fabric_workflow_settings must be a JSON object")
                try:
                    json.dumps(value, allow_nan=False)
                except (TypeError, ValueError, OverflowError, RecursionError):
                    raise ValueError(
                        "fabric_workflow_settings must contain JSON values"
                    ) from None
            return value

        @field_validator("fabric_model_api_key_env")
        @classmethod
        def validate_model_api_key_env(cls, value: str | None) -> str | None:
            if value is not None and (not value or value != value.strip()):
                raise ValueError(
                    "fabric_model_api_key_env must be a non-empty environment variable name without surrounding whitespace"
                )
            if value is not None:
                FabricRunPayload.validate_env_names((value,))
                if not is_sensitive_env_key(value):
                    raise ValueError(
                        f"fabric_model_api_key_env '{value}' is not recognized by Harbor's redaction policy; use a credential name such as MODEL_API_KEY"
                    )
            return value

        @field_validator("fabric_environment_env")
        @classmethod
        def validate_environment_env(
            cls, value: dict[str, str] | None
        ) -> dict[str, str] | None:
            FabricRunPayload.validate_env_names(tuple(value or {}))
            for name, entry in (value or {}).items():
                if not is_sensitive_env_key(name):
                    continue
                references = get_required_host_vars({name: entry})
                if not references or any(
                    default is not None for _, default in references
                ):
                    raise ValueError(
                        f"{name} requires a host-variable reference without an inline default in fabric_environment_env; use Harbor extra_env for literal credentials"
                    )
            return value

        @field_validator("fabric_discovery_paths")
        @classmethod
        def validate_discovery_paths(cls, value: list[str] | None) -> list[str] | None:
            if value is not None and any(not path.strip() for path in value):
                raise ValueError("fabric_discovery_paths must contain non-empty paths")
            return value

        @field_validator("fabric_blocked_tools", "fabric_enabled_tools")
        @classmethod
        def validate_tool_names(cls, value: list[str] | None) -> list[str] | None:
            if value is not None and any(not tool.strip() for tool in value):
                raise ValueError("tool names must contain non-empty strings")
            return value

        @field_validator("disable_web_search", check_fields=False)
        @classmethod
        def reject_unsupported_web_search_option(cls, value: bool) -> bool:
            if value:
                raise ValueError(
                    "The Fabric bridge does not support disable_web_search"
                )
            return value

        @model_validator(mode="after")
        def validate_paths_and_install(self) -> "FabricAgentOptions":
            trajectory_required = (
                self.fabric_trajectory is not None and self.fabric_trajectory.required
            )
            if (
                self.fabric_relay_export is not None
                and self.fabric_telemetry != "relay"
                # A required trajectory selects Relay when telemetry is unset, and
                # disabled telemetry is reported as trajectory_source_disabled.
                and not (
                    trajectory_required and self.fabric_telemetry in (None, "none")
                )
            ):
                raise ValueError(
                    "fabric_relay_export requires fabric_telemetry='relay'"
                )
            if self.fabric_workflow_target_id is None and (
                self.fabric_workflow_settings is not None
                or self.fabric_target_descriptor is not None
            ):
                raise ValueError(
                    "fabric_workflow_settings and fabric_target_descriptor require fabric_workflow_target_id"
                )
            for name in (
                "fabric_workspace",
                "fabric_config_target",
                "fabric_config_base_dir",
            ):
                value = getattr(self, name)
                if value is None:
                    continue
                path = PurePosixPath(value)
                if not path.is_absolute() or ".." in path.parts:
                    raise ValueError(
                        f"{name} must be an absolute task-environment path"
                    )
            if self.fabric_config_bundle is not None:
                if not self.fabric_config_bundle.is_dir():
                    raise ValueError(
                        f"fabric_config_bundle must be an existing directory: {self.fabric_config_bundle}"
                    )
                adapters = self.fabric_config_bundle / "adapters"
                if adapters.exists() and not adapters.is_dir():
                    raise ValueError(
                        f"fabric_config_bundle/adapters must be a directory when present: {adapters}"
                    )
                if self.fabric_config_base_dir is not None:
                    raise ValueError(
                        "fabric_config_base_dir is derived from fabric_config_target when fabric_config_bundle is set"
                    )
            if self.fabric_package and self.fabric_install_command:
                raise ValueError(
                    "fabric_package and fabric_install_command are mutually exclusive"
                )
            _inspect_configured_model(self)
            return self

    class FabricAgent(BaseAgent):
        """Harbor agent wrapper that delegates harness execution to NeMo Fabric.

        Harbor owns task materialization, environment lifecycle, verification, and
        reward calculation. NeMo Fabric owns the selected agent harness invocation.
        """

        # Harbor gates task skills and MCP servers on these fields; __init__ sets
        # them from the selected adapter's metadata.
        capabilities = AgentCapabilities()
        options_model = FabricAgentOptions
        options: FabricAgentOptions

        def __init__(
            self,
            logs_dir: Path,
            fabric_adapter_id: str,
            fabric_config_base_dir: str | None = None,
            fabric_config_bundle: Path | None = None,
            fabric_config_target: str = "/tmp/nemo-fabric-config",
            fabric_workspace: str = HARBOR_DEFAULT_WORKSPACE,
            fabric_harness_settings: dict[str, Any] | None = None,
            fabric_model_base_url: str | None = None,
            fabric_system_instruction: str | None = None,
            fabric_max_turns: int | None = None,
            fabric_runtime_timeout_seconds: float | None = None,
            fabric_environment_env: dict[str, str] | None = None,
            fabric_blocked_tools: list[str] | None = None,
            fabric_enabled_tools: list[str] | None = None,
            fabric_telemetry: Literal["none", "relay"] | None = None,
            fabric_python: str = "python3",
            fabric_package: str | None = None,
            fabric_venv_path: str = "/tmp/nemo-fabric-venv",
            fabric_install_command: str | None = None,
            fabric_cwd: str | None = None,
            fabric_timeout_sec: int | None = None,
            extra_env: dict[str, str] | None = None,
            *args: Any,
            fabric_relay_export: HarborRelayExportOptions
            | dict[str, Any]
            | None = None,
            fabric_trajectory: HarborTrajectoryOptions | dict[str, Any] | None = None,
            fabric_model_api_key_env: str | None = None,
            fabric_tool_guard: ToolGuardConfig | dict[str, Any] | None = None,
            fabric_auxiliary_models: dict[str, ModelConfig | dict[str, Any]]
            | None = None,
            fabric_model_config: dict[str, Any] | ModelConfig | None = None,
            fabric_model_provider: str | None = None,
            fabric_model_settings: dict[str, Any] | None = None,
            fabric_discovery_paths: list[str] | None = None,
            fabric_adapter_descriptor: Path | None = None,
            fabric_workflow_target_id: str | None = None,
            fabric_workflow_settings: dict[str, Any] | None = None,
            fabric_target_descriptor: Path | None = None,
            **kwargs: Any,
        ) -> None:
            super().__init__(
                logs_dir=logs_dir,
                extra_env=extra_env,
                *args,
                fabric_adapter_id=fabric_adapter_id,
                fabric_config_base_dir=fabric_config_base_dir,
                fabric_config_bundle=fabric_config_bundle,
                fabric_config_target=fabric_config_target,
                fabric_discovery_paths=fabric_discovery_paths,
                fabric_adapter_descriptor=fabric_adapter_descriptor,
                fabric_workflow_target_id=fabric_workflow_target_id,
                fabric_workflow_settings=fabric_workflow_settings,
                fabric_target_descriptor=fabric_target_descriptor,
                fabric_workspace=fabric_workspace,
                fabric_harness_settings=fabric_harness_settings,
                fabric_model_config=fabric_model_config,
                fabric_model_provider=fabric_model_provider,
                fabric_model_settings=fabric_model_settings,
                fabric_model_base_url=fabric_model_base_url,
                fabric_model_api_key_env=fabric_model_api_key_env,
                fabric_system_instruction=fabric_system_instruction,
                fabric_max_turns=fabric_max_turns,
                fabric_runtime_timeout_seconds=fabric_runtime_timeout_seconds,
                fabric_environment_env=fabric_environment_env,
                fabric_blocked_tools=fabric_blocked_tools,
                fabric_enabled_tools=fabric_enabled_tools,
                fabric_tool_guard=fabric_tool_guard,
                fabric_auxiliary_models=fabric_auxiliary_models or {},
                fabric_telemetry=fabric_telemetry,
                fabric_relay_export=fabric_relay_export,
                fabric_trajectory=fabric_trajectory,
                fabric_python=fabric_python,
                fabric_package=fabric_package,
                fabric_venv_path=fabric_venv_path,
                fabric_install_command=fabric_install_command,
                fabric_cwd=fabric_cwd,
                fabric_timeout_sec=fabric_timeout_sec,
                **kwargs,
            )
            options = self.options
            self._host_execution = (
                _harbor_execution_report()
                if options.fabric_provenance.enabled
                else None
            )
            self.fabric_adapter_id = options.fabric_adapter_id
            self.fabric_config_base_dir = options.fabric_config_base_dir
            self.fabric_config_bundle = options.fabric_config_bundle
            self.fabric_config_target = options.fabric_config_target
            self.fabric_discovery_paths = list(options.fabric_discovery_paths or [])
            self.fabric_adapter_descriptor = options.fabric_adapter_descriptor
            self.fabric_workflow_target_id = options.fabric_workflow_target_id
            self.fabric_workflow_settings = options.fabric_workflow_settings
            self.fabric_target_descriptor = options.fabric_target_descriptor
            self.fabric_workspace = options.fabric_workspace
            self.fabric_harness_settings = dict(options.fabric_harness_settings or {})
            self.fabric_model_config = options.fabric_model_config
            self.fabric_model_provider = options.fabric_model_provider
            self.fabric_model_settings = options.fabric_model_settings
            self.fabric_model_base_url = options.fabric_model_base_url
            self.fabric_model_api_key_env = options.fabric_model_api_key_env
            self.fabric_system_instruction = options.fabric_system_instruction
            self.fabric_max_turns = options.fabric_max_turns
            self.fabric_runtime_timeout_seconds = options.fabric_runtime_timeout_seconds
            self.fabric_environment_env = resolve_env_vars(
                options.fabric_environment_env or {}
            )
            for name, value in self.fabric_environment_env.items():
                if name in self._extra_env and self._extra_env[name] != value:
                    raise ValueError(
                        f"{name} has conflicting values in extra_env and fabric_environment_env"
                    )
                # Harbor scrubs sensitive values collected from extra_env.
                self._extra_env[name] = value
            self.fabric_tool_guard = options.fabric_tool_guard
            if "default" in options.fabric_auxiliary_models:
                raise ValueError(
                    "fabric_auxiliary_models cannot override the default model role"
                )
            self.fabric_auxiliary_models = {
                name: _configured_model(model)
                for name, model in options.fabric_auxiliary_models.items()
            }
            self._eval_error = None
            self.fabric_blocked_tools = list(options.fabric_blocked_tools or [])
            self.fabric_enabled_tools = (
                list(options.fabric_enabled_tools)
                if options.fabric_enabled_tools is not None
                else None
            )
            self.fabric_telemetry = options.fabric_telemetry or "none"
            self.fabric_relay_export = options.fabric_relay_export
            self._trajectory_required = (
                options.fabric_trajectory is not None
                and options.fabric_trajectory.required
            )
            self._trajectory_retention = (
                options.fabric_trajectory.retention
                if options.fabric_trajectory is not None
                else "diagnostic"
            )
            self._trajectory_evidence: dict[str, Any] | None = None
            self.fabric_python = options.fabric_python
            self.fabric_package = options.fabric_package
            self.fabric_venv_path = options.fabric_venv_path
            self.fabric_install_command = options.fabric_install_command
            self.fabric_cwd = options.fabric_cwd
            self.fabric_timeout_sec = options.fabric_timeout_sec
            if self.fabric_install_command:
                warnings.warn(
                    "fabric_install_command is deprecated; use fabric_package",
                    DeprecationWarning,
                    stacklevel=2,
                )
            self._environment_config_base_dir = (
                self._resolve_environment_config_base_dir()
            )
            self._result_path: Path | None = None
            if self.fabric_adapter_descriptor is not None:
                self._host_descriptor = json.loads(
                    self.fabric_adapter_descriptor.read_text(encoding="utf-8")
                )
            else:
                try:
                    from nemo_fabric_adapter_catalog import get_adapter_descriptor
                except ModuleNotFoundError as error:
                    if error.name != "nemo_fabric_adapter_catalog":
                        raise
                    self._host_descriptor = None
                else:
                    try:
                        self._host_descriptor = get_adapter_descriptor(
                            self.fabric_adapter_id
                        )
                    except KeyError:
                        self._host_descriptor = None
            self._host_target_descriptor = None
            if self.fabric_target_descriptor is not None:
                try:
                    self._host_target_descriptor = json.loads(
                        self.fabric_target_descriptor.read_text(encoding="utf-8")
                    )
                except (OSError, UnicodeError, ValueError):
                    raise FabricConfigError(
                        "The host workflow target descriptor could not be read as JSON"
                    ) from None
            elif self.fabric_workflow_target_id is not None:
                try:
                    from nemo_fabric_adapter_catalog import get_target_descriptor
                except ModuleNotFoundError as error:
                    if error.name != "nemo_fabric_adapter_catalog":
                        raise
                else:
                    try:
                        self._host_target_descriptor = get_target_descriptor(
                            self.fabric_workflow_target_id
                        )
                    except KeyError:
                        pass
            if (
                self.fabric_workflow_target_id is not None
                and self._host_target_descriptor is None
            ):
                raise FabricConfigError(
                    "Registered workflow admission requires host target descriptor metadata"
                )
            if self._trajectory_required:
                self.fabric_telemetry = select_trajectory_source(
                    self.fabric_adapter_id,
                    self._host_descriptor,
                    options.fabric_telemetry,
                )
                if options.fabric_telemetry is None:
                    # Relay was selected only for the trajectory; raw ATOF events
                    # stay opt-in through fabric_relay_export.
                    export = (
                        self.fabric_relay_export.model_copy(deep=True)
                        if self.fabric_relay_export is not None
                        else HarborRelayExportOptions()
                    )
                    if export.atof.enabled is None:
                        export.atof.enabled = False
                    self.fabric_relay_export = export
            self._capability_profile = _inspect_adapter_profile(
                self._build_config(),
                self._host_descriptor,
                target_descriptor=self._host_target_descriptor,
            )
            if self._trajectory_required and not self._capability_profile.atif:
                raise FabricConfigError(
                    f"Cannot confirm ATIF output for {self.fabric_adapter_id} "
                    "with the selected telemetry",
                    stage="configuration",
                    code="trajectory_unsupported",
                )
            if self.skills_dir is not None and not self._capability_profile.skills:
                raise FabricConfigError(
                    f"Cannot confirm requested Harbor skills for {self.fabric_adapter_id}: "
                    "host descriptor metadata must declare skills support"
                )
            self.capabilities = AgentCapabilities.model_validate(
                {
                    field: supported
                    for field, supported in {
                        "atif": self._capability_profile.atif,
                        "skills": self._capability_profile.skills,
                        "mcp_servers": self._capability_profile.mcp,
                    }.items()
                    if field in AgentCapabilities.model_fields
                }
            )

        def to_agent_info(self) -> AgentInfo:
            """Report the complete model's explicit identity through Harbor metadata."""
            info = super().to_agent_info()
            if self.fabric_model_config is not None:
                model = _configured_model(self.fabric_model_config)
                info.model_info = ModelInfo(name=model.model, provider=model.provider)
            return info

        @staticmethod
        def name() -> str:
            return "fabric"

        def version(self) -> str | None:
            try:
                return importlib.metadata.version("nemo-fabric-runtime")
            except importlib.metadata.PackageNotFoundError:
                return None

        async def setup(self, environment: BaseEnvironment) -> None:
            setup_dirs = ["/logs/agent", "/tmp"]
            if self.fabric_config_bundle is not None:
                setup_dirs.append(self.fabric_config_target)
            result = await environment.exec(
                "mkdir -p " + " ".join(shlex.quote(path) for path in setup_dirs),
                timeout_sec=30,
            )
            ensure_success("NeMo Fabric setup failed", result)
            if self.fabric_config_bundle is not None:
                await environment.upload_dir(
                    self.fabric_config_bundle,
                    self.fabric_config_target,
                )
            if self.fabric_package:
                result = await environment.exec(
                    fabric_install_command(
                        fabric_python=self.fabric_python,
                        package=self.fabric_package,
                        venv_path=self.fabric_venv_path,
                    ),
                    cwd=self.fabric_cwd,
                    env=self._install_env,
                    timeout_sec=self.fabric_timeout_sec,
                )
                ensure_success("NeMo Fabric package installation failed", result)
            elif self.fabric_install_command:
                result = await environment.exec(
                    self.fabric_install_command,
                    cwd=self.fabric_cwd,
                    env=self._install_env,
                    timeout_sec=self.fabric_timeout_sec,
                )
                ensure_success("NeMo Fabric install command failed", result)

        async def run(
            self,
            instruction: str,
            environment: BaseEnvironment,
            context: AgentContext,
        ) -> None:
            self._result_path = None
            self._trajectory_evidence = None
            self._eval_error = None
            token = uuid.uuid4().hex
            spec = self._build_spec(instruction)
            host_spec_path = self.logs_dir / f"fabric-run-{token}.json"
            remote_spec_path = f"/tmp/fabric-run-{token}.json"
            remote_result_path = f"/tmp/fabric-result-{token}.json"
            host_result_path = self.logs_dir / f"fabric-result-{token}.json"
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            host_spec_path.write_text(_spec_document(spec), encoding="utf-8")
            await environment.upload_file(host_spec_path, remote_spec_path)

            result = await environment.exec(
                fabric_runner_command(
                    fabric_python=self._runner_python,
                    spec_path=remote_spec_path,
                    result_path=remote_result_path,
                    path_fallback=self._runner_path_fallback,
                ),
                cwd=self.fabric_cwd,
                env=self._runner_env,
                timeout_sec=self.fabric_timeout_sec,
            )
            try:
                await environment.download_file(remote_result_path, host_result_path)
            except Exception as error:
                if self._trip_guard_armed:
                    self._raise_eval_transport_error(
                        context, spec.request.request_id, "guard_result_unavailable"
                    )
                # Abrupt termination can leave no result: retain the process error.
                ensure_success("NeMo Fabric run failed", result)
                raise RuntimeRequestError(
                    "Could not download the NeMo Fabric run result"
                ) from error
            try:
                document = json.loads(host_result_path.read_text(encoding="utf-8"))
                if isinstance(document, dict) and "runner_error" in document:
                    diagnostic = FabricRunnerFailure.model_validate(document)
                else:
                    diagnostic = None
                if diagnostic is None and isinstance(document, dict):
                    from nemo_fabric.provenance import _restore_dispatch_evidence

                    original_execution = document.get("execution")
                    document = _restore_dispatch_evidence(
                        document,
                        spec.config.provenance.reports,
                        enabled=spec.config.provenance.enabled,
                    )
                    normalized = RunResult.from_mapping(document)
                    if document.get("execution") != original_execution:
                        try:
                            with TemporaryDirectory(
                                dir=host_result_path.parent, prefix=".fabric-result-"
                            ) as temporary:
                                updated = Path(temporary) / host_result_path.name
                                updated.write_text(
                                    json.dumps(document, indent=2), encoding="utf-8"
                                )
                                updated.replace(host_result_path)
                        except OSError:
                            logging.getLogger(__name__).warning(
                                "Could not persist optional software evidence in the existing Harbor result artifact"
                            )
                else:
                    normalized = (
                        None if diagnostic else RunResult.from_mapping(document)
                    )
            except (ValueError, TypeError, KeyError, FabricConfigError) as error:
                if self._trip_guard_armed:
                    self._raise_eval_transport_error(
                        context,
                        spec.request.request_id,
                        "guard_result_invalid",
                        host_result_path,
                    )
                # A result missing a required field fails normalization with KeyError.
                ensure_success("NeMo Fabric run failed", result)
                raise RuntimeRequestError("Invalid NeMo Fabric run result") from error
            self._result_path = host_result_path
            if diagnostic is not None:
                partial = (
                    diagnostic.evidence.partial_result
                    if diagnostic.evidence is not None
                    else None
                )
                if partial is not None:
                    candidate = RunResult.from_mapping(partial)
                    failure = EvalScramFailure.from_result(candidate)
                    if failure is not None:
                        self._eval_error = _correlate_eval_error(
                            failure, spec.request.request_id
                        ).model_copy(update={"evidence_refs": [str(host_result_path)]})
                        _record_eval_error(context, self._eval_error)
                        raise _HarborEvalScramError(self._eval_error)
                if self._trip_guard_armed:
                    self._raise_eval_transport_error(
                        context,
                        spec.request.request_id,
                        "guard_result_unavailable",
                        host_result_path,
                    )
                raise_run_failure("failed", diagnostic.runner_error.model_dump())
            assert normalized is not None
            if normalized.status != "succeeded" or normalized.error is not None:
                failure = EvalScramFailure.from_result(normalized)
                if failure is not None:
                    self._eval_error = _correlate_eval_error(
                        failure, spec.request.request_id
                    ).model_copy(update={"evidence_refs": [str(host_result_path)]})
                    _record_eval_error(context, self._eval_error)
                    raise _HarborEvalScramError(self._eval_error)
                raise_run_failure(
                    normalized.status,
                    normalized.error.to_mapping()
                    if normalized.error is not None
                    else None,
                )
            ensure_success("NeMo Fabric run failed", result)
            if self._trajectory_required:
                await self._require_trajectory(environment, spec.logs_dir, normalized)

        @property
        def _trip_guard_armed(self) -> bool:
            return (
                self.fabric_tool_guard is not None
                and "trip" in self.fabric_tool_guard.verdicts
            )

        def _raise_eval_transport_error(
            self, context, request_id: str, reason: str, path: Path | None = None
        ) -> NoReturn:
            self._eval_error = EvalScramFailure(
                code="eval_scram_signal_invalid",
                reason_code=reason,
                assessment_status="error",
                shutdown_status="unknown",
                request_id=request_id,
                evidence_refs=[str(path)] if path is not None else [],
            )
            _record_eval_error(context, self._eval_error)
            raise _HarborEvalScramError(self._eval_error)

        async def _require_trajectory(
            self,
            environment: BaseEnvironment,
            task_logs_dir: PurePosixPath,
            result: RunResult,
        ) -> None:
            """Fetch the task-side verdict and raise unless the trajectory is valid."""

            with TemporaryDirectory(prefix="fabric-trajectory-") as temporary:
                local = Path(temporary)
                summary = None
                trajectory_path = None
                try:
                    await environment.download_file(
                        str(task_logs_dir / "telemetry-validation.json"),
                        local / "telemetry-validation.json",
                    )
                    summary = json.loads(
                        (local / "telemetry-validation.json").read_text(
                            encoding="utf-8"
                        )
                    )
                except Exception:
                    summary = None
                block = summary.get("trajectory") if isinstance(summary, dict) else None
                if isinstance(block, dict) and block.get("status") == "valid":
                    try:
                        await environment.download_file(
                            str(task_logs_dir / "trajectory.json"),
                            local / "trajectory.json",
                        )
                        trajectory_path = local / "trajectory.json"
                    except Exception:
                        trajectory_path = None
                evidence = trajectory_evidence(summary, trajectory_path, result=result)
            evidence["required"] = True
            self._trajectory_evidence = evidence
            if evidence["code"] is not None:
                raise _UngradedTrajectoryError(
                    evidence["code"],
                    "NeMo Fabric run produced no usable ATIF trajectory: "
                    f"{evidence.get('reason') or evidence['status']}",
                )

        def _build_request(self, instruction: str) -> RunRequest:
            context = {"source": "harbor"}
            session_id = getattr(self, "session_id", None)
            context_id = getattr(self, "context_id", None)
            if session_id is not None:
                context["harbor_session_id"] = session_id
            if context_id is not None:
                context["harbor_context_id"] = str(context_id)
            return RunRequest(input=instruction, context=context)

        def _build_spec(self, instruction: str) -> FabricRunPayload:
            config = self._build_config()
            profile = _inspect_adapter_profile(
                config,
                self._host_descriptor,
                target_descriptor=self._host_target_descriptor,
            )
            # Transport names; values arrive through Harbor's managed exec env.
            for name in self.fabric_environment_env:
                config.environment.env.pop(name, None)
            return FabricRunPayload(
                config=config,
                config_base_dir=self._environment_config_base_dir,
                skills_dir=self.skills_dir,
                request=self._build_request(instruction),
                environment_env_names=tuple(self.fabric_environment_env),
                adapter_descriptor_sha256=profile.descriptor_sha256,
                trajectory_retention=self._trajectory_retention,
            )

        def _build_config(self) -> FabricConfig:
            config = build_harbor_config(
                adapter_id=self.fabric_adapter_id,
                workspace=self.fabric_workspace,
                harness_settings=self.fabric_harness_settings,
                model_config=self.fabric_model_config,
                model_provider_name=self.fabric_model_provider,
                model_settings=self.fabric_model_settings,
                workflow_target_id=self.fabric_workflow_target_id,
                workflow_settings=self.fabric_workflow_settings,
                model_base_url=self.fabric_model_base_url,
                model_api_key_env=self.fabric_model_api_key_env,
                system_instruction=self.fabric_system_instruction,
                max_turns=self.fabric_max_turns,
                timeout_seconds=self.fabric_runtime_timeout_seconds,
                environment_env=self.fabric_environment_env,
                blocked_tools=self.fabric_blocked_tools,
                enabled_tools=self.fabric_enabled_tools,
                tool_guard=self.fabric_tool_guard,
                auxiliary_models=self.fabric_auxiliary_models,
                telemetry=self.fabric_telemetry,
                relay_export=self.fabric_relay_export,
                model_name=self.model_name,
                mcp_servers=tuple(
                    HarborMcpServer.model_validate(server.model_dump(mode="python"))
                    for server in self.mcp_servers
                ),
                discovery_paths=(
                    *(
                        ("adapters",)
                        if self.fabric_config_bundle is not None
                        and (self.fabric_config_bundle / "adapters").is_dir()
                        else ()
                    ),
                    *self.fabric_discovery_paths,
                ),
            )
            config.provenance = self.options.fabric_provenance.model_copy(deep=True)
            if self._host_execution is not None:
                from nemo_fabric_evidence.metadata import combine

                existing = config.provenance.reports
                config.provenance.reports = (
                    self._host_execution
                    if existing is None
                    else combine(existing, self._host_execution)
                )
            stats = self.options.fabric_system_stats
            config.system_stats = (
                stats.model_copy(deep=True) if stats is not None else None
            )
            return config

        def _resolve_environment_config_base_dir(self) -> str:
            if self.fabric_config_bundle is not None:
                bundle = Path(self.fabric_config_bundle)
                if not bundle.is_dir():
                    raise ValueError(
                        f"fabric_config_bundle must be an existing directory: {bundle}"
                    )
                target = PurePosixPath(self.fabric_config_target)
                if not target.is_absolute() or ".." in target.parts:
                    raise ValueError(
                        "fabric_config_target must be an absolute task-environment path"
                    )
                if self.fabric_config_base_dir is not None:
                    raise ValueError(
                        "fabric_config_base_dir is derived from fabric_config_target when fabric_config_bundle is set"
                    )
                return str(target)

            base_dir = PurePosixPath(
                self.fabric_config_base_dir or self.fabric_workspace
            )
            if not base_dir.is_absolute() or ".." in base_dir.parts:
                raise ValueError(
                    "fabric_config_base_dir must be an absolute task-environment path"
                )
            return str(base_dir)

        def populate_context_post_run(self, context: AgentContext) -> None:
            """Populate Harbor result metadata, token counts, and cost."""

            if self._result_path is not None:
                populate_context_from_result(context, self._result_path)
            else:
                _clear_accounting(context)
            populate_context_from_trajectory(context, self.logs_dir / "trajectory.json")
            populate_context_from_telemetry_summary(
                context,
                self.logs_dir / "telemetry-validation.json",
            )
            populate_context_trajectory_evidence(
                context,
                self._trajectory_evidence,
                required=self._trajectory_required,
            )
            if self._eval_error is not None:
                _record_eval_error(context, self._eval_error)

        @property
        def _runner_python(self) -> str:
            if self.fabric_package is None:
                return self.fabric_python
            return str(PurePosixPath(self.fabric_venv_path) / "bin" / "python")

        @property
        def _runner_path_fallback(self) -> str | None:
            runner = PurePosixPath(self._runner_python)
            if not runner.is_absolute():
                return None
            return str(runner.parent)

        @property
        def _install_env(self) -> dict[str, str]:
            return {
                name: value
                for name, value in self._extra_env.items()
                if name in INSTALL_ENV_NAMES
            }

        @property
        def _runner_env(self) -> dict[str, str]:
            env = dict(self._extra_env)
            env.setdefault("ADAPTER_PYTHON", self._runner_python)
            return env


def _model_config_mapping(value: ModelConfig) -> dict[str, Any]:
    """Preserve descriptor-owned extensions, including explicit empty values."""
    return value.to_mapping() | value.model_dump(
        mode="json", include=set(value.extra_fields)
    )


def _configured_model(
    value: Mapping[str, Any] | ModelConfig,
    *,
    model_name: str | None = None,
    model_provider_name: str | None = None,
    model_settings: dict[str, Any] | None = None,
    model_base_url: str | None = None,
    model_api_key_env: str | None = None,
) -> ModelConfig:
    """Use the public model type; duplicate options must agree."""

    def reject_credentials(item: Any, *, root: bool = False) -> None:
        if isinstance(item, Mapping):
            for key, entry in item.items():
                if not (root and key == "api_key_env") and is_sensitive_env_key(
                    str(key)
                ):
                    raise ValueError(
                        "fabric_model_config requires credential references, not inline credentials"
                    )
                reject_credentials(entry)
        elif isinstance(item, (list, tuple)):
            for entry in item:
                reject_credentials(entry)

    document = (
        _model_config_mapping(value) if isinstance(value, ModelConfig) else dict(value)
    )
    try:
        json.dumps(document, allow_nan=False)
        reject_credentials(document, root=True)
        model = ModelConfig.model_validate(document)
        if model.base_url is not None:
            endpoint = urlsplit(model.base_url)
            if (
                endpoint.username is not None
                or endpoint.password is not None
                or any(
                    is_sensitive_env_key(key) for key, _ in parse_qsl(endpoint.query)
                )
            ):
                raise ValueError("Inline endpoint credentials are not supported")
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise ValueError(
            "fabric_model_config must satisfy Fabric ModelConfig with JSON values"
        ) from None
    if model.api_key_env is not None:
        FabricRunPayload.validate_env_names((model.api_key_env,))
        if not is_sensitive_env_key(model.api_key_env):
            raise ValueError(
                "fabric_model_config.api_key_env must use a credential variable such as MODEL_API_KEY"
            )
    for field, alias in (
        ("model", model_name),
        ("provider", model_provider_name),
        ("settings", model_settings),
        ("base_url", model_base_url),
        ("api_key_env", model_api_key_env),
    ):
        if alias is not None and alias != getattr(model, field):
            raise ValueError(
                f"fabric_model_config.{field} conflicts with the existing model option"
            )
    return model


def _inspect_configured_model(options: FabricAgentOptions) -> None:
    """Validate model roles and guard admission at Harbor preflight."""
    if (
        options.fabric_model_config is None
        and options.fabric_tool_guard is None
        and not options.fabric_auxiliary_models
    ):
        return
    if any(
        not name.strip() or name == "default"
        for name in options.fabric_auxiliary_models
    ):
        raise ValueError(
            "fabric_auxiliary_models roles must be nonempty and cannot override default"
        )
    models = {
        name: _configured_model(model)
        for name, model in options.fabric_auxiliary_models.items()
    }
    if options.fabric_model_config is not None:
        models["default"] = _configured_model(
            options.fabric_model_config,
            model_provider_name=options.fabric_model_provider,
            model_settings=options.fabric_model_settings,
            model_base_url=options.fabric_model_base_url,
            model_api_key_env=options.fabric_model_api_key_env,
        )
    try:
        if options.fabric_adapter_descriptor is not None:
            descriptor = json.loads(
                options.fabric_adapter_descriptor.read_text(encoding="utf-8")
            )
        else:
            from nemo_fabric_adapter_catalog import get_adapter_descriptor

            descriptor = get_adapter_descriptor(options.fabric_adapter_id)
    except (ImportError, KeyError, OSError, UnicodeError, ValueError):
        raise ValueError(
            "fabric_model_config requires a readable host adapter descriptor"
        ) from None
    target_descriptor = None
    try:
        if options.fabric_workflow_target_id is not None:
            if options.fabric_target_descriptor is not None:
                target_descriptor = json.loads(
                    options.fabric_target_descriptor.read_text(encoding="utf-8")
                )
            else:
                from nemo_fabric_adapter_catalog import get_target_descriptor

                target_descriptor = get_target_descriptor(
                    options.fabric_workflow_target_id
                )
    except (ImportError, KeyError, OSError, UnicodeError, ValueError):
        raise ValueError(
            "fabric_workflow_target_id requires a readable host target descriptor"
        ) from None
    try:
        config = FabricConfig(
            metadata=MetadataConfig(name="harbor-model-preflight"),
            harness=HarnessConfig(
                adapter_id=options.fabric_adapter_id,
                resolution="preinstalled",
                settings=dict(options.fabric_harness_settings or {}),
            ),
            workflow=(
                WorkflowConfig(
                    target_id=options.fabric_workflow_target_id,
                    settings=dict(options.fabric_workflow_settings or {}),
                )
                if options.fabric_workflow_target_id is not None
                else None
            ),
            models=models,
            tools=ToolsConfig(
                enabled=options.fabric_enabled_tools,
                blocked=list(options.fabric_blocked_tools or []),
                guard=options.fabric_tool_guard,
            )
            if options.fabric_tool_guard is not None
            else None,
        )
        inspection = inspect_adapter(
            config, descriptor, target_descriptor=target_descriptor
        )
    except FabricConfigError as error:
        raise ValueError(
            f"fabric_model_config could not be inspected: {error}"
        ) from None
    except ValueError:
        raise ValueError(
            "fabric_model_config is invalid for the selected adapter descriptor"
        ) from None
    if inspection.issues:
        fields = ", ".join(sorted({issue.field for issue in inspection.issues}))
        raise ValueError(
            f"fabric_model_config is invalid for the selected adapter descriptor at: {fields}"
        )


def build_harbor_config(
    *,
    adapter_id: str,
    workspace: str,
    harness_settings: dict[str, Any] | None = None,
    model_config: Mapping[str, Any] | ModelConfig | None = None,
    model_provider_name: str | None = None,
    model_settings: dict[str, Any] | None = None,
    workflow_target_id: str | None = None,
    workflow_settings: dict[str, Any] | None = None,
    model_base_url: str | None = None,
    model_api_key_env: str | None = None,
    system_instruction: str | None = None,
    max_turns: int | None = None,
    timeout_seconds: float | None = None,
    environment_env: dict[str, str] | None = None,
    blocked_tools: list[str] | None = None,
    enabled_tools: list[str] | None = None,
    tool_guard: ToolGuardConfig | None = None,
    auxiliary_models: Mapping[str, ModelConfig | Mapping[str, Any]] | None = None,
    telemetry: Literal["none", "relay"] = "none",
    relay_export: HarborRelayExportOptions | None = None,
    model_name: str | None = None,
    mcp_servers: tuple[HarborMcpServer, ...] = (),
    discovery_paths: tuple[str | Path, ...] = (),
) -> FabricConfig:
    """Construct the typed config controlled by Harbor agent inputs."""

    if relay_export is not None and telemetry != "relay":
        raise ValueError("relay_export requires telemetry='relay'")

    if workflow_target_id is None and workflow_settings is not None:
        raise ValueError("workflow_settings requires workflow_target_id")
    if workflow_target_id is not None and (
        not isinstance(workflow_target_id, str)
        or not workflow_target_id
        or workflow_target_id != workflow_target_id.strip()
    ):
        raise ValueError(
            "workflow_target_id must be non-empty without surrounding whitespace"
        )
    if workflow_settings is not None:
        if not isinstance(workflow_settings, dict) or any(
            not isinstance(key, str) for key in workflow_settings
        ):
            raise ValueError("workflow_settings must be a JSON object")
        try:
            json.dumps(workflow_settings, allow_nan=False)
        except (TypeError, ValueError, OverflowError, RecursionError):
            raise ValueError("workflow_settings must contain JSON values") from None

    name = f"harbor-{adapter_id.rsplit('.', maxsplit=1)[-1]}"
    artifact_root = f"{HARBOR_ARTIFACT_ROOT}/{name}"
    settings = dict(harness_settings or {})
    config = FabricConfig(
        metadata=MetadataConfig(
            name=name,
            description="NeMo Fabric agent configured through Harbor run inputs.",
        ),
        harness=HarnessConfig(
            adapter_id=adapter_id,
            resolution="preinstalled",
            settings=settings,
        ),
        workflow=(
            WorkflowConfig(
                target_id=workflow_target_id,
                settings=dict(workflow_settings or {}),
            )
            if workflow_target_id is not None
            else None
        ),
        discovery=(
            DiscoveryConfig(local_paths=list(discovery_paths))
            if discovery_paths
            else None
        ),
        runtime=RuntimeConfig(
            input_schema="text",
            output_schema="message",
            artifacts=artifact_root,
            timeout_seconds=timeout_seconds,
            max_turns=max_turns,
        ),
        environment=EnvironmentConfig(
            provider="local",
            workspace=workspace,
            artifacts=artifact_root,
            env=dict(environment_env or {}),
        ),
        instructions=(
            InstructionsConfig(
                system=InstructionConfig(content=system_instruction),
            )
            if system_instruction is not None
            else None
        ),
        tools=(
            ToolsConfig(
                enabled=enabled_tools,
                blocked=list(blocked_tools or []),
                guard=tool_guard,
            )
            if blocked_tools or enabled_tools is not None or tool_guard is not None
            else None
        ),
    )
    if model_config is not None:
        config.models["default"] = _configured_model(
            model_config,
            model_name=model_name,
            model_provider_name=model_provider_name,
            model_settings=model_settings,
            model_base_url=model_base_url,
            model_api_key_env=model_api_key_env,
        )
    elif model_name:
        config.models["default"] = ModelConfig(
            provider=model_provider_name
            if model_provider_name is not None
            else model_provider(model_name),
            model=model_name,
            base_url=model_base_url,
            api_key_env=model_api_key_env,
            settings=dict(model_settings or {}),
        )
    elif model_provider_name is not None:
        raise ValueError("model_provider_name requires model_name")
    elif model_settings is not None:
        raise ValueError("model_settings requires model_name")
    elif model_base_url is not None:
        raise ValueError("model_base_url requires model_name")
    elif model_api_key_env is not None:
        raise ValueError("model_api_key_env requires model_name")
    for role, auxiliary in (auxiliary_models or {}).items():
        if not role.strip() or role == "default":
            raise ValueError(
                "auxiliary model roles must be nonempty and cannot override default"
            )
        config.models[role] = _configured_model(auxiliary)
    for server in mcp_servers:
        if server.transport == "stdio":
            config.add_mcp_server(
                server.name,
                transport="stdio",
                url=cast(str, server.command),
                args=server.args,
                exposure="harness_native",
            )
        else:
            config.add_mcp_server(
                server.name,
                transport=server.transport,
                url=cast(str, server.url),
                exposure="harness_native",
            )
    if telemetry == "relay":
        relay_output = f"{artifact_root}/relay"
        export = relay_export or HarborRelayExportOptions()
        atof_enabled = export.atof.enabled is not False
        config.enable_relay(
            output_dir=relay_output,
            observability=RelayObservabilityConfig(
                atif=RelayAtifConfig(
                    enabled=True,
                    output_directory=relay_output,
                    filename_template="trajectory-{session_id}.atif.json",
                    agent_name=name,
                    include_observed_events=export.atif.include_observed_events,
                    include_llm_requests=export.atif.include_llm_requests,
                ),
                atof=RelayAtofConfig(
                    enabled=atof_enabled,
                    sinks=[
                        RelayAtofFileSinkConfig(
                            output_directory=relay_output,
                            filename="events.atof.jsonl",
                            mode="overwrite",
                        )
                    ]
                    if atof_enabled
                    else None,
                ),
            ),
        )
    return config


def model_provider(model_name: str) -> str:
    """Derive the Fabric provider from Harbor's model identifier."""

    return model_name.split("/", maxsplit=1)[0] if "/" in model_name else "openai"


def fabric_runner_command(
    *,
    fabric_python: str,
    spec_path: str,
    result_path: str,
    path_fallback: str | None = None,
) -> str:
    """Build the sandbox-local runner command.

    ``path_fallback`` is appended to the task's ``PATH``, never prepended. The
    runner starts the adapter host and harness, whose tool subprocesses inherit
    this ``PATH``; a prefix would make the agent's bare ``pip`` or ``python``
    resolve to the runner environment instead of the task's own interpreter.
    Appending still lets Fabric find executables, such as ``nemo-relay``, that
    only the runner environment provides.
    """

    parts = [
        shlex.quote(fabric_python),
        "-m",
        "nemo_fabric.integrations.harbor.runner",
        "--spec",
        shlex.quote(spec_path),
        "--result",
        shlex.quote(result_path),
    ]
    command = " ".join(parts)
    if path_fallback is not None:
        # ${PATH:+...} avoids an empty entry (the working directory) when PATH is unset.
        return f'PATH="${{PATH:+$PATH:}}"{shlex.quote(path_fallback)} {command}'
    return command


def fabric_install_command(*, fabric_python: str, package: str, venv_path: str) -> str:
    """Build a shell-safe pip installation command for one package requirement."""

    if not package.strip():
        raise ValueError("fabric_package must not be empty")
    venv = PurePosixPath(venv_path)
    if not venv.is_absolute() or ".." in venv.parts:
        raise ValueError("fabric_venv_path must be an absolute task-environment path")
    venv_python = venv / "bin" / "python"
    return (
        f"{shlex.quote(fabric_python)} -m venv {shlex.quote(str(venv))} && "
        f"{shlex.quote(str(venv_python))} -m pip install "
        f"--disable-pip-version-check {shlex.quote(package)}"
    )


class RuntimeRequestError(RuntimeError):
    """Bridge execution failure that Harbor records without grading the trial.

    Harbor 0.28 selects its error policy by exception class name.
    """


# Keep the existing ungraded Harbor policy name while exposing a typed public
# exception. configure_eval_scram also excludes all bridge runtime errors from
# retries, including lost/malformed responses whose effects are uncertain.
_HarborEvalScramError = type(
    "RuntimeRequestError",
    (EvalScramError, RuntimeRequestError),
    {"__module__": __name__},
)


def _correlate_eval_error(
    failure: EvalScramFailure, request_id: str
) -> EvalScramFailure:
    if failure.request_id == request_id:
        return failure
    return failure.model_copy(
        update={
            "code": "eval_scram_signal_invalid",
            "reason_code": "notification_correlation_invalid",
            "assessment_status": "error",
            "shutdown_status": "unknown",
        }
    )


def _record_eval_error(context, failure: EvalScramFailure) -> None:
    if context.metadata is None:
        context.metadata = {}
    if not isinstance(context.metadata.get("fabric"), dict):
        context.metadata["fabric"] = {}
    context.metadata["fabric"]["eval_error"] = failure.model_dump(mode="json")


# Harbor 0.28 selects the error policy by the raised class's name and grades
# unknown names. This subclass keeps the public FabricTrajectoryError type but
# is named for RuntimeRequestError's policy, so the trial is not graded.
_UngradedTrajectoryError = type(
    "RuntimeRequestError",
    (FabricTrajectoryError, RuntimeRequestError),
    {
        "__module__": __name__,
        "__qualname__": "_UngradedTrajectoryError",
        "__doc__": "A required-trajectory failure that Harbor does not grade.",
    },
)


def ensure_success(message: str, result: Any) -> None:
    """Raise when a Harbor environment command fails."""

    if getattr(result, "return_code", 1) == 0:
        return
    stdout = getattr(result, "stdout", "")
    stderr = getattr(result, "stderr", "")
    raise RuntimeRequestError(
        f"{message} (exit {result.return_code}): {stderr or stdout}"
    )


def _spec_document(spec: FabricRunPayload) -> str:
    """Serialize the task payload, omitting fields older runners do not accept."""

    document = spec.model_dump(mode="json")
    if document.get("trajectory_retention") == "diagnostic":
        del document["trajectory_retention"]
    return json.dumps(document, indent=2)


def select_trajectory_source(
    adapter_id: str,
    descriptor: Mapping[str, Any] | None,
    telemetry: Literal["none", "relay"] | None,
) -> Literal["relay"]:
    """Choose the telemetry that yields ATIF for a required trajectory, before any trial work."""

    telemetry_metadata = descriptor.get("telemetry") if descriptor else None
    providers = (
        telemetry_metadata.get("providers")
        if isinstance(telemetry_metadata, Mapping)
        else None
    )
    relay = providers.get("relay") if isinstance(providers, Mapping) else None
    outputs = relay.get("outputs") if isinstance(relay, Mapping) else None
    if not isinstance(outputs, list) or "atif" not in outputs:
        raise FabricConfigError(
            f"Adapter {adapter_id} does not declare Relay ATIF output, "
            "so the Harbor bridge cannot produce a required trajectory",
            stage="configuration",
            code="trajectory_unsupported",
        )
    if telemetry == "none":
        raise FabricConfigError(
            "fabric_trajectory.required needs ATIF telemetry, "
            "but fabric_telemetry is 'none'",
            stage="configuration",
            code="trajectory_source_disabled",
        )
    return "relay"


def trajectory_evidence(
    summary: Mapping[str, Any] | None,
    trajectory_path: Path | None,
    *,
    result: RunResult | None = None,
) -> dict[str, Any]:
    """Combine the task-side verdict with Harbor's own validation of the canonical file.

    With ``result``, the verdict counts only when the summary names the same
    runtime, invocation and request, so evidence left by an earlier invocation
    is never accepted for this one.
    """

    block = summary.get("trajectory") if isinstance(summary, Mapping) else None
    if (
        not isinstance(block, Mapping)
        or not isinstance(block.get("status"), str)
        or block["status"] not in {"valid", *TRAJECTORY_CODES}
    ):
        return {
            "status": "missing",
            "code": TRAJECTORY_CODES["missing"],
            "reason": "the task-side runner did not report a trajectory verdict",
        }
    if result is not None and any(
        summary.get(key) != getattr(result, key)
        for key in ("runtime_id", "invocation_id", "request_id")
    ):
        return {
            "status": "missing",
            "code": TRAJECTORY_CODES["missing"],
            "reason": "the telemetry summary belongs to a different invocation",
        }
    evidence = dict(block)
    if evidence["status"] != "valid":
        known = {*TRAJECTORY_CODES.values(), TRAJECTORY_PROMOTION_FAILED}
        code = evidence.get("code")
        if not isinstance(code, str) or code not in known:
            evidence["code"] = TRAJECTORY_CODES[evidence["status"]]
        return evidence

    def invalid(reason: str) -> dict[str, Any]:
        evidence.update(
            status="invalid", code=TRAJECTORY_CODES["invalid"], reason=reason
        )
        return evidence

    if trajectory_path is None or not trajectory_path.is_file():
        return invalid("canonical trajectory.json could not be retrieved")
    try:
        data = trajectory_path.read_bytes()
    except OSError as error:
        return invalid(f"canonical trajectory.json could not be read: {error}")
    canonical = evidence.get("canonical")
    expected = canonical.get("sha256") if isinstance(canonical, Mapping) else None
    if hashlib.sha256(data).hexdigest() != expected:
        return invalid("canonical trajectory.json does not match the validated file")
    from harbor.models.trajectories.trajectory import Trajectory

    try:
        Trajectory.model_validate_json(data)
    except ValueError as error:
        return invalid(f"Harbor rejected the trajectory: {error}")
    evidence["code"] = None
    return evidence


def populate_context_trajectory_evidence(
    context: AgentContext, evidence: Mapping[str, Any] | None, *, required: bool
) -> None:
    """Record the trajectory verdict, including a missing one, in Fabric's metadata."""

    if evidence is None:
        if not required:
            return
        # A runner failure or timeout preempted the trajectory check.
        evidence = {"status": "not_checked", "code": None, "reason": None}
        evidence["required"] = True
    if context.metadata is None:
        context.metadata = {}
    fabric = context.metadata.setdefault("fabric", {})
    if isinstance(fabric, dict):
        fabric["trajectory_evidence"] = dict(evidence)


def raise_run_failure(status: str, error: dict[str, Any] | None) -> NoReturn:
    """Translate execution status, never verifier reward, into Harbor's error path."""
    message = f"NeMo Fabric run failed (status: {status})"
    if error is not None:
        message += f": {error['message']}"
    if status == "cancelled":
        # An invocation outcome must not cancel Harbor's job orchestration.
        # Actual task cancellation still propagates from the awaited operations.
        raise RuntimeRequestError(message)
    if (
        error is not None
        and error.get("code") == "timeout"
        and error.get("stage") == "invoke"
    ):
        from harbor.trial.errors import AgentTimeoutError

        raise AgentTimeoutError(message)
    raise RuntimeRequestError(message)


def _usage_counter(usage: Mapping[str, Any], field: str) -> int | None:
    value = usage.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _inclusive_token_count(
    usage: Mapping[str, Any],
    *,
    primary_field: str,
    included_field: str,
    component_fields: tuple[str, ...],
) -> int | None:
    primary = _usage_counter(usage, primary_field)
    if primary is None:
        return None
    included = usage.get(included_field)
    if included is True:
        return primary
    components = [_usage_counter(usage, field) for field in component_fields]
    if included is False:
        if any(value is None for value in components):
            return None
        return primary + sum(cast(int, value) for value in components)
    if included is None and all(value == 0 for value in components):
        return primary
    return None


def _detailed_token_usage(usage: Mapping[str, Any]) -> Mapping[str, Any] | None:
    metadata = usage.get("metadata")
    if not isinstance(metadata, Mapping):
        return None
    detailed = metadata.get(_DETAILED_TOKEN_USAGE_V1_KEY)
    return detailed if isinstance(detailed, Mapping) else None


def populate_context_from_result(
    context: AgentContext, path: Path
) -> RunResult | FabricRunnerFailure:
    """Validate a downloaded result and copy its summary into Harbor metadata."""

    document = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(document, dict) and "runner_error" in document:
        failure = FabricRunnerFailure.model_validate(document)
        _replace_result_metadata(context, failure.model_dump())
        _clear_accounting(context)
        return failure
    result = RunResult.from_mapping(document)
    mapping = result.to_mapping()
    _replace_result_metadata(
        context,
        {
            "status": mapping["status"],
            "runtime_id": mapping["runtime_id"],
            "invocation_id": mapping["invocation_id"],
            "request_id": mapping["request_id"],
            "harness": mapping["harness"],
            "adapter_id": mapping.get("adapter_id"),
            "artifacts": mapping["artifacts"],
            "telemetry": mapping["telemetry"],
            "error": mapping.get("error"),
            "usage": mapping.get("usage"),
        },
    )
    failure = EvalScramFailure.from_result(result)
    if failure is not None:
        _record_eval_error(context, failure)
    # Fabric results supply Harbor's accounting fields; an unknown dimension
    # clears any value an earlier pass left in the context. ATIF metrics stay
    # separate as evidence with unverified coverage.
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    if result.usage is not None:
        usage = result.usage
        detailed_usage = _detailed_token_usage(usage)
        # Do not mix top-level and detailed counters within one dimension. Any
        # dimension-specific detailed field selects that view, even if incomplete.
        has_detailed_input = detailed_usage is not None and any(
            field in detailed_usage
            for field in (
                "input_tokens",
                "cached_input_tokens",
                "cache_write_input_tokens",
                "input_tokens_include_cache",
            )
        )
        if has_detailed_input:
            input_tokens = _inclusive_token_count(
                cast(Mapping[str, Any], detailed_usage),
                primary_field="input_tokens",
                included_field="input_tokens_include_cache",
                component_fields=("cached_input_tokens", "cache_write_input_tokens"),
            )
            cached_input_tokens = _usage_counter(
                cast(Mapping[str, Any], detailed_usage), "cached_input_tokens"
            )
        else:
            input_tokens = usage.get("input_tokens")
            cached_input_tokens = usage.get("cached_input_tokens")
            includes_cache = usage.get("input_tokens_include_cache")
            if includes_cache is False:
                input_tokens = (
                    input_tokens + cached_input_tokens
                    if input_tokens is not None and cached_input_tokens is not None
                    else None
                )
            elif includes_cache is None and cached_input_tokens != 0:
                # Neither missing cache nor an unspecified convention proves an inclusive total.
                input_tokens = None

        has_detailed_output = detailed_usage is not None and any(
            field in detailed_usage
            for field in (
                "output_tokens",
                "reasoning_tokens",
                "output_tokens_include_reasoning",
            )
        )
        if has_detailed_output:
            output_tokens = _inclusive_token_count(
                cast(Mapping[str, Any], detailed_usage),
                primary_field="output_tokens",
                included_field="output_tokens_include_reasoning",
                component_fields=("reasoning_tokens",),
            )
        else:
            output_tokens = usage.get("output_tokens")
        cost_usd = usage.get("cost_usd")
    context.n_input_tokens = input_tokens
    context.n_cache_tokens = cached_input_tokens
    context.n_output_tokens = output_tokens
    context.cost_usd = cost_usd
    return result


def _replace_result_metadata(context: AgentContext, fields: dict[str, Any]) -> None:
    """Replace one pass's result fields while keeping the bridge's own evidence."""

    if context.metadata is None:
        context.metadata = {}
    previous = context.metadata.get("fabric")
    evidence = (
        {key: previous[key] for key in _BRIDGE_EVIDENCE_KEYS if key in previous}
        if isinstance(previous, dict)
        else {}
    )
    context.metadata["fabric"] = {**fields, **evidence}


def _clear_accounting(context: AgentContext) -> None:
    """Without a Fabric result, no source can vouch for Harbor's accounting fields."""

    context.n_input_tokens = None
    context.n_cache_tokens = None
    context.n_output_tokens = None
    context.cost_usd = None


def populate_context_from_trajectory(context: AgentContext, path: Path) -> None:
    """Validate canonical ATIF with Harbor and keep its totals as separate evidence."""

    if not path.is_file():
        return
    from harbor.models.trajectories.trajectory import Trajectory

    try:
        trajectory = Trajectory.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        _record_host_atif_validation(context, status="failed", error=str(error))
        return
    _record_host_atif_validation(context, status="succeeded")
    metrics = trajectory.final_metrics
    if metrics is None:
        return
    # ATIF totals can cover a different scope (for example subagents) and cache
    # convention than the invocation, so they never fill Harbor's accounting.
    _record_atif_final_metrics(context, metrics.model_dump(mode="json"))


def _record_atif_final_metrics(
    context: AgentContext, final_metrics: dict[str, Any]
) -> None:
    if context.metadata is None:
        context.metadata = {}
    fabric = context.metadata.setdefault("fabric", {})
    if isinstance(fabric, dict):
        fabric["atif_final_metrics"] = {
            "source": "atif",
            "coverage": "unverified",
            "final_metrics": final_metrics,
        }


def _record_host_atif_validation(
    context: AgentContext, *, status: str, error: str | None = None
) -> None:
    if context.metadata is None:
        context.metadata = {}
    fabric = context.metadata.setdefault("fabric", {})
    if isinstance(fabric, dict):
        fabric["harbor_atif_validation"] = {
            "status": status,
            "error": error,
        }


def populate_context_from_telemetry_summary(context: AgentContext, path: Path) -> None:
    """Attach telemetry quality evidence to Fabric's Harbor metadata."""

    if not path.is_file():
        return
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        summary = {
            "status": "failed",
            "error": "telemetry summary could not be loaded",
        }
    if context.metadata is None:
        context.metadata = {}
    fabric = context.metadata.setdefault("fabric", {})
    if isinstance(fabric, dict):
        fabric["telemetry_validation"] = summary
        _apply_trajectory_relocation(fabric, summary)


def _apply_trajectory_relocation(fabric: dict[str, Any], summary: Any) -> None:
    """Point ATIF artifact references at the canonical trajectory after a move.

    The result file keeps the paths the runtime emitted; the summary's
    relocation map is the join between the two. The map is applied only for a
    valid canonical move from this invocation, and only to ATIF references
    that point at the recorded source.
    """

    trajectory = summary.get("trajectory") if isinstance(summary, dict) else None
    if not isinstance(trajectory, dict):
        return
    if any(
        summary.get(key) is None or summary.get(key) != fabric.get(key)
        for key in ("runtime_id", "invocation_id", "request_id")
    ):
        return
    if (
        trajectory.get("status") != "valid"
        or trajectory.get("retention") != "canonical"
    ):
        return
    # One moved source, or the turns of a merged session. Each removed source
    # is rewritten on its own; a retained source keeps its reference.
    source = trajectory.get("source")
    sources = [source] if isinstance(source, dict) else trajectory.get("merged")
    relocated = trajectory.get("relocated")
    if not isinstance(sources, list) or not isinstance(relocated, list):
        return
    canonical = str(TASK_LOGS_DIR / "trajectory.json")
    removed = {
        _posix(item["path"])
        for item in sources
        if isinstance(item, dict)
        and item.get("retained") is False
        and isinstance(item.get("path"), str)
    }
    moved: set[str] = set()
    for move in relocated:
        if (
            not isinstance(move, dict)
            or move.get("to") != canonical
            or not isinstance(move.get("from"), str)
        ):
            continue
        origin = _posix(move["from"])
        # The runner may record host-side source paths; the move is in task paths.
        if origin in removed or any(
            origin.endswith("/" + path.rsplit("/", 1)[-1]) for path in removed
        ):
            moved.add(origin)
    artifacts = fabric.get("artifacts")
    entries = artifacts.get("artifacts") if isinstance(artifacts, dict) else None
    if not moved or not isinstance(entries, list):
        return
    for entry in entries:
        if (
            isinstance(entry, dict)
            and entry.get("kind") == "atif"
            and isinstance(entry.get("path"), str)
            and _posix(entry["path"]) in moved
        ):
            entry["path"] = canonical


def _posix(path: str) -> str:
    """Compare task paths in POSIX form, whatever the host platform wrote."""

    return path.replace("\\", "/")


def _harbor_execution_report():
    """Explicit platform-owner report, captured once per Harbor agent instance."""
    from nemo_fabric_evidence.evidence import ExecutionEvidence, SoftwareEntry
    from nemo_fabric_evidence.metadata import (
        collect_selected,
        observation,
        observed_at,
    )

    report = collect_selected(
        "caller_sdk",
        [
            ("fabric_sdk", "nemo-fabric-runtime", "nemo_fabric.client"),
            (
                "contract",
                "nemo-fabric-evidence",
                "nemo_fabric_evidence.evidence",
            ),
            ("integration", "harbor", "harbor"),
        ],
    )
    # These components are observed by this same initializing process/resolver.
    # No version/path equality inference joins another installation.
    environment = report.software_environments[0]
    environment.participants.append("application")
    if environment.status == "available":
        try:
            from nemo_fabric.client import _native

            version = _native.version() if _native is not None else None
            if not isinstance(version, str):
                version = None
        except Exception:
            version = None
        environment.entries.append(
            SoftwareEntry(
                role="fabric_core",
                kind="component",
                name="nemo-fabric-core",
                version=observation(
                    version,
                    "caller_sdk:native.version",
                    observed_at(),
                    reason="native_core_version_unavailable",
                ),
            )
        )
    return ExecutionEvidence.receive(report.to_mapping(), "caller_sdk")
