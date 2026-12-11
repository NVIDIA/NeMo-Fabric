# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete Fabric configs and clone-based variants for the example agent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nemo_fabric import DiscoveryConfig
from nemo_fabric import EnvironmentConfig
from nemo_fabric import FabricConfig
from nemo_fabric import HarnessConfig
from nemo_fabric import InstructionConfig
from nemo_fabric import InstructionsConfig
from nemo_fabric import MetadataConfig
from nemo_fabric import ModelConfig
from nemo_fabric import RelayAtifConfig
from nemo_fabric import RelayAtofConfig
from nemo_fabric import RelayAtofFileSinkConfig
from nemo_fabric import RelayObservabilityConfig
from nemo_fabric import RelayOpenTelemetryConfig
from nemo_fabric import RelayOpenTelemetryEndpointConfig
from nemo_fabric import RuntimeConfig
from nemo_fabric import SkillConfig
from nemo_fabric import TelemetryConfig
from nemo_fabric import ToolsConfig
from nemo_fabric import WorkflowConfig

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE = "./repos/my-service"
SKILL_PATH = "./skills/code-review"
PI_DESCRIPTOR = "../../adapters/typescript/pi/pi.fabric-adapter.json"
CLINE_DESCRIPTOR = "../../adapters/typescript/cline/cline.fabric-adapter.json"
DROID_DESCRIPTOR = "../../adapters/typescript/droid/droid.fabric-adapter.json"
QWEN_DESCRIPTOR = "../../adapters/typescript/qwen/qwen.fabric-adapter.json"
KILO_DESCRIPTOR = "../../adapters/typescript/kilo/kilo.fabric-adapter.json"
STRANDS_DESCRIPTOR = "../../adapters/typescript/strands/strands.fabric-adapter.json"
KIRO_DESCRIPTOR = "../../adapters/typescript/kiro/kiro.fabric-adapter.json"
CODE_REVIEW_INSTRUCTION = (
    "You are a concise code reviewer. Read the relevant workspace files before "
    "reporting correctness risks."
)


def _nvidia_code_review_model() -> ModelConfig:
    """Return the shared NVIDIA model for the Pi and Deep Agents variants."""

    return ModelConfig(
        provider="nvidia",
        model="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        api_key_env="NVIDIA_API_KEY",
        base_url="https://integrate.api.nvidia.com/v1",
    )


def base_config() -> FabricConfig:
    """Return a fresh common code-review config."""

    config = FabricConfig(
        metadata=MetadataConfig(
            name="code-review-agent",
            description="Reviews code changes and summarizes correctness risks.",
        ),
        harness=HarnessConfig(
            adapter_id="nvidia.fabric.hermes",
            resolution="preinstalled",
            settings={},
        ),
        models={
            "default": ModelConfig(
                provider="nvidia",
                model="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
                temperature=0.0,
                api_key_env="NVIDIA_API_KEY",
            )
        },
        runtime=RuntimeConfig(
            input_schema="chat",
            output_schema="message",
            artifacts="./artifacts",
        ),
        environment=EnvironmentConfig(
            provider="local",
            workspace=WORKSPACE,
            artifacts="./artifacts/local",
        ),
        telemetry=TelemetryConfig(),
    )
    config.add_skill_path(SKILL_PATH)
    return config


def freehand_config() -> FabricConfig:
    """Return the buffered Freehand variant with explicit phase-two configuration."""
    return FabricConfig(
        metadata=MetadataConfig(name="code-review-agent"),
        harness=HarnessConfig(
            adapter_id="nvidia.fabric.freehand",
            resolution="preinstalled",
            settings={
                "capture_native_artifacts": True,
                "bash_timeout_s": 30,
                "tool_output_max_chars": 16000,
                "request_max_retries": 1,
                "retry_budget_s": 5,
            },
        ),
        models={
            "default": ModelConfig(
                provider="openai-chat",
                model="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
                base_url="https://integrate.api.nvidia.com/v1",
                api_key_env="NVIDIA_API_KEY",
                max_tokens=4096,
                temperature=0.2,
                top_p=0.9,
            )
        },
        instructions=InstructionsConfig(
            system=InstructionConfig(
                mode="append",
                content=CODE_REVIEW_INSTRUCTION
                + " Do not modify files. Report only evidenced defects against documented requirements.",
            )
        ),
        skills=SkillConfig(paths=[SKILL_PATH]),
        tools=ToolsConfig(enabled=["bash"]),
        runtime=RuntimeConfig(
            max_turns=20, timeout_seconds=120, artifacts="./artifacts"
        ),
        environment=EnvironmentConfig(provider="local", workspace=WORKSPACE),
    )


def hermes_config() -> FabricConfig:
    """Return the complete Hermes variant."""

    config = base_config().model_copy(deep=True)
    config.harness = HarnessConfig(
        adapter_id="nvidia.fabric.hermes",
        resolution="preinstalled",
        settings={
            "max_tokens": 2048,
            "reasoning_config": {"effort": "none"},
        },
    )
    model = config.models["default"]
    assert isinstance(model, ModelConfig)
    model.base_url = "https://integrate.api.nvidia.com/v1"
    config.instructions = InstructionsConfig(
        system=InstructionConfig(
            content="Review the requested files for correctness risks. Read the files with file tools before reviewing. Do not modify files. Cite file and line references for findings; if none are found, say so and identify any test-coverage uncertainty."
        )
    )
    config.tools = ToolsConfig(enabled=["file"])
    config.runtime = RuntimeConfig(
        input_schema="chat",
        output_schema="message",
        artifacts="./artifacts/hermes",
        max_turns=8,
    )
    config.environment = EnvironmentConfig(
        provider="local",
        workspace=WORKSPACE,
        artifacts="./artifacts/hermes",
    )
    return config


def pi_config() -> FabricConfig:
    """Return the complete Pi SDK adapter variant."""

    config = base_config().model_copy(deep=True)
    config.discovery = DiscoveryConfig(local_paths=[PI_DESCRIPTOR])
    config.harness = HarnessConfig(
        adapter_id="nvidia.fabric.pi",
        resolution="preinstalled",
        settings={},
    )
    config.models = {"default": _nvidia_code_review_model()}
    config.instructions = InstructionsConfig(
        system=InstructionConfig(content=CODE_REVIEW_INSTRUCTION)
    )
    config.tools = ToolsConfig(enabled=["read"])
    config.runtime = RuntimeConfig(
        input_schema="text",
        output_schema="message",
        artifacts="./artifacts/pi",
    )
    config.environment = EnvironmentConfig(
        provider="local",
        workspace=WORKSPACE,
        artifacts="./artifacts/pi",
    )
    return config


def kilo_config() -> FabricConfig:
    """Return the complete Kilo Code SDK adapter variant."""

    config = base_config().model_copy(deep=True)
    config.discovery = DiscoveryConfig(local_paths=[KILO_DESCRIPTOR])
    config.harness = HarnessConfig(
        adapter_id="nvidia.fabric.kilo",
        resolution="preinstalled",
        settings={},
    )
    config.models = {"default": _nvidia_code_review_model()}
    config.instructions = InstructionsConfig(
        system=InstructionConfig(content=CODE_REVIEW_INSTRUCTION)
    )
    config.tools = ToolsConfig(enabled=["read", "glob", "grep", "skill"])
    config.runtime = RuntimeConfig(
        input_schema="text",
        output_schema="message",
        artifacts="./artifacts/kilo",
        max_turns=20,
    )
    config.environment = EnvironmentConfig(
        provider="local",
        workspace=WORKSPACE,
        artifacts="./artifacts/kilo",
    )
    return config


def cline_config() -> FabricConfig:
    """Return the complete Cline SDK adapter variant."""

    config = base_config().model_copy(deep=True)
    config.discovery = DiscoveryConfig(local_paths=[CLINE_DESCRIPTOR])
    config.harness = HarnessConfig(
        adapter_id="nvidia.fabric.cline",
        resolution="preinstalled",
        settings={},
    )
    config.models = {"default": _nvidia_code_review_model()}
    config.instructions = InstructionsConfig(
        system=InstructionConfig(content=CODE_REVIEW_INSTRUCTION)
    )
    config.tools = ToolsConfig(enabled=["read_files", "search_codebase", "skills"])
    config.runtime = RuntimeConfig(
        input_schema="text",
        output_schema="message",
        artifacts="./artifacts/cline",
    )
    config.environment = EnvironmentConfig(
        provider="local",
        workspace=WORKSPACE,
        artifacts="./artifacts/cline",
    )
    return config


def droid_config() -> FabricConfig:
    """Return the complete Factory Droid SDK adapter variant."""

    config = base_config().model_copy(deep=True)
    config.discovery = DiscoveryConfig(local_paths=[DROID_DESCRIPTOR])
    config.harness = HarnessConfig(
        adapter_id="nvidia.fabric.droid",
        resolution="preinstalled",
        settings={},
    )
    config.models = {
        "default": ModelConfig(
            provider="factory",
            model="auto",
            api_key_env="FACTORY_API_KEY",
        )
    }
    config.instructions = InstructionsConfig(
        system=InstructionConfig(content=CODE_REVIEW_INSTRUCTION, mode="append")
    )
    config.tools = ToolsConfig(enabled=["Read", "Grep", "Glob"])
    config.runtime = RuntimeConfig(
        input_schema="text",
        output_schema="message",
        artifacts="./artifacts/droid",
    )
    config.environment = EnvironmentConfig(
        provider="local",
        workspace=WORKSPACE,
        artifacts="./artifacts/droid",
    )
    return config


def kiro_config() -> FabricConfig:
    """Return the Kiro ACP adapter variant."""

    config = base_config().model_copy(deep=True)
    config.discovery = DiscoveryConfig(local_paths=[KIRO_DESCRIPTOR])
    config.harness = HarnessConfig(
        adapter_id="nvidia.fabric.kiro",
        resolution="preinstalled",
        settings={"permission_mode": "allow_once"},
    )
    config.models = {}
    config.instructions = None
    config.tools = None
    config.skills = None
    config.runtime = RuntimeConfig(
        input_schema="text",
        output_schema="message",
        artifacts="./artifacts/kiro",
    )
    config.environment = EnvironmentConfig(
        provider="local",
        workspace=WORKSPACE,
        artifacts="./artifacts/kiro",
    )
    return config


def strands_config() -> FabricConfig:
    """Return the standard Strands harness through the shared ACP runner."""
    config = kiro_config()
    config.discovery = DiscoveryConfig(local_paths=[STRANDS_DESCRIPTOR])
    config.harness = HarnessConfig(
        adapter_id="nvidia.fabric.strands",
        resolution="preinstalled",
        settings={"builtin_tools": ["read"]},
    )
    config.models = {"default": _nvidia_code_review_model()}
    config.instructions = InstructionsConfig(
        system=InstructionConfig(mode="append", content=CODE_REVIEW_INSTRUCTION)
    )
    config.runtime.artifacts = "./artifacts/strands"
    config.environment.artifacts = "./artifacts/strands"
    return config


def qwen_config() -> FabricConfig:
    """Return the direct Qwen Code SDK adapter variant."""

    config = base_config().model_copy(deep=True)
    config.discovery = DiscoveryConfig(local_paths=[QWEN_DESCRIPTOR])
    config.harness = HarnessConfig(
        adapter_id="nvidia.fabric.qwen",
        resolution="preinstalled",
        settings={"permission_mode": "default"},
    )
    config.models = {
        "default": ModelConfig(
            provider="openai",
            model="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
            api_key_env="NVIDIA_API_KEY",
            base_url="https://integrate.api.nvidia.com/v1",
        )
    }
    config.instructions = InstructionsConfig(
        system=InstructionConfig(content=CODE_REVIEW_INSTRUCTION, mode="append")
    )
    config.tools = ToolsConfig(
        blocked=["exec", "run_shell_command", "edit", "write_file", "notebook_edit"]
    )
    config.runtime = RuntimeConfig(
        input_schema="text", output_schema="message", artifacts="./artifacts/qwen"
    )
    config.environment = EnvironmentConfig(
        provider="local", workspace=WORKSPACE, artifacts="./artifacts/qwen"
    )
    return config


def codex_config() -> FabricConfig:
    """Return the complete Codex SDK variant without inherited capabilities."""

    config = base_config().model_copy(deep=True)
    config.harness = HarnessConfig(
        adapter_id="nvidia.fabric.codex",
        resolution="preinstalled",
        settings={
            "sandbox": "workspace-write",
            "reasoning_effort": "high",
        },
    )
    config.models = {"default": ModelConfig(provider="openai", model="openai/gpt-5.4")}
    config.runtime = RuntimeConfig(
        input_schema="text",
        output_schema="message",
        artifacts="./artifacts/codex",
    )
    config.environment = EnvironmentConfig(
        provider="local",
        workspace=WORKSPACE,
        artifacts="./artifacts/codex",
    )
    config.remove_skill_path(SKILL_PATH)
    return config


def deepagents_config() -> FabricConfig:
    """Return the complete LangChain Deep Agents variant."""

    config = base_config().model_copy(deep=True)
    config.models = {"default": _nvidia_code_review_model()}
    config.harness = HarnessConfig(
        adapter_id="nvidia.fabric.langchain.deepagents",
        resolution="preinstalled",
        settings={},
    )
    config.instructions = InstructionsConfig(
        system=InstructionConfig(content=CODE_REVIEW_INSTRUCTION)
    )
    config.runtime = RuntimeConfig(
        input_schema="chat",
        output_schema="message",
        artifacts="./artifacts/deepagents",
    )
    config.environment = EnvironmentConfig(
        provider="local",
        workspace=WORKSPACE,
        artifacts="./artifacts/deepagents",
    )
    return config


def openhands_config() -> FabricConfig:
    """Return the complete OpenHands SDK adapter variant."""

    config = base_config().model_copy(deep=True)
    config.harness = HarnessConfig(
        adapter_id="nvidia.fabric.openhands",
        resolution="preinstalled",
        settings={},
    )
    config.models = {"default": _nvidia_code_review_model()}
    config.instructions = InstructionsConfig(
        system=InstructionConfig(content=CODE_REVIEW_INSTRUCTION, mode="append")
    )
    config.tools = ToolsConfig(enabled=["terminal", "file_editor"])
    config.runtime = RuntimeConfig(
        input_schema="text",
        output_schema="message",
        artifacts="./artifacts/openhands",
        max_turns=20,
    )
    config.environment = EnvironmentConfig(
        provider="local",
        workspace=WORKSPACE,
        artifacts="./artifacts/openhands",
    )
    return config


def claude_config() -> FabricConfig:
    """Return the complete Claude adapter variant.

    The Claude adapter reads the working directory from ``environment.workspace``
    and reads portable instructions from ``FabricConfig.instructions.system``.
    Claude-specific controls such as ``permission_mode`` stay in
    ``harness.settings``.
    """

    config = base_config().model_copy(deep=True)
    config.harness = HarnessConfig(
        adapter_id="nvidia.fabric.claude",
        resolution="preinstalled",
        settings={
            "permission_mode": "dontAsk",
        },
    )
    config.instructions = InstructionsConfig(
        system=InstructionConfig(
            content=(
                "You are a concise code reviewer. Point out correctness bugs and risks."
            )
        )
    )
    config.models = {
        "default": ModelConfig(
            provider="anthropic",
            model="anthropic/claude-sonnet-4-5",
            api_key_env="ANTHROPIC_API_KEY",
        )
    }
    config.runtime = RuntimeConfig(
        input_schema="chat",
        output_schema="message",
        artifacts="./artifacts/claude",
    )
    config.environment = EnvironmentConfig(
        provider="local",
        workspace=WORKSPACE,
        artifacts="./artifacts/claude",
    )
    config.remove_skill_path(SKILL_PATH)
    return config


def nooa_config() -> FabricConfig:
    """Return the complete OO Agents CodingAgent variant."""

    config = base_config().model_copy(deep=True)
    config.workflow = WorkflowConfig(
        target_id="nvidia.nooa.coding-agent",
        settings={},
    )
    config.harness = None
    model = config.models["default"]
    assert isinstance(model, ModelConfig)
    model.base_url = "https://integrate.api.nvidia.com/v1"
    config.instructions = InstructionsConfig(
        system=InstructionConfig(
            content=(
                "Review the requested workspace changes. Prioritize correctness, "
                "security, and missing tests, and cite relevant files."
            )
        )
    )
    config.runtime = RuntimeConfig(
        input_schema="text",
        output_schema="message",
        artifacts="./artifacts/nooa",
    )
    config.environment = EnvironmentConfig(
        provider="local",
        workspace=WORKSPACE,
        artifacts="./artifacts/nooa",
    )
    return config


def openclaw_config() -> FabricConfig:
    """Return the complete OpenClaw adapter variant."""

    config = base_config().model_copy(deep=True)
    config.harness = HarnessConfig(
        adapter_id="nvidia.fabric.openclaw",
        resolution="preinstalled",
        settings={},
    )
    config.models = {"default": _nvidia_code_review_model()}
    config.instructions = InstructionsConfig(
        system=InstructionConfig(content=CODE_REVIEW_INSTRUCTION)
    )
    config.tools = ToolsConfig(enabled=["read"])
    config.runtime = RuntimeConfig(
        input_schema="text",
        output_schema="message",
        artifacts="./artifacts/openclaw",
    )
    config.environment = EnvironmentConfig(
        provider="local",
        workspace=WORKSPACE,
        artifacts="./artifacts/openclaw",
    )
    return config


def with_opensandbox(base: FabricConfig) -> FabricConfig:
    """Return a copy configured for an externally controlled OpenSandbox."""

    config = base.model_copy(deep=True)
    config.environment = EnvironmentConfig(
        provider="opensandbox",
        control_location="external_control",
        workspace="/workspace",
        artifacts="/workspace/artifacts",
        metadata={
            "server_url": "http://127.0.0.1:8080",
            "image": "nvcr.io/nvidia/nemo/fabric-hermes:latest",
        },
    )
    return config


def with_github_mcp(base: FabricConfig) -> FabricConfig:
    """Return a copy that maps GitHub MCP into the selected harness."""

    config = base.model_copy(deep=True)
    config.add_mcp_server(
        "github",
        transport="streamable-http",
        url="${GITHUB_MCP_URL}",
        exposure="harness_native",
    )
    return config


def with_skill_paths(base: FabricConfig, *paths: str | Path) -> FabricConfig:
    """Return a copy whose skill paths replace the variant defaults."""

    config = base.model_copy(deep=True)
    for path in list(config.skills.paths if config.skills else []):
        config.remove_skill_path(path)
    for path in paths:
        config.add_skill_path(path)
    return config


def with_relay(base: FabricConfig) -> FabricConfig:
    """Return a copy with Relay ATOF and ATIF telemetry enabled."""

    config = base.model_copy(deep=True)
    config.enable_relay(
        output_dir="./artifacts/relay",
        observability=RelayObservabilityConfig(
            atif=RelayAtifConfig(
                enabled=True,
                output_directory="./artifacts/relay",
                filename_template="trajectory-{session_id}.atif.json",
                agent_name="code-review-agent",
                agent_version="fabric-sdk-example",
            ),
            atof=RelayAtofConfig(
                enabled=True,
                sinks=[
                    RelayAtofFileSinkConfig(
                        output_directory="./artifacts/relay",
                        filename="events.atof.jsonl",
                        mode="overwrite",
                    )
                ],
            ),
        ),
    )
    return config


def with_relay_otel(base: FabricConfig) -> FabricConfig:
    """Return a copy with Relay OpenTelemetry export enabled."""

    config = base.model_copy(deep=True)
    config.enable_relay(
        output_dir="./artifacts/relay-otel",
        observability=RelayObservabilityConfig(
            opentelemetry=RelayOpenTelemetryConfig(
                enabled=True,
                endpoints=[
                    RelayOpenTelemetryEndpointConfig(
                        type="full",
                        transport="http_binary",
                        endpoint="http://localhost:4318/v1/traces",
                        service_name="code-review-agent",
                        service_namespace="fabric",
                        service_version="fabric-sdk-example",
                        timeout_millis=3000,
                        resource_attributes={"deployment.environment": "dev"},
                    )
                ],
            ),
        ),
    )
    return config


def with_relay_openinference(base: FabricConfig) -> FabricConfig:
    """Return a copy with Relay OpenInference export enabled."""

    config = with_relay(base)
    assert config.telemetry is not None
    assert config.relay is not None
    relay = config.relay
    assert not isinstance(relay, dict)
    assert relay.observability is not None
    observability = relay.observability
    assert not isinstance(observability, dict)

    relay.output_dir = "./artifacts/relay-openinference"
    observability.opentelemetry = RelayOpenTelemetryConfig(
        enabled=True,
        endpoints=[
            RelayOpenTelemetryEndpointConfig(
                type="openinference",
                transport="http_binary",
                endpoint="http://localhost:6006/v1/traces",
            )
        ],
    )
    if isinstance(observability.atif, RelayAtifConfig):
        observability.atif.output_directory = "./artifacts/relay-openinference"
    if isinstance(observability.atof, RelayAtofConfig):
        for sink in observability.atof.sinks or []:
            if isinstance(sink, RelayAtofFileSinkConfig):
                sink.output_directory = "./artifacts/relay-openinference"
    return config


def with_native_otel(base: FabricConfig) -> FabricConfig:
    """Return a copy with adapter-native OpenTelemetry enabled."""

    config = base.model_copy(deep=True)
    adapter_id = config.harness.adapter_id
    observability: dict[str, Any]
    if adapter_id == "nvidia.fabric.codex":
        observability = {
            "version": 1,
            "opentelemetry": {
                "enabled": True,
                "transport": "http_binary",
                "endpoint": "http://localhost:4318/v1/traces",
                "resource_attributes": {"deployment.environment": "dev"},
            },
        }
    elif adapter_id == "nvidia.fabric.langchain.deepagents":
        observability = {
            "version": 4,
            "opentelemetry": {
                "enabled": True,
                "endpoints": [
                    {
                        "type": "full",
                        "transport": "http_binary",
                        "endpoint": "http://localhost:4318/v1/traces",
                        "resource_attributes": {"deployment.environment": "dev"},
                    }
                ],
            },
        }
    else:
        raise ValueError(
            f"adapter {adapter_id!r} does not support native OpenTelemetry"
        )

    config.telemetry = TelemetryConfig(
        providers={
            "native": {
                "config": {
                    "version": 1,
                    "components": [
                        {
                            "kind": "observability",
                            "enabled": True,
                            "config": observability,
                        },
                    ],
                },
            }
        },
    )
    return config
