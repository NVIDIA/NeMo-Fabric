# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the code-review example."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import pytest

from examples.code_review_agent import BASE_DIR
from examples.code_review_agent import __main__ as main_module
from examples.code_review_agent import base_config
from examples.code_review_agent import claude_config
from examples.code_review_agent import cline_config
from examples.code_review_agent import codex_config
from examples.code_review_agent import deepagents_config
from examples.code_review_agent import droid_config
from examples.code_review_agent import freehand_config
from examples.code_review_agent import hermes_config
from examples.code_review_agent import kilo_config
from examples.code_review_agent import kiro_config
from examples.code_review_agent import nooa_config
from examples.code_review_agent import openclaw_config
from examples.code_review_agent import openhands_config
from examples.code_review_agent import pi_config
from examples.code_review_agent import qwen_config
from examples.code_review_agent import with_github_mcp
from examples.code_review_agent import with_native_otel
from examples.code_review_agent import with_opensandbox
from examples.code_review_agent import with_relay
from examples.code_review_agent import with_relay_openinference
from examples.code_review_agent import with_relay_otel
from examples.code_review_agent import with_skill_paths
from nemo_fabric import Fabric
from nemo_fabric import FabricConfig
from nemo_fabric import RunOutput


def test_variant_builders_return_independent_complete_configs():
    base = base_config()
    hermes = hermes_config()
    kilo = kilo_config()
    kiro = kiro_config()
    codex = codex_config()
    claude = claude_config()
    cline = cline_config()
    deepagents = deepagents_config()
    droid = droid_config()
    freehand = freehand_config()
    nooa = nooa_config()
    openclaw = openclaw_config()
    openhands = openhands_config()
    pi = pi_config()
    qwen = qwen_config()

    for config in (
        base,
        hermes,
        kilo,
        kiro,
        codex,
        claude,
        cline,
        deepagents,
        droid,
        freehand,
        nooa,
        openclaw,
        openhands,
        pi,
        qwen,
    ):
        assert isinstance(config, FabricConfig)
        assert config.metadata.name == "code-review-agent"
        assert config.environment is not None
        if config is not kiro:
            assert "default" in config.models

    assert hermes is not base
    assert hermes.harness is not base.harness
    assert codex.harness.adapter_id == "nvidia.fabric.codex"
    assert codex.mcp is None
    assert codex.skills is None
    assert claude is not base
    assert claude.harness is not base.harness
    assert claude.harness.adapter_id == "nvidia.fabric.claude"
    assert claude.models["default"].provider == "anthropic"
    assert claude.models["default"].model == "anthropic/claude-sonnet-4-5"
    assert claude.models["default"].api_key_env == "ANTHROPIC_API_KEY"
    assert claude.mcp is None
    assert claude.skills is None
    assert cline.harness.adapter_id == "nvidia.fabric.cline"
    assert cline.models["default"].provider == "nvidia"
    assert cline.models["default"].api_key_env == "NVIDIA_API_KEY"
    assert cline.skills is not None
    assert cline.skills.paths == ["./skills/code-review"]
    assert cline.tools is not None
    assert cline.tools.enabled == ["read_files", "search_codebase", "skills"]
    assert deepagents is not base
    assert deepagents.harness is not base.harness
    assert deepagents.harness.adapter_id == "nvidia.fabric.langchain.deepagents"
    assert deepagents.mcp is None
    assert deepagents.skills is not None
    assert deepagents.skills.paths == ["./skills/code-review"]
    assert pi is not base
    assert pi.harness is not base.harness
    assert pi.harness.adapter_id == "nvidia.fabric.pi"
    assert pi.models["default"].provider == "nvidia"
    assert pi.models["default"].api_key_env == "NVIDIA_API_KEY"
    assert pi.models["default"].temperature is None
    assert pi.skills is not None
    assert pi.skills.paths == ["./skills/code-review"]
    assert pi.tools is not None
    assert pi.tools.enabled == ["read"]
    assert kilo.harness.adapter_id == "nvidia.fabric.kilo"
    assert kilo.tools is not None
    assert kilo.tools.enabled == ["read", "glob", "grep", "skill"]
    assert kilo.runtime.max_turns == 20
    assert kiro.harness.adapter_id == "nvidia.fabric.kiro"
    assert kiro.models == {}
    assert kiro.instructions is None
    assert kiro.skills is None
    assert kiro.tools is None
    assert qwen.harness.adapter_id == "nvidia.fabric.qwen"
    assert qwen.models["default"].provider == "openai"
    assert qwen.models["default"].api_key_env == "NVIDIA_API_KEY"
    assert qwen.skills is not None
    assert qwen.skills.paths == ["./skills/code-review"]
    assert qwen.tools is not None
    assert qwen.tools.blocked == [
        "exec",
        "run_shell_command",
        "edit",
        "write_file",
        "notebook_edit",
    ]
    assert deepagents.models == pi.models
    assert deepagents.instructions == pi.instructions
    assert deepagents.environment.workspace == pi.environment.workspace
    assert deepagents.tools is None
    assert droid.harness.adapter_id == "nvidia.fabric.droid"
    assert droid.models["default"].provider == "factory"
    assert droid.models["default"].model == "auto"
    assert droid.models["default"].api_key_env == "FACTORY_API_KEY"
    assert droid.skills is not None
    assert droid.skills.paths == ["./skills/code-review"]
    assert droid.tools is not None
    assert droid.tools.enabled == ["Read", "Grep", "Glob"]
    assert nooa.harness is None
    assert nooa.workflow is not None
    assert nooa.workflow.target_id == "nvidia.nooa.coding-agent"
    assert nooa.skills is not None
    assert openclaw.harness.adapter_id == "nvidia.fabric.openclaw"
    assert openclaw.models["default"].provider == "nvidia"
    assert openclaw.models["default"].api_key_env == "NVIDIA_API_KEY"
    assert openclaw.skills is not None
    assert openclaw.skills.paths == ["./skills/code-review"]
    assert openclaw.tools is not None
    assert openclaw.tools.enabled == ["read"]
    assert openhands.harness.adapter_id == "nvidia.fabric.openhands"
    assert openhands.models["default"].provider == "nvidia"
    assert openhands.skills is not None
    assert openhands.skills.paths == ["./skills/code-review"]
    assert openhands.tools is not None
    assert openhands.tools.enabled == ["terminal", "file_editor"]
    assert base.mcp is None
    assert base.skills is not None
    skill_path = BASE_DIR / base.skills.paths[0]
    assert (skill_path / "SKILL.md").is_file()


def test_capability_and_telemetry_variants_do_not_mutate_their_input():
    base = hermes_config()
    variants = (
        with_github_mcp(base),
        with_native_otel(codex_config()),
        with_opensandbox(base),
        with_relay(base),
        with_relay_openinference(base),
        with_relay_otel(base),
    )

    assert base.telemetry is not None
    assert base.telemetry.providers == {}
    assert base.environment is not None
    assert base.environment.provider == "local"
    assert base.mcp is None
    assert all(variant is not base for variant in variants)
    assert variants[0].mcp is not None
    assert variants[0].mcp.servers["github"].exposure == "harness_native"
    assert variants[1].telemetry is not None
    assert "native" in variants[1].telemetry.providers
    assert variants[2].environment is not None
    assert variants[2].environment.provider == "opensandbox"
    assert variants[3].telemetry is not None
    assert "relay" in variants[3].telemetry.providers


def test_skill_path_variants_replace_defaults_without_mutating_their_input():
    base = pi_config()

    without_skills = with_skill_paths(base)
    with_replacements = with_skill_paths(
        base,
        "./skills/code-review",
        "../../tests/fixtures/alternate",
    )

    assert base.skills is not None
    assert base.skills.paths == ["./skills/code-review"]
    assert without_skills.skills is None
    assert with_replacements.skills is not None
    assert with_replacements.skills.paths == [
        "./skills/code-review",
        "../../tests/fixtures/alternate",
    ]


@pytest.mark.usefixtures("nemo_relay")
def test_native_otel_variants_match_adapter_contracts():
    from nemo_relay import plugin

    codex = with_native_otel(codex_config())
    assert codex.telemetry is not None
    codex_config_payload = codex.telemetry.providers["native"].config
    codex_observability = codex_config_payload["components"][0]["config"]
    assert codex_observability["version"] == 1
    assert codex_observability["opentelemetry"]["endpoint"] == (
        "http://localhost:4318/v1/traces"
    )

    deepagents = with_native_otel(deepagents_config())
    assert deepagents.telemetry is not None
    deepagents_config_payload = deepagents.telemetry.providers["native"].config
    assert (
        plugin.validate_exact(deepagents_config_payload)["config"]["diagnostics"] == []
    )

    with pytest.raises(ValueError, match="does not support native OpenTelemetry"):
        with_native_otel(hermes_config())


@pytest.mark.parametrize(
    ("variant", "endpoint_type", "endpoint"),
    [
        (
            with_relay_otel,
            "full",
            "http://localhost:4318/v1/traces",
        ),
        (
            with_relay_openinference,
            "openinference",
            "http://localhost:6006/v1/traces",
        ),
    ],
)
@pytest.mark.usefixtures("nemo_relay")
def test_relay_otel_variants_author_v4_endpoints(
    variant,
    endpoint_type: str,
    endpoint: str,
):
    from nemo_relay import plugin

    config = variant(hermes_config())

    observability = config.to_mapping()["relay"]["observability"]
    assert observability["version"] == 4
    assert "openinference" not in observability
    assert observability["opentelemetry"]["enabled"] is True
    assert observability["opentelemetry"]["endpoints"][0]["type"] == endpoint_type
    assert observability["opentelemetry"]["endpoints"][0]["endpoint"] == endpoint
    plugin_config = {
        "version": 1,
        "components": [
            {
                "kind": "observability",
                "enabled": True,
                "config": observability,
            }
        ],
    }
    assert plugin.validate_exact(plugin_config)["config"]["diagnostics"] == []


def test_variants_plan_from_complete_configs():
    client = Fabric()

    for config in (
        hermes_config(),
        kilo_config(),
        kiro_config(),
        codex_config(),
        claude_config(),
        cline_config(),
        deepagents_config(),
        freehand_config(),
        openclaw_config(),
        openhands_config(),
        pi_config(),
        qwen_config(),
    ):
        plan = client.plan(config, base_dir=BASE_DIR)
        assert plan.base_dir == BASE_DIR
        assert plan.agent_name == "code-review-agent"
        assert plan.adapter.adapter_id == config.harness.adapter_id
        if config.harness.adapter_id == "nvidia.fabric.pi":
            continue
        github_plan = client.plan(with_github_mcp(config), base_dir=BASE_DIR)
        assert "github" in github_plan["capability_plan"]["native"]["mcp_servers"]
        assert "mcp_servers" not in github_plan["capability_plan"]["unsupported"]

    nooa_plan = client.plan(nooa_config(), base_dir=BASE_DIR)
    assert nooa_plan.base_dir == BASE_DIR
    assert nooa_plan.agent_name == "code-review-agent"
    assert nooa_plan.adapter.adapter_id == "nvidia.fabric.nooa"
    assert nooa_plan.config.workflow.target_id == "nvidia.nooa.coding-agent"
    nooa_github_plan = client.plan(with_github_mcp(nooa_config()), base_dir=BASE_DIR)
    assert "github" in nooa_github_plan["capability_plan"]["native"]["mcp_servers"]


def test_example_entrypoint_plans_without_starting_a_runtime():
    variants = (
        ("hermes", "nvidia.fabric.hermes"),
        ("kilo", "nvidia.fabric.kilo"),
        ("kiro", "nvidia.fabric.kiro"),
        ("codex", "nvidia.fabric.codex"),
        ("claude", "nvidia.fabric.claude"),
        ("cline", "nvidia.fabric.cline"),
        ("deepagents", "nvidia.fabric.langchain.deepagents"),
        ("freehand", "nvidia.fabric.freehand"),
        ("nooa", "nvidia.fabric.nooa"),
        ("openclaw", "nvidia.fabric.openclaw"),
        ("openhands", "nvidia.fabric.openhands"),
        ("pi", "nvidia.fabric.pi"),
        ("qwen", "nvidia.fabric.qwen"),
    )
    cases = tuple(
        (
            ["--variant", variant, *(["--relay"] if relay_enabled else [])],
            adapter_id,
            relay_enabled,
        )
        for variant, adapter_id in variants
        for relay_enabled in (False, True)
        if variant
        not in {"cline", "kilo", "kiro", "openclaw", "openhands", "qwen", "freehand"}
        or not relay_enabled
    )

    for options, adapter_id, relay_enabled in cases:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "examples.code_review_agent",
                *options,
                "--plan",
            ],
            cwd=BASE_DIR.parents[1],
            text=True,
            capture_output=True,
            check=False,
        )

        assert completed.returncode == 0, completed.stderr
        plan = json.loads(completed.stdout)
        assert plan["agent_name"] == "code-review-agent"
        assert plan["adapter_descriptor"]["descriptor"]["adapter_id"] == adapter_id
        telemetry_plan = plan.get("telemetry_plan")
        if relay_enabled:
            assert telemetry_plan["relay_enabled"] is True
        else:
            assert telemetry_plan is None


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (
            [],
            {"collect": ["process", "cgroup.cpu", "cgroup.memory", "cgroup.pressure"]},
        ),
        (["--stats", "off"], None),
        (
            ["--stats", "before-after"],
            {"collect": ["process", "cgroup.cpu", "cgroup.memory", "cgroup.pressure"]},
        ),
        (
            ["--stats", "sampled"],
            {
                "collect": [
                    "process",
                    "cgroup.cpu",
                    "cgroup.memory",
                    "cgroup.pressure",
                ],
                "sampling": {"interval_ms": 1000, "max_samples": 10000},
            },
        ),
        (
            [
                "--stats",
                "sampled",
                "--stats-interval-ms",
                "100",
                "--stats-max-samples",
                "2",
            ],
            {
                "collect": [
                    "process",
                    "cgroup.cpu",
                    "cgroup.memory",
                    "cgroup.pressure",
                ],
                "sampling": {"interval_ms": 100, "max_samples": 2},
            },
        ),
    ],
)
def test_stats_options_survive_example_planning(options, expected):
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.code_review_agent",
            "--variant",
            "deepagents",
            *options,
            "--plan",
        ],
        cwd=BASE_DIR.parents[1],
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    plan = json.loads(completed.stdout)
    assert plan["config"]["system_stats"] == expected
    assert "system_stats" not in plan["agent_config"]


@pytest.mark.parametrize(
    "options",
    [
        ["--stats-interval-ms", "100"],
        ["--stats", "off", "--stats-max-samples", "2"],
        ["--stats", "before-after", "--stats-interval-ms", "1000"],
        ["--stats", "sampled", "--stats-interval-ms", "99"],
        ["--stats", "sampled", "--stats-interval-ms", "60001"],
        ["--stats", "sampled", "--stats-max-samples", "1"],
        ["--stats", "sampled", "--stats-max-samples", "100001"],
    ],
)
def test_stats_options_reject_invalid_sampling_before_execution(options):
    completed = subprocess.run(
        [sys.executable, "-m", "examples.code_review_agent", *options, "--plan"],
        cwd=BASE_DIR.parents[1],
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 2
    assert "error:" in completed.stderr
    assert "Traceback" not in completed.stderr


def test_kilo_model_endpoint_overrides_project_into_plan():
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.code_review_agent",
            "--variant",
            "kilo",
            "--model",
            "nvidia/nemotron-3-ultra-550b-a55b",
            "--base-url",
            "http://10.86.19.10:8000/v1",
            "--api-key-env",
            "LOCAL_MODEL_KEY",
            "--allow-insecure-http-model-endpoint",
            "--plan",
        ],
        cwd=BASE_DIR.parents[1],
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    agent_config = json.loads(completed.stdout)["agent_config"]
    assert agent_config["models"]["default"] == {
        "provider": "nvidia",
        "model": "nvidia/nemotron-3-ultra-550b-a55b",
        "api_key_env": "LOCAL_MODEL_KEY",
        "base_url": "http://10.86.19.10:8000/v1",
    }
    assert agent_config["harness"]["settings"] == {
        "allow_insecure_http_model_endpoint": True
    }


def test_kiro_model_override_projects_into_plan():
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.code_review_agent",
            "--variant",
            "kiro",
            "--model",
            "model-b",
            "--plan",
        ],
        cwd=BASE_DIR.parents[1],
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    agent_config = json.loads(completed.stdout)["agent_config"]
    assert agent_config["models"]["default"] == {"provider": "kiro", "model": "model-b"}


@pytest.mark.parametrize(
    ("flag", "value"),
    [("--base-url", "https://example.test/v1"), ("--api-key-env", "CUSTOM_KEY")],
)
def test_kiro_rejects_unsupported_model_flags(flag, value):
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.code_review_agent",
            "--variant",
            "kiro",
            flag,
            value,
            "--plan",
        ],
        cwd=BASE_DIR.parents[1],
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 2
    assert f"{flag} is not supported by the Kiro adapter" in completed.stderr


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--variant", "kilo"], "requires --base-url"),
        (
            ["--variant", "kilo", "--base-url", "http://10.0.0.1/v1"],
            "requires --api-key-env",
        ),
        (
            ["--variant", "pi", "--base-url", "http://10.0.0.1/v1"],
            "requires --variant kilo",
        ),
    ],
)
def test_example_entrypoint_restricts_insecure_http_opt_in(options, message):
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.code_review_agent",
            *options,
            "--allow-insecure-http-model-endpoint",
            "--plan",
        ],
        cwd=BASE_DIR.parents[1],
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 2
    assert message in completed.stderr


@pytest.mark.parametrize(
    ("options", "expected_paths"),
    [
        (["--variant", "pi"], [BASE_DIR / "skills/code-review"]),
        (["--variant", "cline"], [BASE_DIR / "skills/code-review"]),
        (["--variant", "droid"], [BASE_DIR / "skills/code-review"]),
        (["--variant", "cline", "--no-skills"], []),
        (["--variant", "droid", "--no-skills"], []),
        (["--variant", "pi", "--no-skills"], []),
        (["--variant", "deepagents"], [BASE_DIR / "skills/code-review"]),
        (
            [
                "--variant",
                "pi",
                "--skill-path",
                "./skills/code-review",
                "--skill-path",
                "../../tests/fixtures/alternate",
            ],
            [
                BASE_DIR / "skills/code-review",
                BASE_DIR / "../../tests/fixtures/alternate",
            ],
        ),
    ],
)
def test_example_entrypoint_plans_skill_variants(options, expected_paths):
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.code_review_agent",
            *options,
            "--plan",
        ],
        cwd=BASE_DIR.parents[1],
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    agent_config = json.loads(completed.stdout)["agent_config"]
    actual_paths = agent_config.get("skills", {}).get("paths", [])
    assert [Path(path).resolve() for path in actual_paths] == [
        path.resolve() for path in expected_paths
    ]


def test_example_entrypoint_rejects_conflicting_skill_options():
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.code_review_agent",
            "--variant",
            "pi",
            "--skill-path",
            "./skills/code-review",
            "--no-skills",
            "--plan",
        ],
        cwd=BASE_DIR.parents[1],
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 2
    assert "not allowed with argument" in completed.stderr


def test_pi_variant_projects_explicit_skill_and_tool_policy():
    plan = Fabric().plan(pi_config(), base_dir=BASE_DIR)
    agent_config = plan.to_mapping()["agent_config"]

    assert agent_config["skills"] == {
        "paths": [str((BASE_DIR / "skills/code-review").resolve())]
    }
    assert agent_config["tools"] == {"enabled": ["read"]}
    assert plan.config.runtime.input_schema == "text"
    assert plan.config.runtime.output_schema == "message"


def test_cline_variant_projects_explicit_skill_and_tool_policy():
    plan = Fabric().plan(cline_config(), base_dir=BASE_DIR)
    agent_config = plan.to_mapping()["agent_config"]

    assert agent_config["skills"] == {
        "paths": [str((BASE_DIR / "skills/code-review").resolve())]
    }
    assert agent_config["tools"] == {
        "enabled": ["read_files", "search_codebase", "skills"]
    }
    assert plan.config.runtime.input_schema == "text"
    assert plan.config.runtime.output_schema == "message"


def test_droid_variant_projects_explicit_skill_and_tool_policy():
    plan = Fabric().plan(droid_config(), base_dir=BASE_DIR)

    agent_config = plan.to_mapping()["agent_config"]

    assert agent_config["skills"] == {
        "paths": [str((BASE_DIR / "skills/code-review").resolve())]
    }
    assert agent_config["tools"] == {"enabled": ["Read", "Grep", "Glob"]}
    assert plan.config.runtime.input_schema == "text"
    assert plan.config.runtime.output_schema == "message"


def test_kilo_variant_projects_normalized_configuration():
    plan = Fabric().plan(kilo_config(), base_dir=BASE_DIR)
    agent_config = plan.to_mapping()["agent_config"]

    assert agent_config["skills"] == {
        "paths": [str((BASE_DIR / "skills/code-review").resolve())]
    }
    assert agent_config["tools"] == {"enabled": ["read", "glob", "grep", "skill"]}
    assert agent_config["runtime"]["max_turns"] == 20


def test_qwen_variant_projects_explicit_skill_and_tool_policy():
    plan = Fabric().plan(qwen_config(), base_dir=BASE_DIR)
    agent_config = plan.to_mapping()["agent_config"]

    assert agent_config["skills"] == {
        "paths": [str((BASE_DIR / "skills/code-review").resolve())]
    }
    assert agent_config["tools"] == {
        "blocked": [
            "exec",
            "run_shell_command",
            "edit",
            "write_file",
            "notebook_edit",
        ]
    }
    assert plan.config.runtime.input_schema == "text"
    assert plan.config.runtime.output_schema == "message"


@pytest.mark.parametrize("stream", [False, True])
def test_pi_variant_requires_the_relay_extension_for_a_live_run(stream: bool):
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.code_review_agent",
            "--variant",
            "pi",
            "--relay",
            *(["--stream"] if stream else []),
        ],
        cwd=BASE_DIR.parents[1],
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 2
    assert "Pi Relay runs require --pi-relay-extension-path" in completed.stderr


def test_openclaw_variant_rejects_relay_telemetry():
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.code_review_agent",
            "--variant",
            "openclaw",
            "--relay",
        ],
        cwd=BASE_DIR.parents[1],
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 2
    assert "OpenClaw adapter does not support Relay telemetry" in completed.stderr


def test_kilo_variant_rejects_relay_telemetry():
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.code_review_agent",
            "--variant",
            "kilo",
            "--relay",
        ],
        cwd=BASE_DIR.parents[1],
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 2
    assert "Kilo Code adapter does not support Relay telemetry" in completed.stderr


def test_cline_variant_rejects_relay_telemetry():
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.code_review_agent",
            "--variant",
            "cline",
            "--relay",
        ],
        cwd=BASE_DIR.parents[1],
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 2
    assert "Cline adapter does not support Relay telemetry" in completed.stderr


def test_openhands_variant_rejects_relay_telemetry():
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.code_review_agent",
            "--variant",
            "openhands",
            "--relay",
        ],
        cwd=BASE_DIR.parents[1],
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 2
    assert "OpenHands adapter does not support Relay telemetry" in completed.stderr


def test_qwen_variant_rejects_relay_telemetry():
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.code_review_agent",
            "--variant",
            "qwen",
            "--relay",
        ],
        cwd=BASE_DIR.parents[1],
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 2
    assert "Qwen Code adapter does not support Relay telemetry" in completed.stderr


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--stream"], "--stream requires --relay"),
        (
            ["--relay", "--stream", "--plan"],
            "--stream cannot be combined with --plan",
        ),
    ],
)
def test_example_entrypoint_rejects_invalid_stream_options(options, message):
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.code_review_agent",
            *options,
        ],
        cwd=BASE_DIR.parents[1],
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 2
    assert message in completed.stderr


async def test_example_entrypoint_shows_response_after_normalized_output(
    monkeypatch,
    capsys,
):
    result = MagicMock()
    result.output = RunOutput.from_mapping({"response": "visible response"})
    result.to_mapping.return_value = {"output": result.output.to_mapping()}
    mock_fabric = MagicMock()
    mock_fabric.run = AsyncMock(return_value=result)
    monkeypatch.setattr(main_module, "Fabric", lambda: mock_fabric)
    monkeypatch.setattr(
        sys,
        "argv",
        ["code_review_agent", "--show-output", "--input", "review this"],
    )

    await main_module.main()

    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert captured.err == ""
    assert lines[-1] == "visible response"
    assert json.loads("\n".join(lines[:-1])) == {
        "output": {"response": "visible response"}
    }


async def test_openclaw_example_shares_service_and_configures_telegram(
    monkeypatch,
    capsys,
):
    service = MagicMock(service_id="service-1")
    service_context = MagicMock(name="service_context")
    service_context.__aenter__ = AsyncMock(return_value=service)
    service_context.__aexit__ = AsyncMock(return_value=None)

    runtime_contexts = []
    results = []
    for index in range(2):
        result = MagicMock()
        result.to_mapping.return_value = {
            "status": "succeeded",
            "runtime": index,
        }
        results.append(result)
        runtime = MagicMock()
        runtime.invoke = AsyncMock(return_value=result)
        runtime_context = MagicMock(name=f"runtime_context_{index}")
        runtime_context.__aenter__ = AsyncMock(return_value=runtime)
        runtime_context.__aexit__ = AsyncMock(return_value=None)
        runtime_contexts.append(runtime_context)

    mock_fabric = MagicMock()
    mock_fabric.prepare_service = AsyncMock(return_value=service_context)
    mock_fabric.start_runtime = AsyncMock(side_effect=runtime_contexts)
    mock_sleep = AsyncMock()
    monkeypatch.setattr(main_module, "Fabric", lambda: mock_fabric)
    monkeypatch.setattr(
        main_module,
        "asyncio",
        SimpleNamespace(
            create_task=asyncio.create_task,
            gather=asyncio.gather,
            sleep=mock_sleep,
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "code_review_agent",
            "--variant",
            "openclaw",
            "--service",
            "--runtime-count",
            "2",
            "--telegram-token-env",
            "TELEGRAM_BOT_TOKEN",
            "--telegram-allow-from",
            "123456789",
            "--service-duration-seconds",
            "120",
        ],
    )

    await main_module.main()

    captured = capsys.readouterr()
    output = json.loads(captured.out)
    assert captured.err == (
        "OpenClaw Telegram channel is active. You can message the bot while "
        "Fabric runtimes are running or during the service-only interval.\n"
        "NeMo Fabric runtimes stopped. "
        "OpenClaw service service-1 remains active for 120 seconds.\n"
    )
    assert output["service_id"] == "service-1"
    assert len(output["results"]) == 2
    prepared_config = mock_fabric.prepare_service.call_args.args[0]
    assert prepared_config.harness.settings["channel_config"] == {
        "channels": {
            "telegram": {
                "accounts": {
                    "default": {
                        "botToken": {
                            "source": "env",
                            "provider": "default",
                            "id": "TELEGRAM_BOT_TOKEN",
                        },
                        "dmPolicy": "allowlist",
                        "allowFrom": ["123456789"],
                    }
                }
            }
        },
        "bindings": [
            {
                "agentId": "default",
                "match": {"channel": "telegram", "accountId": "default"},
            }
        ],
    }
    assert mock_fabric.start_runtime.await_count == 2
    assert all(
        call.kwargs["service"] is service
        for call in mock_fabric.start_runtime.await_args_list
    )
    mock_sleep.assert_awaited_once_with(120.0)
    service_context.__aexit__.assert_awaited_once()
    for runtime_context in runtime_contexts:
        runtime_context.__aexit__.assert_awaited_once()


async def test_openclaw_example_drains_invocations_before_cancelled_cleanup():
    all_started = asyncio.Event()
    started = 0
    cleaned = 0

    async def invoke(*, input):
        nonlocal cleaned, started
        started += 1
        if started == 2:
            all_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            cleaned += 1

    mock_runtimes = [MagicMock(invoke=AsyncMock(side_effect=invoke)) for _ in range(2)]

    task = asyncio.create_task(main_module._invoke_runtimes(mock_runtimes, "review"))
    await all_started.wait()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert cleaned == 2


@pytest.mark.parametrize(
    "variant_options",
    [
        ["--variant", "nooa"],
        [
            "--variant",
            "pi",
            "--pi-relay-extension-path",
            "/tmp/nemo-relay-pi-extension",
        ],
    ],
)
async def test_example_entrypoint_streams_relay_records_and_terminal_result(
    monkeypatch,
    capsys,
    variant_options: list[str],
):
    result = MagicMock()
    result.output = RunOutput.from_mapping({"response": "streamed response"})
    result.error = None
    result.to_mapping.return_value = {
        "status": "succeeded",
        "output": result.output.to_mapping(),
    }

    stream = MagicMock(name="runtime_stream")
    stream.__aiter__.return_value = iter(
        [
            {"type": "scope_start", "request_id": "request-1"},
            {"type": "scope_end", "request_id": "request-1"},
        ]
    )
    stream.result = AsyncMock(return_value=result)
    runtime = MagicMock()
    runtime.invoke_stream.return_value = stream
    runtime_context = MagicMock(name="runtime_context")
    runtime_context.__aenter__ = AsyncMock(return_value=runtime)
    runtime_context.__aexit__ = AsyncMock(return_value=None)

    mock_fabric = MagicMock()
    mock_fabric.start_runtime = AsyncMock(return_value=runtime_context)
    monkeypatch.setattr(main_module, "Fabric", lambda: mock_fabric)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "code_review_agent",
            *variant_options,
            "--relay",
            "--stream",
            "--show-output",
            "--input",
            "review this",
        ],
    )

    await main_module.main()

    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert captured.err == ""
    assert lines[-1] == "streamed response"
    payload = json.loads("\n".join(lines[:-1]))
    assert len(payload["atof_records"]) == 2
    assert payload["result"]["status"] == "succeeded"
    mock_fabric.start_runtime.assert_awaited_once()
    assert mock_fabric.start_runtime.call_args.kwargs["streaming"] is True
    if "--pi-relay-extension-path" in variant_options:
        started_config = mock_fabric.start_runtime.call_args.args[0]
        assert started_config.harness is not None
        assert started_config.harness.settings["relay_extension_path"] == (
            "/tmp/nemo-relay-pi-extension"
        )
    runtime.invoke_stream.assert_called_once_with(input="review this")
    stream.result.assert_awaited_once_with()
    runtime_context.__aexit__.assert_awaited_once()


def test_strands_variant_projects_read_only_harness_tools():
    from examples.code_review_agent import strands_config

    plan = Fabric().plan(strands_config(), base_dir=BASE_DIR)
    agent_config = plan.to_mapping()["agent_config"]
    assert agent_config["harness"]["settings"]["builtin_tools"] == ["read"]
    assert agent_config["instructions"]["system"]["mode"] == "append"
    assert agent_config.get("tools") is None
    assert agent_config.get("skills") is None


def test_freehand_cli_no_auth_is_explicit_in_execution_plan():
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.code_review_agent",
            "--variant",
            "freehand",
            "--model",
            "fixture-model",
            "--base-url",
            "http://model.example:8000/v1",
            "--model-auth",
            "none",
            "--plan",
        ],
        cwd=BASE_DIR.parents[1],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    model = json.loads(completed.stdout)["agent_config"]["models"]["default"]
    assert model["settings"] == {"auth": "none"}
    assert model.get("api_key_env") is None


@pytest.mark.parametrize(
    "options",
    [
        ["--variant", "hermes", "--model-auth", "none"],
        [
            "--variant",
            "freehand",
            "--model-auth",
            "none",
            "--api-key-env",
            "MODEL_API_KEY",
        ],
    ],
)
def test_model_auth_cli_rejects_unrelated_harnesses_and_conflicting_credentials(
    options,
):
    completed = subprocess.run(
        [sys.executable, "-m", "examples.code_review_agent", *options, "--plan"],
        cwd=BASE_DIR.parents[1],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 2
    assert "error:" in completed.stderr
