# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from sys import platform
from typing import cast

import pytest

import nemo_fabric_adapters.common.relay_hooks as relay_hooks


CLAUDE_EXPECTED_EVENTS = (
    "SessionStart",
    "UserPromptSubmit",
    "UserPromptExpansion",
    "PreToolUse",
    "PostToolUse",
    "PostToolUseFailure",
    "SubagentStart",
    "SubagentStop",
    "Notification",
    "Stop",
    "PreCompact",
    "PostCompact",
    "SessionEnd",
    "StopFailure",
)
CODEX_EXPECTED_EVENTS = (
    "SessionStart",
    "UserPromptSubmit",
    "PreToolUse",
    "PostToolUse",
    "SubagentStart",
    "SubagentStop",
    "Stop",
    "PreCompact",
    "PostCompact",
    "SessionEnd",
    "Interrupt",
)


@pytest.mark.parametrize(
    ("agent", "expected_events"),
    [
        ("claude", CLAUDE_EXPECTED_EVENTS),
        ("codex", CODEX_EXPECTED_EVENTS),
    ],
)
def test_render_relay_hooks_matches_relay_agent_contract(agent, expected_events):
    executable = Path("/opt/nvidia relay/bin/nemo-relay")
    executable_path = str(executable).replace("\\", "/")
    quoted_executable = (
        f'"{executable_path}"' if platform == "win32" else f"'{executable}'"
    )

    hooks = relay_hooks.render_relay_hooks(agent, executable)["hooks"]

    assert tuple(hooks) == expected_events
    assert hooks["SessionStart"] == [
        {
            "hooks": [
                {
                    "type": "command",
                    "command": f"{quoted_executable} hook-forward {agent} --fail-open",
                    "timeout": 45,
                }
            ]
        }
    ]
    expected_matchers = {
        event for event, groups in hooks.items() if groups[0].get("matcher") == "*"
    }
    assert expected_matchers == {
        "PreToolUse",
        "PostToolUse",
    } | ({"PostToolUseFailure"} if agent == "claude" else set())


def test_render_relay_hooks_rejects_unsupported_agent():
    with pytest.raises(ValueError, match="unsupported NeMo Relay hook agent"):
        relay_hooks.render_relay_hooks(
            cast(relay_hooks.RelayHookAgent, "other"),
            Path("nemo-relay"),
        )


@pytest.mark.parametrize(
    ("agent", "expected_executable"),
    [
        ("claude", '"C:/Users/runneradmin/.cargo/bin/nemo-relay.exe"'),
        ("codex", "C:/Users/runneradmin/.cargo/bin/nemo-relay.exe"),
    ],
)
def test_render_relay_hooks_uses_windows_agent_command_format(
    monkeypatch, agent, expected_executable
):
    executable = Path(r"C:\Users\runneradmin\.cargo\bin\nemo-relay.exe")
    monkeypatch.setattr(relay_hooks, "platform", "win32")

    hooks = relay_hooks.render_relay_hooks(agent, executable)["hooks"]

    command = hooks["SessionStart"][0]["hooks"][0]["command"]
    assert command == f"{expected_executable} hook-forward {agent} --fail-open"


@pytest.mark.parametrize("agent", ["claude", "codex"])
def test_render_relay_hooks_enforces_tool_checks_with_delivery_timeout_margin(agent):
    hooks = relay_hooks.render_relay_hooks(agent, Path("nemo-relay"))["hooks"]

    for event, groups in hooks.items():
        command = groups[0]["hooks"][0]
        policy = "--fail-closed" if event == "PreToolUse" else "--fail-open"
        assert command["command"].endswith(f"hook-forward {agent} {policy}")
        if agent == "codex" and event in {"SessionEnd", "Interrupt"}:
            # Codex clamps teardown hooks to 3 seconds; Relay's bundle matches.
            assert command["timeout"] == 3
        else:
            assert command["timeout"] > 35
        assert ("relay_tool_check.py" in command["command"]) == (
            agent == "codex" and event == "PreToolUse"
        )
        if agent == "claude" and event == "PreToolUse":
            assert command["onFailure"] == "block"
        else:
            assert "onFailure" not in command


def test_codex_tool_wrapper_quotes_windows_python_and_relay_paths(monkeypatch):
    monkeypatch.setattr(relay_hooks, "platform", "win32")
    monkeypatch.setattr(
        relay_hooks.sys, "executable", r"C:\Program Files\Python\python.exe"
    )
    monkeypatch.setattr(
        relay_hooks,
        "RELAY_TOOL_CHECK_PATH",
        Path(r"C:\Program Files\Fabric\relay_tool_check.py"),
    )
    hooks = relay_hooks.render_relay_hooks(
        "codex", Path(r"C:\Relay tools\nemo-relay.exe")
    )["hooks"]

    assert hooks["PreToolUse"][0]["hooks"][0]["command"] == (
        '"C:/Program Files/Python/python.exe" -I "C:/Program Files/Fabric/relay_tool_check.py" '
        '"C:/Relay tools/nemo-relay.exe" hook-forward codex --fail-closed'
    )
