# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise NeMo Fabric's generated hooks with the released Relay CLI."""

import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess

import pytest
import tomli_w

from nemo_fabric_adapters.common.relay_hooks import render_relay_hooks
from nemo_fabric_adapters.common.relay_gateway import (
    RelayGatewayLaunch,
    find_available_tcp_port,
    relay_cli_contract,
    start_relay_gateway,
    stop_relay_gateway,
)


@pytest.fixture
def relay_cli(tmp_path, monkeypatch):
    executable = shutil.which("nemo-relay")
    if executable is None:
        pytest.skip("NeMo Relay CLI is not installed")
    # Keep hook identity, plugin discovery, and state separate from the host.
    for name, directory in {
        "HOME": "home",
        "XDG_CONFIG_HOME": "config",
        "XDG_STATE_HOME": "state",
        "XDG_CACHE_HOME": "cache",
    }.items():
        path = tmp_path / directory
        path.mkdir()
        monkeypatch.setenv(name, str(path))
    monkeypatch.setenv("NEMO_RELAY_CONFIG_SCOPE", "user")
    monkeypatch.delenv("NEMO_RELAY_TRANSPARENT_RUN", raising=False)
    return Path(executable), relay_cli_contract(Path(executable))


def run_generated_hook(executable, agent, event, gateway_url, tmp_path):
    hook = render_relay_hooks(agent, executable)["hooks"][event][0]["hooks"][0]
    return subprocess.run(
        shlex.split(hook["command"]),
        input=json.dumps(
            {
                "hook_event_name": event,
                "session_id": f"fabric-hook-policy-{agent}",
                "cwd": str(tmp_path),
                "prompt": "hook policy test",
                "tool_name": "Read",
                "tool_use_id": "fabric-hook-read",
                "tool_input": {"file_path": "README.md"},
                "tool_response": "test result",
            }
        ),
        env={**os.environ, "NEMO_RELAY_GATEWAY_URL": gateway_url},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=hook["timeout"],
        check=False,
    )


@pytest.mark.parametrize("agent", ["claude", "codex"])
@pytest.mark.parametrize(
    ("event", "expected_status"),
    [("PreToolUse", 2), ("PostToolUse", 0), ("SessionStart", 0)],
)
def test_generated_hook_delivery_failure_policy(
    tmp_path, relay_cli, agent, event, expected_status
):
    executable, _contract = relay_cli
    # A bound socket without a listener rejects connections and reserves the port.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        completed = run_generated_hook(
            executable, agent, event, f"http://127.0.0.1:{port}", tmp_path
        )

    assert completed.returncode == expected_status
    if agent == "codex" and event == "PreToolUse" and expected_status == 2:
        assert completed.stderr.strip(), "Codex requires a nonempty blocking reason"


@pytest.mark.parametrize("agent", ["claude", "codex"])
def test_generated_hooks_deliver_to_live_gateway(tmp_path, relay_cli, agent):
    executable, _contract = relay_cli
    output = tmp_path / "telemetry"
    config = tmp_path / "plugins.toml"
    config.write_text(
        tomli_w.dumps(
            {
                "version": 1,
                "components": [
                    {
                        "kind": "observability",
                        "enabled": True,
                        "config": {
                            "version": 4,
                            "atof": {
                                "enabled": True,
                                "sinks": [
                                    {
                                        "type": "file",
                                        "output_directory": str(output),
                                        "filename": "events.jsonl",
                                    }
                                ],
                            },
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    port = find_available_tcp_port()
    url = f"http://127.0.0.1:{port}"
    process = start_relay_gateway(
        launch=RelayGatewayLaunch(
            executable=executable,
            config_path=config,
            bind=f"127.0.0.1:{port}",
            url=url,
            log_path=tmp_path / "gateway.log",
        ),
        cwd=tmp_path,
    )
    failure_event = "StopFailure" if agent == "claude" else "Interrupt"
    try:
        # A completed turn, then a failed turn, then a turn that is still open
        # when the session ends. Each terminal hook must close its own turn.
        for event in (
            "SessionStart",
            "UserPromptSubmit",
            "PreToolUse",
            "PostToolUse",
            "Stop",
            "UserPromptSubmit",
            failure_event,
            "UserPromptSubmit",
            "SessionEnd",
        ):
            completed = run_generated_hook(executable, agent, event, url, tmp_path)
            assert completed.returncode == 0
            if event == "SessionStart":
                response = json.loads(completed.stdout)
                assert response == ({"continue": True} if agent == "claude" else {})
    finally:
        stop_relay_gateway(process)

    records = [
        json.loads(line)
        for path in output.rglob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert records, "The generated hooks did not produce any ATOF records"
    assert f"fabric-hook-policy-{agent}" in json.dumps(records)

    def status(record):
        data = record.get("data")
        return data.get("status") if isinstance(data, dict) else None

    def turn_end_statuses(hook_event):
        return [
            status(record)
            for record in records
            if record.get("kind") == "scope"
            and (record.get("metadata") or {}).get("nemo_relay_scope_role") == "turn"
            and (record.get("metadata") or {}).get("hook_event_name") == hook_event
        ]

    # The failure hook closes the active turn as an error.
    assert "error" in turn_end_statuses(failure_event)
    # SessionEnd closes the turn that never received Stop.
    closed_by_session_end = [
        record
        for record in records
        if record.get("kind") == "scope" and status(record) == "closed_by_agent_end"
    ]
    assert closed_by_session_end, "SessionEnd did not close the open turn"
    # Without SessionEnd, gateway shutdown closes the open turn instead.
    assert not [record for record in records if status(record) == "gateway_shutdown"]
