#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Minimal NOCA CLI fixture. Persist the approval decision between commands."""

import json
import os
import sys
from pathlib import Path

_, _, directory, cmd, *args = sys.argv
env = os.environ
assert env["NOCA_AGENT_MODELS__DEFAULT__MODEL"] == "test-model"
assert env["NOCA_AGENT_MODELS__DEFAULT__MAX_OUTPUT_TOKENS"] == "512"
assert float(env["NOCA_AGENT_MODELS__DEFAULT__TEMPERATURE"]) == 0
assert env["NOCA_AGENT_MODELS__DEFAULT__API_KEY"] == "model-fixture"
assert env["NOCA_AGENT_SERVICES__AUTH_TOKEN"] == "desktop-fixture"
assert env["NOCA_AGENT_SERVICES__COMPUTER_USE_PORT"] == "9000"
assert "NOCA_AGENT_CONFIG" not in env and "--approve-tools" not in args
if cmd == "config":
    assert args == ["--check"]
    task, data = None, {}
else:
    task = args[args.index("--task-id") + 1]
    path = Path(directory) / task
    if cmd == "run":
        assert "--mode" in args and "sequential" in args
        path.write_text("pending")
    if not path.exists():
        print(
            json.dumps(
                {
                    "command": cmd,
                    "task_id": task,
                    "ok": False,
                    "error": {"code": "task_not_found", "message": "desktop-fixture"},
                }
            )
        )
        sys.exit(4)
    if cmd == "respond":
        assert "--request-id" in args and "q1" in args
        if "--decision" in args:
            path.write_text(args[args.index("--decision") + 1])
        elif "--answer=--approve-tools" in args:
            path.write_text("answered")
    if cmd == "stop":
        path.write_text("stopped")
    if cmd == "resume" and path.read_text() in ("approve", "answered"):
        path.write_text("succeeded")
    state = path.read_text()
    data = {
        "status": state if state in ("succeeded", "stopped") else "awaiting_input",
        "steps": [],
        "final": {"conclusion": "done"} if state == "succeeded" else None,
        "requests": [
            {"id": "q1", "status": "pending", "payload": {"approvals": ["click"]}}
        ]
        if state == "pending"
        else [],
    }
    if state == "succeeded":
        folder = Path(directory) / "workspace" / task / "artifacts"
        folder.mkdir(parents=True, exist_ok=True)
        capture = folder / "window.png"
        capture.write_bytes(b"test image")
        data["steps"] = [{"observations": [{"artifacts": [str(capture), str(path)]}]}]
    if state == "deny":
        data["requests"] = [
            {
                "id": "q1",
                "status": "pending",
                "payload": {"question": "Another window?"},
            }
        ]
    if cmd == "respond":
        data = {"id": "q1", "status": "answered"}
    if cmd == "stop":
        data = {"status": "applied", "task_status": "stopped"}
print(json.dumps({"command": cmd, "task_id": task, "ok": True, "data": data}))
