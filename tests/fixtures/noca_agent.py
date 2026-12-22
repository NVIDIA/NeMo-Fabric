#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Minimal NOCA CLI fixture. Persist the approval decision between commands."""

import json
import os
import subprocess
import sys
from pathlib import Path


def reject(code):
    print(
        json.dumps(
            {
                "command": cmd,
                "task_id": task,
                "ok": False,
                "error": {"code": code, "message": "desktop-fixture"},
            }
        )
    )
    sys.exit(4)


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
        if task == "slow":
            # A helper inheriting stdout keeps the pipe open even after its parent exits.
            subprocess.run(
                [sys.executable, "-c", "import time; time.sleep(6)"], check=True
            )
        if path.exists():
            reject("task_exists")
        path.write_text("pending")
    if not path.exists():
        reject("task_not_found")
    state = path.read_text()
    if cmd in ("resume", "respond") and state in ("succeeded", "stopped"):
        reject("terminal_task")
    if cmd == "respond":
        request = args[args.index("--request-id") + 1]
        if request == "q1" and state in ("approve", "deny"):
            if args[args.index("--decision") + 1] != state:
                reject("response_conflict")
        elif request == "q1" and state == "pending":
            path.write_text(args[args.index("--decision") + 1])
        elif (
            request == "q2"
            and state == "question"
            and "--answer=--approve-tools" in args
        ):
            path.write_text("answered")
        else:
            reject("stale_request")
    if cmd == "stop":
        path.write_text("stopped")
    if cmd == "resume":
        if state in ("pending", "question"):
            reject("unanswered_input")
        path.write_text("question" if state == "deny" else "succeeded")
    state = path.read_text()
    data = {
        "status": state if state in ("succeeded", "stopped") else "awaiting_input",
        "steps": [],
        "final": {"conclusion": "done"} if state == "succeeded" else None,
        "requests": [
            {
                "id": "q1",
                "kind": "input",
                "status": "pending",
                "payload": {"approvals": ["click"]},
            }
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
    if state == "question":
        data["requests"] = [
            {
                "id": "q2",
                "kind": "input",
                "status": "pending",
                "payload": {"question": "Another window?"},
            }
        ]
    if cmd == "respond":
        data = {"id": request, "status": "answered"}
    if cmd == "stop":
        data = {"status": "applied", "task_status": "stopped"}
    if task == "bad":
        data = json.loads(Path(__file__).with_name("reply.json").read_text())
print(json.dumps({"command": cmd, "task_id": task, "ok": True, "data": data}))
