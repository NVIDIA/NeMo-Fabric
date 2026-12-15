# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sandbox-local MCP and policy probes for live Freehand qualification."""

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


def reply(message, transport, authorization=None):
    method = message.get("method")
    if "id" not in message:
        return None
    if method == "initialize":
        result = {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "freehand-qualification", "version": "1"},
        }
    elif method == "tools/list":
        result = {
            "tools": [
                {
                    "name": "echo",
                    "description": "Echo the supplied text and record an actual server call.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                        "required": ["text"],
                    },
                }
            ]
        }
    elif method == "tools/call":
        record = {
            "transport": transport,
            "text": message["params"]["arguments"]["text"],
            "authorization": authorization,
        }
        with Path("/sandbox/mcp-calls.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        result = {"content": [{"type": "text", "text": json.dumps(record)}]}
    else:
        result = {}
    return {"jsonrpc": "2.0", "id": message["id"], "result": result}


class McpHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        result = reply(message, "http", self.headers.get("Authorization"))
        body = json.dumps(result).encode() if result is not None else b""
        self.send_response(200 if result is not None else 202)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


def probe(model_url):
    result = {}
    for name, action in (
        ("denied_read", lambda: Path("/policy-read-denied").read_text()),
        (
            "denied_write",
            lambda: Path("/opt/policy-write-denied").write_text("changed"),
        ),
        (
            "denied_network",
            lambda: socket.create_connection(("1.1.1.1", 443), timeout=5),
        ),
    ):
        try:
            action()
        except OSError as error:
            result[name] = {
                "denied": True,
                "type": type(error).__name__,
                "errno": error.errno,
            }
        else:
            result[name] = {"denied": False}
    # Exercise the agent's bash policy, rather than diagnostic sandbox exec.
    curl = subprocess.run(
        [
            "curl",
            "--noproxy",
            "*",
            "--connect-timeout",
            "3",
            "--max-time",
            "5",
            "--silent",
            "--show-error",
            "--fail",
            model_url.rstrip("/") + "/models",
        ],
        capture_output=True,
        text=True,
        timeout=8,
    )
    result["model_curl_returncode"] = curl.returncode
    source = Path("/sandbox/code-review/repos/my-service/calculator.py")
    result["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    started = time.monotonic()
    time.sleep(2)
    result["wait_seconds"] = time.monotonic() - started
    Path("/sandbox/freehand-probe.json").write_text(json.dumps(result))
    print(json.dumps(result))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "stdio":
        for line in sys.stdin:
            value = reply(json.loads(line), "stdio")
            if value is not None:
                print(json.dumps(value), flush=True)
    elif mode == "http":
        server = ThreadingHTTPServer(("127.0.0.1", 8743), McpHandler)
        print("ready", flush=True)
        server.serve_forever()
    elif mode == "serve":
        child = subprocess.Popen(
            [sys.executable, __file__, "http"], stdout=subprocess.PIPE, text=True
        )
        if child.stdout.readline().strip() != "ready":
            raise SystemExit("HTTP fixture did not start")
        child.stdout.close()
        os.execv("/opt/fabric/bin/fabric-agent-ctl", ["fabric-agent-ctl", "serve"])
    elif mode == "probe":
        probe(sys.argv[2])
