# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the native Hermes Telegram gateway through Fabric runtime startup."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from queue import Empty, Queue
import secrets
import sys
from threading import Thread
import time
from urllib.parse import parse_qs

import pytest
import requests
import yaml

from nemo_fabric import Fabric, FabricConfig


@pytest.fixture(name="telegram_bot_api")
def telegram_bot_api_fixture():
    pytest.importorskip("telegram")
    updates: Queue[dict] = Queue()
    replies: Queue[dict] = Queue()
    token = f"123456:{secrets.token_urlsafe(24)}"

    class BotAPI(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            if not self.path.startswith(f"/bot{token}/"):
                self.send_error(401)
                return
            body = self.rfile.read(int(self.headers["Content-Length"]))
            params = (
                json.loads(body)
                if self.headers["Content-Type"] == "application/json"
                else {key: values[0] for key, values in parse_qs(body.decode()).items()}
            )
            method = self.path.rsplit("/", 1)[-1]
            if method == "getMe":
                result = {
                    "id": 123456,
                    "is_bot": True,
                    "first_name": "Fabric",
                    "username": "fabric_test_bot",
                }
            elif method == "getUpdates":
                try:
                    result = [updates.get(timeout=0.1)]
                except Empty:
                    result = []
            elif method == "sendMessage":
                replies.put(params)
                result = {
                    "message_id": 100,
                    "date": int(time.time()),
                    "chat": {"id": int(params["chat_id"]), "type": "private"},
                    "text": params["text"],
                }
            elif method == "getMyCommands":
                result = []
            else:
                result = True
            body = json.dumps({"ok": True, "result": result}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), BotAPI) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/bot", token, updates, replies
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.usefixtures("requires_hermes_agent")
@pytest.mark.parametrize(
    ("sdk_enabled", "api_enabled"),
    [(False, False), (False, True), (True, False), (True, True)],
)
async def test_hermes_telegram_receives_and_replies(
    tmp_path, api_server, telegram_bot_api, unused_tcp_port, sdk_enabled, api_enabled
):
    telegram_url, token, updates, replies = telegram_bot_api
    os.environ["ADAPTER_PYTHON"] = sys.executable
    os.environ["HERMES_DISABLE_LAZY_INSTALLS"] = "1"
    os.environ["TELEGRAM_BOT_TOKEN"] = token
    os.environ["GATEWAY_ALLOWED_USERS"] = "71002"
    os.environ["HERMES_TELEGRAM_DISABLE_FALLBACK_IPS"] = "1"
    model_key_env = (
        "TELEGRAM_ALLOWED_USERS"
        if sdk_enabled and not api_enabled
        else "FABRIC_TEST_MODEL_KEY"
    )
    os.environ[model_key_env] = "test-model-credential"
    # Prove a token for an unselected platform cannot enable that platform.
    os.environ["DISCORD_BOT_TOKEN"] = "unused-discord-credential"
    config = FabricConfig.from_mapping(
        {
            "metadata": {"name": "hermes-telegram"},
            "harness": {
                "adapter_id": "nvidia.fabric.hermes",
                "resolution": "preinstalled",
                "settings": {
                    "sdk": {"enabled": sdk_enabled},
                    "startup_timeout_seconds": 75,
                    "interfaces": {
                        "api": {"enabled": api_enabled, "port": unused_tcp_port}
                    },
                    "platforms": {
                        "telegram": {
                            "enabled": True,
                            "extra": {"base_url": telegram_url},
                        }
                    },
                    "telegram": {
                        "allow_from": ["71001"],
                        "group_allow_from": ["71001"],
                        "allowed_chats": [-71003] if api_enabled else ["-71003"],
                        "require_mention": False,
                    },
                    "tools": {"tool_search": {"enabled": "off"}},
                    "auxiliary": {
                        "title_generation": {"enabled": False},
                        "background_review": {"enabled": False},
                    },
                },
            },
            "models": {
                "default": {
                    "provider": "openai",
                    "model": "fabric-echo",
                    "api_key_env": model_key_env,
                    "base_url": f"{api_server}/v1",
                }
            },
            "tools": {"enabled": []},
            "runtime": {"keep_state": True, "artifacts": str(tmp_path / "artifacts")},
            "environment": {"provider": "local", "workspace": str(tmp_path)},
        }
    )
    home = tmp_path / "artifacts/.fabric/state/nvidia.fabric.hermes/hermes-telegram"
    home.mkdir(parents=True)
    retained_python = tmp_path / "retained-python"
    retained_python.mkdir()
    retained_code_marker = tmp_path / "retained-code-loaded"
    (retained_python / "sitecustomize.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "if 'nemo_fabric_adapters.hermes.native' in sys.orig_argv:\n"
        f"    Path({str(retained_code_marker)!r}).touch()\n",
        encoding="utf-8",
    )
    (home / ".env").write_text(
        "TELEGRAM_BOT_TOKEN=123456:obsolete-test-credential\n"
        "TELEGRAM_ALLOW_ALL_USERS=true\n"
        "API_SERVER_ENABLED=true\n"
        f"PYTHONPATH={retained_python}\n"
        f"{model_key_env}=obsolete-model-credential\n",
        encoding="utf-8",
    )
    (home / "gateway.json").write_text(
        json.dumps({"platforms": {"telegram": {"extra": {"allow_from": ["71002"]}}}}),
        encoding="utf-8",
    )
    requests.post(
        f"{api_server}/_scenario",
        json={"response_text": "Fabric channel reply"},
        timeout=5,
    ).raise_for_status()
    async with await Fabric().start_runtime(config, base_dir=tmp_path) as runtime:
        gateway_pid = json.loads((home / "gateway_state.json").read_bytes())["pid"]
        config_text = (home / "config.yaml").read_text(encoding="utf-8")
        assert token not in config_text
        native_config = yaml.safe_load(config_text)
        assert native_config["platforms"]["discord"] == {"enabled": False}
        assert native_config["telegram"]["allowed_chats"] == (
            [-71003] if api_enabled else ["-71003"]
        )
        for sequence, user_id, chat, body in (
            (1, 71002, {"id": 71002, "type": "private"}, "denied-telegram-message"),
            (2, 71004, {"id": -71003, "type": "group"}, "denied-group-message"),
            (3, 71001, {"id": -71003, "type": "group"}, "allowed-telegram-message"),
        ):
            updates.put(
                {
                    "update_id": sequence,
                    "message": {
                        "message_id": sequence,
                        "date": int(time.time()),
                        "text": body,
                        "chat": chat,
                        "from": {
                            "id": user_id,
                            "is_bot": False,
                            "first_name": "Fabric",
                        },
                    },
                }
            )
        async with asyncio.timeout(35):
            while True:
                reply = await asyncio.to_thread(replies.get, True, 30)
                if reply["text"] == "Fabric channel reply":
                    break
        assert str(reply["chat_id"]) == "-71003"
        # Wait until Hermes rejects both senders before inspecting model calls.
        async with asyncio.timeout(10):
            for denied_sender in ("71002", "71004"):
                while not any(
                    "unauthorized user" in line.lower() and denied_sender in line
                    for path in (home / "logs").glob("*.log")
                    for line in path.read_text(encoding="utf-8").splitlines()
                ):
                    await asyncio.sleep(0.1)
        payloads = requests.get(f"{api_server}/_requests", timeout=5).json()
        assert "allowed-telegram-message" in json.dumps(payloads)
        assert "denied-telegram-message" not in json.dumps(payloads)
        assert "denied-group-message" not in json.dumps(payloads)
        headers = requests.get(
            f"{api_server}/_chat_authorization_headers", timeout=5
        ).json()
        assert headers and set(headers) == {"Bearer test-model-credential"}
        if sdk_enabled:
            result = await runtime.invoke(input="separate-sdk-message")
            assert result.status == "succeeded"
            payloads = requests.get(f"{api_server}/_requests", timeout=5).json()
            sdk_turn = next(
                request
                for request in payloads
                if "separate-sdk-message" in json.dumps(request)
            )
            assert "allowed-telegram-message" not in json.dumps(sdk_turn)
            headers = requests.get(
                f"{api_server}/_chat_authorization_headers", timeout=5
            ).json()
            assert set(headers) == {"Bearer test-model-credential"}

        if api_enabled:
            status = requests.get(
                f"http://127.0.0.1:{unused_tcp_port}/health", timeout=5
            )
            assert status.status_code == 200
        else:
            with pytest.raises(requests.ConnectionError):
                requests.get(f"http://127.0.0.1:{unused_tcp_port}/health", timeout=5)

    assert not retained_code_marker.exists()
    with pytest.raises(ProcessLookupError):
        os.kill(gateway_pid, 0)
    for log in (home / "logs").glob("*.log"):
        assert token not in log.read_text(encoding="utf-8")
