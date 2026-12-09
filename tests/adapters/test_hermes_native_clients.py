# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hermes's own browser chat and terminal renderer against a managed runtime.

These tests use the pinned Hermes checkout's built dashboard (``web_dist``) and
terminal renderer (``ui-tui``) rather than placeholders: browser chat connects
to the real ``/api/pty``, which runs the renderer in a pseudo-terminal, and the
terminal test runs the attachment launcher in one. Build the assets with
``just build-hermes-frontends``. The tests skip without Hermes or the assets
unless FABRIC_HERMES_REQUIRE_FRONTENDS is set, as CI sets it.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import sqlite3
import struct
import sys
import time
import uuid
from pathlib import Path

import pytest
import requests
from nemo_fabric_adapter_contract.models import AgentConfig
from nemo_fabric_adapter_contract.models import RuntimeContext

pytestmark = [
    pytest.mark.usefixtures("hermes_frontends"),
    pytest.mark.skipif(os.name != "posix", reason="Hermes's chat PTY needs POSIX"),
]

MODEL_KEY = "fabric-test-model-key"
# Escape sequences the renderer writes: CSI, OSC, charset selection and keypad modes.
ANSI = re.compile(
    r"\x1b\[[0-9;?<>=]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[()][0-9A-Za-z]|\x1b[=>78]"
)
# The renderer moves the cursor instead of writing spaces, so compare text with
# whitespace removed. Only the scripted model's reply has this prefix: the
# prompt the renderer echoes does not.
REPLY = "echouser_count="
# Keystrokes arrive one at a time; Enter follows a pause, as a person types, so
# the renderer doesn't take the burst for a paste and keep the newline in input.
KEYSTROKE_SECONDS = 0.01
BEFORE_ENTER_SECONDS = 1.0


@pytest.fixture(name="hermes_frontends")
def hermes_frontends_fixture() -> None:
    """Use the pinned checkout with its built assets, or skip when either is missing.

    With FABRIC_HERMES_REQUIRE_FRONTENDS set, a missing Hermes or missing assets
    fail the test instead.
    """
    required = bool(os.environ.get("FABRIC_HERMES_REQUIRE_FRONTENDS"))
    try:
        import run_agent  # noqa: F401
    except ModuleNotFoundError as error:
        if required:
            pytest.fail(f"Hermes Agent is required: {error}")
        pytest.skip("Hermes Agent is not installed")

    from nemo_fabric_adapters.hermes import interfaces
    from nemo_fabric_adapters.hermes import terminal

    for name in ("HERMES_WEB_DIST", "HERMES_TUI_DIR", "HERMES_NODE"):
        os.environ.pop(name, None)
    try:
        interfaces._web_dist()
        terminal.frontend_command()
    except (interfaces.lifecycle.LifecycleError, ValueError) as error:
        if required:
            pytest.fail(f"Hermes frontends are required: {error}")
        pytest.skip(f"Build the Hermes frontends first: {error}")


def _free_port() -> int:
    with socket.create_server(("127.0.0.1", 0)) as server:
        return server.getsockname()[1]


def _payload(
    tmp_path: Path,
    interfaces: dict[str, object],
    api_server: str,
    *,
    state_dir: Path | None = None,
) -> dict[str, object]:
    os.environ["FABRIC_TEST_MODEL_KEY"] = MODEL_KEY
    context: dict[str, object] = {
        "runtime_id": "runtime-native-clients",
        "invocation_id": "invocation-1",
        "request_id": "request-1",
        "environment": {
            "environment_id": "environment-1",
            "provider": "test",
            "control_location": "in_env_control",
            "ownership": "caller_owned",
            "workspace": str(tmp_path),
        },
        "artifacts": {},
    }
    if state_dir is not None:
        context["state_dir"] = str(state_dir)
    config = AgentConfig.from_mapping(
        {
            "harness": {
                "settings": {"sdk": {"enabled": False}, "interfaces": interfaces}
            },
            "models": {
                "default": {
                    "provider": "openai",
                    "model": "fabric-echo",
                    "api_key_env": "FABRIC_TEST_MODEL_KEY",
                    "base_url": f"{api_server}/v1",
                }
            },
        }
    )
    return {
        "base_dir": str(tmp_path),
        "runtime_context": RuntimeContext.from_mapping(context).to_mapping(),
        "config": config,
    }


def _home(tmp_path: Path) -> Path:
    return tmp_path / "artifacts/.fabric/hermes/runtimes/runtime-native-clients"


def _flatten(text: str) -> str:
    return re.sub(r"\s+", "", ANSI.sub("", text))


def _model_saw(api_server: str, marker: str) -> bool:
    captured = requests.get(f"{api_server}/_requests", timeout=5).json()
    return any(marker in json.dumps(request) for request in captured)


async def _gateway_accepts(port: int, token: str) -> bool:
    """Whether the TUI backend's /api/ws, which the renderer uses, takes ``token``."""
    import aiohttp

    async with aiohttp.ClientSession() as client:
        try:
            gateway = await client.ws_connect(
                f"ws://127.0.0.1:{port}/api/ws", params={"token": token}
            )
        except aiohttp.WSServerHandshakeError as refused:
            # Hermes closes before accepting, which uvicorn sends as HTTP 403.
            assert refused.status == 403
            return False
        await gateway.close()
        return True


async def _until(condition, timeout: float, message: str) -> None:
    deadline = time.monotonic() + timeout
    while not await asyncio.to_thread(condition):
        assert time.monotonic() < deadline, message
        await asyncio.sleep(0.1)


class _Terminal:
    """Run the attachment launcher in a pseudo-terminal, as a user would."""

    def __init__(self) -> None:
        self.output = bytearray()
        self.process: asyncio.subprocess.Process | None = None
        self._master = -1

    async def attach(self, connection: Path) -> None:
        # POSIX-only modules, imported here so the module still collects (and
        # skips) on Windows.
        import fcntl
        import termios

        self._master, slave = os.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 120, 0, 0))
        try:
            self.process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "nemo_fabric_adapters.hermes.terminal",
                "--connection",
                str(connection),
                stdin=slave,
                stdout=slave,
                stderr=slave,
                env={**os.environ, "TERM": "xterm-256color"},
                start_new_session=True,
            )
        finally:
            os.close(slave)
        loop = asyncio.get_running_loop()

        def readable() -> None:
            try:
                data = os.read(self._master, 65536)
            except OSError:
                data = b""
            if data:
                self.output.extend(data)
            else:
                loop.remove_reader(self._master)

        loop.add_reader(self._master, readable)

    def text(self, start: int = 0) -> str:
        return _flatten(self.output[start:].decode("utf-8", "replace"))

    async def wait_for(self, needle: str, timeout: float = 60) -> None:
        deadline = time.monotonic() + timeout
        while needle not in self.text():
            assert time.monotonic() < deadline, (
                f"terminal never showed {needle!r}; it ended with {self.text()[-800:]!r}"
            )
            await asyncio.sleep(0.1)

    async def submit(self, prompt: str) -> None:
        for character in prompt:
            os.write(self._master, character.encode())
            await asyncio.sleep(KEYSTROKE_SECONDS)
        await asyncio.sleep(BEFORE_ENTER_SECONDS)
        os.write(self._master, b"\r")

    async def close(self) -> None:
        if self._master >= 0:
            asyncio.get_running_loop().remove_reader(self._master)
        if self.process is not None and self.process.returncode is None:
            self.process.kill()
            await self.process.wait()
        if self._master >= 0:
            os.close(self._master)
            self._master = -1


async def test_browser_chat_gets_a_fresh_reply_through_the_real_pty(
    tmp_path, api_server
):
    import aiohttp
    from nemo_fabric_adapters.hermes import adapter

    port = _free_port()
    runtime = adapter.HermesRuntime()
    await runtime.start(_payload(tmp_path, {"dashboard": {"port": port}}, api_server))
    try:
        origin = f"http://127.0.0.1:{port}"
        async with aiohttp.ClientSession() as client:
            # Read the session token the way the dashboard page does.
            async with client.get(f"{origin}/") as response:
                page = await response.text()
            match = re.search(r'__HERMES_SESSION_TOKEN__="([^"]+)"', page)
            assert match, "the dashboard page carries no session token"
            params = {
                "token": match.group(1),
                "channel": str(uuid.uuid4()),
                "attach": uuid.uuid4().hex,
            }
            nonce = f"browser-pty-{uuid.uuid4().hex[:12]}"
            output: list[str] = []
            async with client.ws_connect(
                f"ws://127.0.0.1:{port}/api/pty",
                params=params,
                headers={"Origin": origin},
            ) as ws:
                await ws.send_str("\x1b[RESIZE:120;40]")

                async def read_until(needle: str) -> None:
                    deadline = time.monotonic() + 60
                    while needle not in _flatten("".join(output)):
                        assert time.monotonic() < deadline, (
                            f"browser chat never showed {needle!r}; it ended with "
                            f"{_flatten(''.join(output))[-800:]!r}"
                        )
                        try:
                            message = await ws.receive(timeout=1)
                        except asyncio.TimeoutError:
                            continue
                        if message.type == aiohttp.WSMsgType.BINARY:
                            output.append(message.data.decode("utf-8", "replace"))
                        elif message.type == aiohttp.WSMsgType.TEXT:
                            output.append(message.data)
                        else:
                            pytest.fail(f"browser chat closed: {message.type}")

                await read_until("❯")
                for character in f"say {nonce}":
                    await ws.send_str(character)
                    await asyncio.sleep(KEYSTROKE_SECONDS)
                await asyncio.sleep(BEFORE_ENTER_SECONDS)
                await ws.send_str("\r")
                await read_until(f"{REPLY}1latest=say{nonce}")
        assert await asyncio.to_thread(_model_saw, api_server, nonce)
    finally:
        await runtime.stop()


@pytest.mark.parametrize(
    ("credential", "origin", "logged"),
    [
        pytest.param("wrong-token", None, "pty auth rejected reason=token_mismatch", id="token"),
        pytest.param(None, "http://evil.example", "pty refused: origin_mismatch", id="origin"),
    ],
)
async def test_browser_chat_refuses_a_bad_token_or_origin(
    tmp_path, api_server, credential, origin, logged
):
    import aiohttp
    from nemo_fabric_adapters.hermes import adapter

    port = _free_port()
    runtime = adapter.HermesRuntime()
    await runtime.start(_payload(tmp_path, {"dashboard": {"port": port}}, api_server))
    try:
        own_origin = f"http://127.0.0.1:{port}"
        async with aiohttp.ClientSession() as client:
            async with client.get(f"{own_origin}/") as response:
                page = await response.text()
            token = re.search(r'__HERMES_SESSION_TOKEN__="([^"]+)"', page).group(1)
            # Hermes closes before accepting, which uvicorn sends as HTTP 403: the
            # 4401/4403 close codes stay in Hermes's log, not on the wire.
            with pytest.raises(aiohttp.WSServerHandshakeError) as refused:
                await client.ws_connect(
                    f"ws://127.0.0.1:{port}/api/pty",
                    params={"token": credential or token, "channel": str(uuid.uuid4())},
                    headers={"Origin": origin or own_origin},
                )
        assert refused.value.status == 403
        logs = _home(tmp_path) / "logs"

        def refusal_logged() -> bool:
            return any(
                logged in path.read_text(errors="replace")
                for path in logs.glob("*.log")
            )

        await _until(refusal_logged, 10, f"Hermes never logged {logged!r} in {logs}")
        assert not await asyncio.to_thread(
            lambda: requests.get(f"{api_server}/_requests", timeout=5).json()
        )
    finally:
        await runtime.stop()


async def test_stop_with_an_attached_terminal_mid_turn(tmp_path, api_server):
    """Define what stop does to an attached terminal and its in-flight turn.

    The attached renderer is the user's process, not one Fabric owns. Stop cuts
    off the in-flight turn and removes the attachment files before it returns;
    the renderer stays open, reconnecting with a credential the next runtime no
    longer accepts. Sessions Hermes already saved are kept.
    """
    from nemo_fabric_adapters.hermes import adapter

    port = _free_port()
    state_dir = tmp_path / "kept-state"
    connection = state_dir / "interfaces/tui.json"
    payload = _payload(tmp_path, {"terminal": {"port": port}}, api_server, state_dir=state_dir)
    saved = f"saved-{uuid.uuid4().hex[:12]}"
    in_flight = f"in-flight-{uuid.uuid4().hex[:12]}"
    stale = f"stale-{uuid.uuid4().hex[:12]}"
    fresh = f"fresh-{uuid.uuid4().hex[:12]}"
    first, second = _Terminal(), _Terminal()
    runtime = adapter.HermesRuntime()
    await runtime.start(payload)
    try:
        await first.attach(connection)
        await first.wait_for("❯")
        await first.submit(f"say {saved}")
        await first.wait_for(f"latest=say{saved}")

        requests.post(f"{api_server}/_scenario", json={"delay_seconds": 60}, timeout=5)
        await first.submit(f"say {in_flight}")
        await _until(
            lambda: _model_saw(api_server, in_flight),
            30,
            "the second turn never reached the model",
        )
        stale_token = connection.with_name("tui.token").read_text().strip()
        before_stop = len(first.output)
        started = time.monotonic()
        await runtime.stop()
        assert time.monotonic() - started < 8
        assert not connection.exists()
        assert not connection.with_name("tui.token").exists()

        # The turn was cut off, not completed: no reply reaches the terminal.
        await first.wait_for("ConnectiontoHermeslost", timeout=30)
        assert f"latest=say{in_flight}" not in first.text(before_stop)
        assert first.process.returncode is None

        # Hermes keeps the saved turn and the cut-off turn's prompt, but no reply.
        with sqlite3.connect(state_dir / "state.db") as database:
            stored = [
                (str(role), str(content))
                for role, content in database.execute("SELECT role, content FROM messages")
            ]
        assert any(f"latest=say {saved}" in content for _, content in stored)
        assert ("user", f"say {in_flight}") in stored
        assert not any(f"latest=say {in_flight}" in content for _, content in stored)

        requests.post(f"{api_server}/_reset", timeout=5)
        await runtime.start(payload)
        await second.attach(connection)
        await second.wait_for("❯")
        await second.submit(f"say {fresh}")
        await second.wait_for(f"latest=say{fresh}")

        # The next runtime refuses the old renderer's credential, whenever the
        # renderer next tries to reconnect, so its prompts never reach the model.
        token = connection.with_name("tui.token").read_text().strip()
        assert token != stale_token
        assert await _gateway_accepts(port, token)
        assert not await _gateway_accepts(port, stale_token)
        await first.submit(f"say {stale}")
        await asyncio.sleep(5)
        assert not await asyncio.to_thread(_model_saw, api_server, stale)
    finally:
        await first.close()
        await second.close()
        await runtime.stop()
