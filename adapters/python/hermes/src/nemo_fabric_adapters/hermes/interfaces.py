# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Own the Hermes gateway and shared browser/terminal backend processes."""

from __future__ import annotations

import asyncio
import http.client
import json
import logging
import os
import secrets
import signal
import stat
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nemo_fabric_adapter_contract.models import AgentConfig
from nemo_fabric_adapters.common import lifecycle
from nemo_fabric_adapters.common import local_interfaces
from nemo_fabric_adapters.common import utils as common_utils

HEALTH_PATHS = {"api": "/health", "dashboard": "/api/status", "terminal": "/api/status"}
LOGGER = logging.getLogger(__name__)
# Children run in their own sessions and stop by process group.
POSIX = os.name != "nt"
DEFAULT_STARTUP_TIMEOUT_SECONDS = 60.0
# Fabric gives the adapter host 10 s to stop, including this wait.
STOP_GRACE_SECONDS = 5.0
# Hermes's gateway waits this long for in-flight API runs and cron jobs on
# SIGTERM, so it exits within STOP_GRACE_SECONDS.
GATEWAY_DRAIN_TIMEOUT_SECONDS = 3
GATEWAY_STATUS_MAX_BYTES = 1024 * 1024
# Hermes writes a heartbeat every 60 seconds and treats two missed writes as stale.
GATEWAY_STATUS_MAX_AGE_NS = 120_000_000_000


def interface_ports(settings: dict[str, Any]) -> dict[str, int]:
    """Return the enabled interfaces' loopback ports, keyed by interface name.

    The descriptor's schema has already checked the settings.
    """
    ports = {
        name: interface["port"]
        for name, interface in settings.get("interfaces", {}).items()
        if interface.get("enabled", True)
    }
    if "dashboard" in ports and "terminal" in ports:
        if ports["dashboard"] != ports["terminal"]:
            raise lifecycle.LifecycleError(
                "hermes_tui_port_conflict",
                "Dashboard and terminal must use the same TUI backend port",
            )
        del ports["terminal"]
    if len(set(ports.values())) != len(ports):
        raise lifecycle.LifecycleError(
            "hermes_interface_port_conflict", "API and TUI backends need distinct ports"
        )
    return ports


def startup_timeout(settings: dict[str, Any]) -> float:
    """Return the deadline for every enabled interface to pass its health check."""
    return float(
        settings.get("startup_timeout_seconds", DEFAULT_STARTUP_TIMEOUT_SECONDS)
    )


def require_supported_platform() -> None:
    """Refuse interfaces on a host without POSIX process groups."""
    if not POSIX:
        raise lifecycle.LifecycleError(
            "hermes_interfaces_unsupported_platform",
            "Hermes interfaces require a POSIX host",
            metadata={"field": "harness.settings.interfaces"},
        )


@dataclass
class _Child:
    name: str
    port: int | None
    process: asyncio.subprocess.Process
    tui_token: str | None = field(default=None, repr=False)
    gateway_status: Path | None = None
    gateway_launch_ns: int = 0
    platforms: tuple[str, ...] = ()

    def channel_status(self) -> tuple[str | None, tuple[str | None, ...]]:
        """Read only platform status written by the owned gateway process."""
        empty = None, (None,) * len(self.platforms)
        if self.gateway_status is None:
            return empty
        try:
            descriptor = os.open(
                self.gateway_status, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            )
            with os.fdopen(descriptor, "rb") as source:
                metadata = os.fstat(source.fileno())
                if (
                    not stat.S_ISREG(metadata.st_mode)
                    or metadata.st_mtime_ns
                    < max(
                        self.gateway_launch_ns,
                        time.time_ns() - GATEWAY_STATUS_MAX_AGE_NS,
                    )
                    or metadata.st_size > GATEWAY_STATUS_MAX_BYTES
                ):
                    return empty
                contents = source.read(GATEWAY_STATUS_MAX_BYTES + 1)
            if len(contents) > GATEWAY_STATUS_MAX_BYTES:
                return empty
            status = json.loads(contents)
        except (OSError, ValueError, RecursionError):
            return empty
        if not isinstance(status, dict) or status.get("pid") != self.process.pid:
            return empty
        platforms = status.get("platforms")
        if not isinstance(platforms, dict):
            return empty
        states = tuple(
            record.get("state")
            if (
                isinstance(record := platforms.get(name), dict)
                and record.get("writer_pid") == self.process.pid
                and record.get("writer_start_time") == status.get("start_time")
            )
            else None
            for name in self.platforms
        )
        return status.get("gateway_state"), states

    async def ready(
        self, channel_status: tuple[str | None, tuple[str | None, ...]] | None = None
    ) -> bool:
        if self.platforms:
            gateway_state, states = channel_status or self.channel_status()
            if gateway_state != "running" or any(
                state != "connected" for state in states
            ):
                return False
        if self.port is None:
            return True
        if await _http_status(self.port, HEALTH_PATHS[self.name]) != 200:
            return False
        if self.platforms:
            gateway_state, states = self.channel_status()
            return (
                self.process.returncode is None
                and gateway_state == "running"
                and all(state == "connected" for state in states)
            )
        return self.tui_token is None or await tui_ready(self.port, self.tui_token)


class InterfaceChildren:
    """Start, track and stop one runtime's interface processes."""

    def __init__(self) -> None:
        self._children: list[_Child] = []
        self._token_path: Path | None = None
        self._agent_config_path: Path | None = None
        self._tui_token_path: Path | None = None
        self._tui_descriptor_path: Path | None = None

    async def start(
        self,
        ports: dict[str, int],
        *,
        hermes_home: Path,
        token_path: Path,
        timeout: float,
        environment: dict[str, str],
        agent_config: AgentConfig,
        terminal_enabled: bool = False,
        workspace: str = ".",
        messaging_platforms: tuple[str, ...] = (),
        gateway_environment: dict[str, str] | None = None,
    ) -> None:
        """Start each backend once and publish credentials after all are ready."""
        require_supported_platform()
        for name, port in ports.items():
            if not local_interfaces.port_available(port):
                raise lifecycle.LifecycleError(
                    "hermes_interface_port_unavailable",
                    f"Hermes {name} port {port} is already in use",
                    metadata={
                        "field": f"harness.settings.interfaces.{name}.port",
                        "port": port,
                    },
                )
        web_dist = _web_dist() if "dashboard" in ports else None
        token = secrets.token_urlsafe(32)
        tui_token = secrets.token_urlsafe(32)
        log_dir = hermes_home / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        deadline = asyncio.get_running_loop().time() + timeout
        inherited_lock: tuple[int, ...] = ()
        if "FABRIC_STATE_LOCK_FD" in environment:
            try:
                descriptor = int(environment["FABRIC_STATE_LOCK_FD"])
                if descriptor < 3:
                    raise ValueError("invalid writer lock")
                os.fstat(descriptor)
                inherited_lock = (descriptor,)
            except (ValueError, OSError) as error:
                raise lifecycle.LifecycleError(
                    "session_lock_invalid", "Inherited state lock is unavailable"
                ) from error
        try:
            config_path = hermes_home / "interfaces" / "agent-config.json"
            local_interfaces.write_private_file(
                config_path, json.dumps(agent_config.to_mapping())
            )
            self._agent_config_path = config_path
            backends: dict[str, int | None] = dict(ports)
            if messaging_platforms and "api" not in backends:
                backends["gateway"] = None
            for name, port in backends.items():
                is_gateway = name in {"api", "gateway"}
                arguments, child_environment = _child_command(
                    name,
                    port,
                    token=token if name == "api" else tui_token,
                    web_dist=web_dist,
                    environment=(gateway_environment or environment)
                    if is_gateway
                    else environment,
                )
                gateway_launch_ns = (
                    time.time_ns() if is_gateway and messaging_platforms else 0
                )
                with open(log_dir / f"fabric-interface-{name}.log", "ab") as log:
                    process = await asyncio.create_subprocess_exec(
                        sys.executable,
                        "-m",
                        "nemo_fabric_adapters.hermes.native",
                        "--fabric-config",
                        str(config_path),
                        *arguments,
                        env=child_environment,
                        stdin=asyncio.subprocess.DEVNULL,
                        stdout=log,
                        stderr=asyncio.subprocess.STDOUT,
                        start_new_session=True,
                        pass_fds=inherited_lock,
                    )
                platforms = messaging_platforms if is_gateway else ()
                if name == "api" and platforms:
                    platforms = (*platforms, "api_server")
                self._children.append(
                    _Child(
                        name,
                        port,
                        process,
                        tui_token=None if is_gateway else tui_token,
                        gateway_status=hermes_home / "gateway_state.json"
                        if platforms
                        else None,
                        gateway_launch_ns=gateway_launch_ns,
                        platforms=platforms,
                    )
                )
            for child in self._children:
                await _wait_healthy(child, deadline)
            if messaging_platforms:
                for child in self._children[:-1]:
                    await _wait_healthy(child, deadline)
                for child in self._children:
                    if child.platforms:
                        gateway_state, states = child.channel_status()
                        if gateway_state != "running" or any(
                            state != "connected" for state in states
                        ):
                            await _wait_healthy(child, deadline)
                for child in self._children:
                    if child.process.returncode is not None:
                        raise lifecycle.LifecycleError(
                            "hermes_interface_start_failed",
                            f"Hermes {child.name} exited during runtime startup",
                            metadata={"interface": child.name},
                        )
            if terminal_enabled:
                tui_name = "dashboard" if "dashboard" in ports else "terminal"
                self._tui_token_path = token_path.with_name("tui.token")
                self._tui_descriptor_path = token_path.with_name("tui.json")
                local_interfaces.write_private_file(self._tui_token_path, tui_token)
                local_interfaces.write_private_file(
                    self._tui_descriptor_path,
                    json.dumps(
                        {
                            "version": 1,
                            "mode": "dashboard"
                            if tui_name == "dashboard"
                            else "headless",
                            "port": ports[tui_name],
                            "token_file": "tui.token",
                            "workspace": str(Path(workspace).resolve()),
                        }
                    ),
                )
            if "api" in ports:
                local_interfaces.write_private_file(token_path, token)
                self._token_path = token_path
        except BaseException:
            await self.stop()
            raise

    async def check(self, level: str) -> str | None:
        """Return a contract health reason for owned processes and endpoints."""
        children = tuple(self._children)
        if not children:
            return "runtime_unavailable"
        for child in children:
            if child.process.returncode is not None:
                return "agent_exited"
            if level != "live" and not await child.ready():
                return "endpoint_unavailable"
        if children != tuple(self._children):
            return "observation_changed"
        return None

    async def stop(self) -> None:
        """Remove attachment credentials and stop every owned process group."""
        self._remove_private_file("_token_path")
        self._remove_private_file("_tui_descriptor_path")
        self._remove_private_file("_tui_token_path")
        running = [
            child for child in self._children if child.process.returncode is None
        ]
        pending: set[asyncio.Future[int]] = set()
        try:
            for child in running:
                common_utils.signal_process_group(child.process.pid, signal.SIGTERM)
            if running:
                waits = [
                    asyncio.ensure_future(child.process.wait()) for child in running
                ]
                _, pending = await asyncio.wait(waits, timeout=STOP_GRACE_SECONDS)
        finally:
            # Runs even when stop is cancelled, so no child outlives the runtime.
            for child in running:
                common_utils.signal_process_group(
                    child.process.pid,
                    signal.SIGKILL,
                    fallback_to_pid=child.process.returncode is None,
                )
            self._children = []
            self._remove_private_file("_agent_config_path")
        if pending:
            await asyncio.wait(pending)

    def _remove_private_file(self, attribute: str) -> None:
        """Remove a private file, retaining its path for retry after a failure."""
        path = getattr(self, attribute)
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                # Retain the path for retry; cleanup must not prevent child stop.
                LOGGER.exception("Could not remove Hermes interface file %s", path)
            else:
                setattr(self, attribute, None)


def _web_dist() -> Path:
    """Resolve built browser assets without installing or building a frontend."""
    configured = os.environ.get("HERMES_WEB_DIST")
    if configured:
        dist = Path(configured)
    else:
        import hermes_cli

        dist = Path(hermes_cli.__file__).parent / "web_dist"
    if not (dist / "index.html").is_file():
        raise lifecycle.LifecycleError(
            "hermes_dashboard_frontend_missing",
            f"Hermes's dashboard needs a built frontend at {dist}; set "
            "HERMES_WEB_DIST to one",
            metadata={"field": "harness.settings.interfaces.dashboard"},
        )
    return dist


async def _wait_healthy(child: _Child, deadline: float) -> None:
    """Wait for native health and TUI authentication within the shared budget."""
    loop = asyncio.get_running_loop()
    while loop.time() < deadline:
        if child.process.returncode is not None:
            raise lifecycle.LifecycleError(
                "hermes_interface_start_failed",
                f"Hermes {child.name} exited before passing its health check",
                metadata={"interface": child.name},
            )
        channel_status = child.channel_status()
        gateway_state, channel_states = channel_status
        if gateway_state == "startup_failed" or "fatal" in channel_states:
            raise lifecycle.LifecycleError(
                "hermes_messaging_start_failed",
                "A configured Hermes messaging channel could not start",
                metadata={"interface": child.name},
            )
        if await child.ready(channel_status):
            return
        await asyncio.sleep(0.1)
    raise lifecycle.LifecycleError(
        "hermes_interface_start_timeout",
        f"Hermes {child.name} didn't pass its health check before the startup timeout",
        retryable=True,
        metadata={"interface": child.name},
    )


def _child_command(
    name: str,
    port: int | None,
    *,
    token: str,
    web_dist: Path | None,
    environment: dict[str, str],
) -> tuple[list[str], dict[str, str]]:
    """Return one interface's Hermes CLI arguments and environment."""
    child_environment = {
        key: value
        for key, value in environment.items()
        if not key.startswith("API_SERVER_")
        and key
        not in {
            "HERMES_DASHBOARD_SESSION_TOKEN",
            "HERMES_TUI_GATEWAY_URL",
            "HERMES_TUI_SIDECAR_URL",
            "HERMES_DESKTOP",
            "HERMES_SERVE_HEADLESS",
        }
    }
    if name == "gateway":
        return ["gateway", "run"], child_environment
    if name == "api":
        child_environment.update(
            API_SERVER_KEY=token,
            API_SERVER_HOST="127.0.0.1",
            API_SERVER_PORT=str(port),
        )
        return ["gateway", "run"], child_environment
    child_environment["HERMES_DASHBOARD_SESSION_TOKEN"] = token
    if name == "terminal":
        child_environment.pop("HERMES_WEB_DIST", None)
        return [
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--isolated",
        ], child_environment
    child_environment["HERMES_WEB_DIST"] = str(web_dist)
    # --isolated keeps one dashboard per runtime instead of attaching to another
    # runtime's dashboard on this host.
    return [
        "dashboard",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-open",
        "--skip-build",
        "--isolated",
    ], child_environment


async def _http_status(port: int, path: str) -> int | None:
    """Return a loopback GET's status, or None when nothing answers.

    ``http.client`` neither follows redirects nor uses a proxy, which can't
    reach this process's loopback anyway.
    """

    def get() -> int | None:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1.0)
        try:
            connection.request("GET", path)
            return connection.getresponse().status
        except (OSError, http.client.HTTPException):
            return None
        finally:
            connection.close()

    return await asyncio.to_thread(get)


async def tui_ready(port: int, token: str) -> bool:
    """Check authenticated TUI RPC, without creating a conversation or model call."""
    import aiohttp

    try:
        async with (
            asyncio.timeout(2),
            aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=2)) as client,
        ):
            async with client.ws_connect(
                f"http://127.0.0.1:{port}/api/ws", params={"token": token}
            ) as ws:
                await ws.send_json(
                    {
                        "jsonrpc": "2.0",
                        "id": "fabric-health",
                        "method": "session.list",
                        "params": {},
                    }
                )
                async for message in ws:
                    if message.type != aiohttp.WSMsgType.TEXT:
                        return False
                    reply = json.loads(message.data)
                    if reply.get("id") == "fabric-health":
                        return "result" in reply
    except (aiohttp.ClientError, TimeoutError, OSError, ValueError):
        return False
    return False
