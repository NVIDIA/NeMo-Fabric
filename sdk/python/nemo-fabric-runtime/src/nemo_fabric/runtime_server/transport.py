# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded, single-request Unix socket connections and exclusive host ownership."""

from __future__ import annotations

import asyncio
import os
import signal
import stat
import threading
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from nemo_fabric.check import CheckRequest

from nemo_fabric.runtime_server.protocol import (
    CALL_SECONDS,
    LIFECYCLE_OPERATIONS,
    READ_SECONDS,
    CONTROL_REQUEST_LIMIT,
    request_transport_limit,
    RESPONSE_LIMIT,
    SHUTDOWN_SECONDS,
    SOCKET_PATH,
    ProtocolError,
    response_transport_limit,
    decode_object,
    encode_request,
    encode_response,
    envelope,
    validate_response,
)
from nemo_fabric.runtime_server.state import RuntimeServer
from nemo_fabric.runtime_server.health import (
    CHECK_SECONDS,
    check_response,
    runtime_report,
    server_report,
)

if sys.platform != "win32":
    import fcntl
else:
    fcntl = None


def _sandbox_lifecycle_id() -> str | None:
    # Expect Linux /proc mounted for the sandbox's private process namespace:
    #   /proc/sys/kernel/random/boot_id: b234f7d1-02cb-4b91-8717-90e4a8957dbb
    #   /proc/1/stat: 1 (sandbox supervisor) S ... 123 ...
    # In the stat example, the first "..." represents fields 4-21. Field 22 is
    # process 1's start time in clock ticks since boot; it becomes index 19 after
    # removing fields 1-2. The resulting marker is "<boot UUID>:<start ticks>":
    #   b234f7d1-02cb-4b91-8717-90e4a8957dbb:123
    # Unavailable or malformed inputs return None, so existing markers block startup.
    try:
        boot_id = UUID(Path("/proc/sys/kernel/random/boot_id").read_text().strip())
        # The parenthesized process name can itself contain spaces and parentheses.
        process, closing, tail = Path("/proc/1/stat").read_text().rpartition(")")
        if not closing or not process.startswith("1 (") or not tail.startswith(" "):
            return None
        fields = tail.split()
        if len(fields) < 20 or len(fields[0]) != 1 or not fields[0].isalpha():
            return None
        start_time = fields[19]  # /proc/PID/stat field 22, after name and PID.
        if tail.isascii() and start_time.isdecimal():
            return f"{boot_id}:{int(start_time)}"
    except (OSError, ValueError):
        pass
    return None


async def read_message(
    reader: asyncio.StreamReader, limit: int, *, request: bool = False
) -> dict[str, Any]:
    try:
        encoded = await reader.readline()
        if len(encoded) > limit or not encoded.endswith(b"\n"):
            raise ValueError("incomplete or oversized message")
        decoded = decode_object(encoded)
        if request and len(encoded) > request_transport_limit(decoded.get("operation")):
            raise ValueError("oversized request")
        return decoded
    except (ValueError, RecursionError) as error:
        raise ProtocolError("invalid_response", "transport") from error


async def client(
    request: dict[str, Any],
    *,
    socket_path: Path = Path(SOCKET_PATH),
    timeout: float | None = None,
    response_limit: int = response_transport_limit(),
) -> dict[str, Any]:
    started = time.monotonic()
    operation = request["operation"]
    if fcntl is None:
        return envelope(
            operation,
            error=ProtocolError("platform_unsupported", "transport", unsupported=True),
        )
    sent = False
    writer = None
    control_timed_out = False
    try:
        encoded = encode_request(request)
        if operation == "invoke":
            from nemo_fabric.models import RunRequest

            try:
                payload = (
                    RunRequest.model_validate(request["request"])
                    if "request" in request
                    else RunRequest(input=request["input"])
                )
            except (TypeError, ValueError):
                raise ProtocolError("invalid_request") from None
            request = {
                key: value
                for key, value in request.items()
                if key not in ("request", "input")
            }
            request["request"] = payload.to_mapping()
            encoded = encode_request(request)
        if operation in ("check", "steer", "cancel"):
            timeout = min(
                timeout if timeout is not None else CALL_SECONDS,
                request.get("timeout_seconds", CHECK_SECONDS),
            )
        elif operation != "invoke" and timeout is None:
            timeout = CALL_SECONDS
        deadline = started + timeout if timeout is not None else None
        if operation in {"steer", "cancel"} and "deadline_monotonic" in request:
            deadline = min(deadline, request["deadline_monotonic"])
            if deadline <= time.monotonic():
                raise TimeoutError()
        # One deadline covers connection, write, and the complete response.
        async with asyncio.timeout_at(
            asyncio.get_running_loop().time() + max(0, deadline - time.monotonic())
            if deadline is not None
            else None
        ):
            reader, writer = await asyncio.open_unix_connection(
                socket_path, limit=response_limit
            )
            if operation in ("check", "steer", "cancel"):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError()
                forwarded = {**request, "timeout_seconds": remaining}
                if operation in {"steer", "cancel"}:
                    # Both ends of this Unix socket share the host monotonic clock.
                    forwarded["deadline_monotonic"] = deadline
                encoded = encode_request(forwarded)
            writer.write(encoded)
            sent = True
            await writer.drain()
            response = await read_message(reader, response_limit)
            validate_response(response, operation)
            if (
                operation == "result"
                and response["status"] == "succeeded"
                and response["result"] is not None
            ):
                if any(
                    response["result"][key] != request[request_key]
                    for key, request_key in (
                        ("agent_name", "agent"),
                        ("runtime_id", "runtime_id"),
                        ("request_id", "request_id"),
                    )
                ):
                    raise ProtocolError("invalid_response", "transport")
            if operation in {"steer", "cancel"} and response["status"] == "succeeded":
                result = response["result"]
                if (
                    result["runtime_id"],
                    result["agent_name"],
                    result["request_id"],
                ) != (request["runtime_id"], request["agent"], request["request_id"]):
                    raise ProtocolError("invalid_response", "transport")
            if operation == "status" and response["status"] == "succeeded":
                result = response["result"]
                if (result["runtime_id"], result["agent_name"]) != (
                    request["runtime_id"],
                    request["agent"],
                ):
                    raise ProtocolError("invalid_response", "transport")
            if operation == "check":
                finished = time.monotonic()
                if finished >= deadline:
                    raise TimeoutError()
                report = response["result"]
                if report is not None:
                    runtime_id = request.get("runtime_id")
                    expected = (
                        "runtime" if runtime_id is not None else "server",
                        runtime_id,
                        request.get("level", "live")
                        if runtime_id is not None
                        else None,
                    )
                    if (
                        report["scope"],
                        report["runtime_id"],
                        report["requested_level"],
                    ) != expected:
                        raise ProtocolError("invalid_response", "transport")
                    report["elapsed_ms"] = max(0.0, (finished - started) * 1000)
                    report["completed_at"] = (
                        datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                    )
            if (
                operation == "invoke"
                and response["error"] is not None
                and response["error"]["effects"] == "unknown"
            ):
                response["result"] = {
                    "runtime_id": request["runtime_id"],
                    "request_id": request["request"]["request_id"],
                }
            if operation in {"steer", "cancel"} and time.monotonic() >= deadline:
                raise TimeoutError()
            return response
    except (OSError, ValueError, TypeError, KeyError, TimeoutError) as error:
        if operation == "check" and isinstance(error, TimeoutError):
            if "runtime_id" in request:
                return check_response(
                    runtime_report(
                        CheckRequest(
                            scope="runtime",
                            runtime_id=request["runtime_id"],
                            level=request.get("level", "live"),
                            timeout_seconds=request.get(
                                "timeout_seconds", CHECK_SECONDS
                            ),
                        ),
                        "probe_timeout",
                        started,
                    )
                )
            return envelope(
                operation,
                server_report("unknown", started),
                error=ProtocolError("probe_timeout", "check"),
            )
        if operation in {"steer", "cancel"} and isinstance(error, TimeoutError):
            control_timed_out = True
            error = ProtocolError("control_timeout", operation)
        if not isinstance(error, ProtocolError):
            error = ProtocolError(
                "invocation_timeout"
                if sent and operation == "invoke" and isinstance(error, TimeoutError)
                else "invalid_response"
                if sent
                else "host_unavailable",
                "transport",
            )
        uncertain = sent and operation in (*LIFECYCLE_OPERATIONS, "invoke", "steer", "cancel")
        recovery = None
        if uncertain and operation == "invoke" and "request" in request:
            recovery = {
                "runtime_id": request["runtime_id"],
                "request_id": request["request"]["request_id"],
            }
        return envelope(
            operation,
            recovery,
            changed=None if uncertain else False,
            error=error,
            effects="unknown" if uncertain else "none",
        )
    finally:
        if writer is not None:
            writer.close()
            if operation in {"steer", "cancel"}:
                remaining = max(0.0, deadline - time.monotonic())
                if control_timed_out or remaining <= 0:
                    writer.transport.abort()
                else:
                    try:
                        await asyncio.wait_for(
                            writer.wait_closed(), min(1.0, remaining)
                        )
                    except (OSError, TimeoutError):
                        writer.transport.abort()
            elif operation != "check":
                try:
                    await asyncio.wait_for(writer.wait_closed(), 1)
                except (OSError, TimeoutError):
                    pass


async def serve(
    host: RuntimeServer,
    *,
    socket_path: Path = Path(SOCKET_PATH),
    stop_event: asyncio.Event | None = None,
    ready_event: asyncio.Event | None = None,
) -> None:
    if fcntl is None:
        raise ProtocolError("platform_unsupported", "transport", unsupported=True)
    # Never unlink this persistent lock file: every host must lock the same inode.
    lock = os.open(
        socket_path.with_suffix(".lock"), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600
    )
    owned_socket = None
    marker = socket_path.with_suffix(".unclean")
    owned_marker = None
    unused_lifecycle = False
    shutdown_completed = False
    connections_closing = False
    tasks: set[asyncio.Task] = set()
    writers: set[asyncio.StreamWriter] = set()
    loop = asyncio.get_running_loop()
    watchdog = None
    signals_installed = False
    stop = stop_event if stop_event is not None else asyncio.Event()

    def request_stop() -> None:
        nonlocal watchdog
        host.shutting_down = True
        stop.set()
        if watchdog is None:
            # Native worker threads can outlive asyncio cancellation. Bound process exit;
            # the sandbox supervisor still owns descendant cleanup after forced exit.
            watchdog = threading.Timer(SHUTDOWN_SECONDS, os._exit, args=(1,))
            watchdog.daemon = True
            watchdog.start()

    async def handle(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        task = asyncio.current_task()
        tasks.add(task)
        writers.add(writer)
        try:
            # A late accepted callback must not keep final connection cleanup open.
            # During runtime shutdown, requests still receive host_stopping below.
            if connections_closing:
                return
            try:
                async with asyncio.timeout(READ_SECONDS):
                    request = await read_message(
                        reader, CONTROL_REQUEST_LIMIT, request=True
                    )
                response = await host.handle(request)
                response_limit = host.response_limit_bytes(request)
            except (ValueError, TimeoutError):
                response = envelope("unknown", error=ProtocolError())
                response_limit = RESPONSE_LIMIT
            # A disconnected bridge does not cancel or replay runtime work.
            writer.write(encode_response(response, limit=response_limit))
            await asyncio.wait_for(writer.drain(), READ_SECONDS)
        except (OSError, TimeoutError):
            pass
        finally:
            writer.close()
            tasks.discard(task)
            writers.discard(writer)

    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.fchmod(lock, 0o600)
        if not stat.S_ISREG(os.fstat(lock).st_mode):
            raise OSError("host lock is not a regular file")
        lifecycle_id = _sandbox_lifecycle_id()
        if marker.exists() or marker.is_symlink():
            try:
                marker_fd = os.open(marker, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(marker_fd, encoding="ascii") as previous:
                    if not stat.S_ISREG(os.fstat(previous.fileno()).st_mode):
                        raise ValueError("ownership marker is not a regular file")
                    previous_id = previous.read(65)
                boot_id, start_time = previous_id.split(":")
                if (
                    lifecycle_id is None
                    or len(previous_id) > 64
                    or not start_time.isdecimal()
                    or previous_id != f"{UUID(boot_id)}:{int(start_time)}"
                    or previous_id == lifecycle_id
                ):
                    raise ValueError("previous sandbox cleanup is unconfirmed")
            except (OSError, ValueError) as error:
                raise ProtocolError("cleanup_unconfirmed", "transport") from error
            # The marker directory belongs exclusively to this sandbox. A new
            # boot or namespace init process means its previous processes exited.
            marker.unlink()
        for relative in ("tmp", "workspace", "artifacts"):
            (host.directory / relative).mkdir(mode=0o700, parents=True, exist_ok=True)
        if socket_path.exists() or socket_path.is_symlink():
            if not stat.S_ISSOCK(socket_path.lstat().st_mode):
                raise OSError("socket path is occupied by a non-socket file")
            socket_path.unlink()
        # Bind with private permissions from the first instant the socket exists.
        previous_umask = os.umask(0o177)
        try:
            server = await asyncio.start_unix_server(
                handle, path=socket_path, limit=CONTROL_REQUEST_LIMIT
            )
        finally:
            os.umask(previous_umask)
        owned_socket = socket_path.stat()
        marker_fd = os.open(
            marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
        )
        with os.fdopen(marker_fd, "w", encoding="ascii") as ownership:
            ownership.write(lifecycle_id or "")
            ownership.flush()
            owned_marker = os.fstat(ownership.fileno())
        if stop_event is None:
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(sig, request_stop)
            signals_installed = True
        if ready_event is not None:
            ready_event.set()
        await stop.wait()
        host.shutting_down = True
        server.close()
        async with asyncio.timeout(SHUTDOWN_SECONDS):
            try:
                await host.shutdown()
            except ProtocolError as error:
                # Emit the fixed diagnostic before cancellation waits for
                # a native worker and the watchdog terminates the server.
                print(str(error), file=sys.stderr, flush=True)
                raise
            connections_closing = True
            for writer in tuple(writers):
                writer.close()
            await server.wait_closed()
        # Retain ownership after any runtime lifecycle. SDK stop alone
        # does not prove that harness descendants exited.
        shutdown_completed = True
        unused_lifecycle = not host.has_used_runtime
    finally:
        if owned_socket is not None:
            host.shutting_down = True
            connections_closing = True
            server.close()
            for writer in tuple(writers):
                writer.close()
            try:
                current = socket_path.lstat()
                if (current.st_dev, current.st_ino) == (
                    owned_socket.st_dev,
                    owned_socket.st_ino,
                ):
                    socket_path.unlink()
            except FileNotFoundError:
                pass
            for task in tuple(tasks):
                task.cancel()
            if tasks:
                await asyncio.gather(*tuple(tasks), return_exceptions=True)
        if signals_installed:
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.remove_signal_handler(sig)
        if unused_lifecycle:
            try:
                current = marker.lstat()
                # Inode numbers can be reused after the owned marker is unlinked.
                if (
                    current.st_dev,
                    current.st_ino,
                    current.st_ctime_ns,
                    current.st_size,
                ) == (
                    owned_marker.st_dev,
                    owned_marker.st_ino,
                    owned_marker.st_ctime_ns,
                    owned_marker.st_size,
                ):
                    marker.unlink()
            except FileNotFoundError:
                pass
        if shutdown_completed and watchdog is not None:
            watchdog.cancel()
        os.close(lock)
