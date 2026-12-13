# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""fabric-agent-ctl: strict named commands and one JSON response per command."""

from __future__ import annotations

import asyncio
import io
import os
import select
import stat
import sys
import time
from pathlib import Path
from typing import Any

from nemo_fabric.runtime_server import transport
from nemo_fabric.runtime_server.protocol import (
    CONFIG_OPERATIONS,
    INTERFACE_VERSION,
    OPERATIONS,
    READ_SECONDS,
    REQUEST_LIMIT,
    request_transport_limit,
    SOCKET_PATH,
    ProtocolError,
    response_transport_limit,
    decode_json,
    decode_object,
    encode_request,
    encode_response,
    validate_request,
    envelope,
)
from nemo_fabric.runtime_server.state import RuntimeServer


def read_input(path: str, *, limit: int = REQUEST_LIMIT) -> Any:
    try:
        if path == "-":
            if sys.stdin is None or sys.stdin.isatty():
                raise ValueError("stdin is unavailable or a terminal")
            try:
                descriptor = sys.stdin.fileno()
            except io.UnsupportedOperation:
                encoded = sys.stdin.buffer.read(limit + 1)
            else:
                encoded = bytearray()
                deadline = time.monotonic() + READ_SECONDS
                while len(encoded) <= limit:
                    remaining = deadline - time.monotonic()
                    if (
                        remaining <= 0
                        or not select.select([descriptor], [], [], remaining)[0]
                    ):
                        raise ValueError("stdin deadline expired")
                    chunk = os.read(descriptor, min(65536, limit + 1 - len(encoded)))
                    if not chunk:
                        break
                    encoded.extend(chunk)
                encoded = bytes(encoded)
        else:
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
            with os.fdopen(descriptor, "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError("expected regular input file")
                encoded = stream.read(limit + 1)
        if len(encoded) > limit:
            raise ValueError("input exceeds limit")
        return decode_json(encoded)
    except (OSError, ValueError, RecursionError) as error:
        raise ProtocolError("invalid_input") from error


def parse_command(arguments: list[str]) -> dict[str, Any]:
    if not arguments or arguments[0] not in OPERATIONS:
        raise ProtocolError()
    operation = arguments[0]
    flags: dict[str, Any] = {}
    index = 1
    while index < len(arguments):
        flag = arguments[index]
        if flag in flags:
            raise ProtocolError()
        if flag in ("--live", "--active", "--ready"):
            flags[flag] = True
            index += 1
            continue
        if flag in (
            "--agent",
            "--runtime-id",
            "--request-id",
            "--message",
            "--config",
            "--session-ref",
            "--input",
            "--request",
            "--timeout-seconds",
            "--deadline-millis",
        ):
            if index + 1 == len(arguments) or (
                flag not in ("--request-id", "--message")
                and arguments[index + 1].startswith("--")
            ):
                raise ProtocolError()
            flags[flag] = arguments[index + 1]
            index += 2
        else:
            raise ProtocolError()
    required = set()
    if operation in ("start", "invoke", "stop", "status", "result", "steer", "cancel"):
        required.add("--agent")
    if operation in ("invoke", "stop", "status", "result", "steer", "cancel"):
        required.add("--runtime-id")
    if operation in CONFIG_OPERATIONS:
        config_flags = flags.keys() & {"--config", "--request"}
        if len(config_flags) != 1:
            raise ProtocolError()
        required.update(config_flags)
    if operation == "result" or (operation in {"steer", "cancel"} and "--request" not in flags):
        required.add("--request-id")
    allowed = required.copy()
    if operation == "start" and "--config" in flags:
        allowed.add("--session-ref")
    if operation == "cancel":
        allowed.update({"--timeout-seconds", "--request-id", "--request"})
    if operation == "steer":
        allowed.update({"--timeout-seconds", "--request-id", "--request"})
        payload_flags = flags.keys() & {"--message", "--request"}
        if len(payload_flags) != 1:
            raise ProtocolError()
        allowed.update(payload_flags)
    if operation == "check":
        allowed.add("--timeout-seconds")
        if flags.keys() & {"--agent", "--runtime-id"}:
            required.update({"--agent", "--runtime-id"})
            allowed.update(required)
            levels = flags.keys() & {"--live", "--active", "--ready"}
            if len(levels) > 1:
                raise ProtocolError()
            allowed.update(levels)
    if operation == "invoke":
        payload_flags = flags.keys() & {"--input", "--request"}
        if len(payload_flags) != 1:
            raise ProtocolError()
        allowed.update(payload_flags)
        allowed.add("--deadline-millis")
    if not required <= flags.keys() or not flags.keys() <= allowed:
        raise ProtocolError()
    request = {
        "interface_version": INTERFACE_VERSION,
        "operation": operation,
    }
    if operation == "check" and "--runtime-id" in flags:
        request["level"] = next(iter(levels))[2:] if levels else "live"
    if "--timeout-seconds" in flags:
        try:
            request["timeout_seconds"] = float(flags["--timeout-seconds"])
        except ValueError as error:
            raise ProtocolError() from error
    if "--deadline-millis" in flags:
        try:
            request["deadline_millis"] = int(flags["--deadline-millis"])
        except ValueError as error:
            raise ProtocolError() from error
    for flag in (
        "--agent",
        "--runtime-id",
        "--request-id",
        "--message",
    ):
        if flag in flags:
            request[flag[2:].replace("-", "_")] = flags[flag]
    if operation == "cancel" and "--request" in flags:
        if "--request-id" in flags:
            raise ProtocolError()
        payload = read_input(flags["--request"], limit=request_transport_limit(operation))
        if (
            not isinstance(payload, dict)
            or set(payload) != {"request_id"}
        ):
            raise ProtocolError()
        request.update(payload)
    if operation == "steer" and "--request" in flags:
        payload = read_input(
            flags["--request"], limit=request_transport_limit(operation)
        )
        expected = {"message"} if "--request-id" in flags else {"message", "request_id"}
        if not isinstance(payload, dict) or set(payload) != expected:
            raise ProtocolError()
        request.update(payload)
    if operation in CONFIG_OPERATIONS:
        if "--config" in flags:
            request["config"] = read_input(flags["--config"])
        else:
            payload = read_input(flags["--request"])
            if (
                not isinstance(payload, dict)
                or "config" not in payload
                or not payload.keys() <= {"config", "session_ref"}
            ):
                raise ProtocolError()
            request.update(payload)
    if "--session-ref" in flags:
        request["session_ref"] = read_input(flags["--session-ref"])
    if operation == "invoke":
        flag = next(iter(payload_flags))
        request[flag[2:]] = read_input(flags[flag])
    if operation in {"steer","cancel"} and "FABRIC_CONTROL_EXPIRES_AT_UNIX_MS" in os.environ:
        validate_request(request)
        try:
            expiry = int(os.environ["FABRIC_CONTROL_EXPIRES_AT_UNIX_MS"])
            if not 0 < expiry <= 2**64 - 1:
                raise ValueError("invalid control expiry")
        except ValueError:
            raise ProtocolError() from None
        monotonic_started = time.monotonic()
        remaining = min(
            request.get("timeout_seconds", 3.0), expiry / 1000 - time.time()
        )
        if remaining <= 0:
            raise ProtocolError(operation+"_failed", operation)
        request["timeout_seconds"] = remaining
        request["deadline_monotonic"] = monotonic_started + remaining
    encode_request(request)
    return request


def main(arguments: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if arguments is None else arguments
    operation = arguments[0] if arguments and arguments[0] in OPERATIONS else "unknown"
    response_limit = response_transport_limit()
    try:
        response_limit = int(
            os.environ.get("FABRIC_RESPONSE_LIMIT_BYTES", response_limit)
        )
        if response_limit <= 0:
            raise ProtocolError()
        request = parse_command(arguments)
        if transport.fcntl is None:
            raise ProtocolError("platform_unsupported", "transport", unsupported=True)
        socket_path = Path(os.environ.get("FABRIC_HOST_SOCKET", SOCKET_PATH))
        if operation == "serve":
            os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
            host = RuntimeServer(directory=socket_path.parent)
            asyncio.run(transport.serve(host, socket_path=socket_path))
            return 0
        response = asyncio.run(
            transport.client(
                request, socket_path=socket_path, response_limit=response_limit
            )
        )
    except Exception as error:
        if operation == "serve":
            print(
                str(error)
                if isinstance(error, ProtocolError)
                and error.code
                in (
                    "platform_unsupported",
                    "cleanup_unconfirmed",
                    "runtime_busy",
                )
                else "Fabric host could not start or shut down cleanly.",
                file=sys.stderr,
            )
            return 1
        if not isinstance(error, ProtocolError):
            error = ProtocolError()
        response = envelope(operation, error=error)
    encoded = encode_response(response, limit=response_limit)
    sys.stdout.write(encoded.decode("utf-8"))
    return 0 if decode_object(encoded)["status"] == "succeeded" else 1
