# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import time
from unittest.mock import AsyncMock

import pytest
from nemo_fabric.runtime_server import cli, transport
from nemo_fabric.runtime_server.protocol import ProtocolError

OPERATION = "steer"

@pytest.fixture(autouse=True, params=["steer", "cancel"])
def control_operation_fixture(request, monkeypatch):
    monkeypatch.setitem(globals(), "OPERATION", request.param)



def test_provider_expiry_includes_guest_input_read(monkeypatch):
    clock = [100.0]
    os.environ["FABRIC_CONTROL_EXPIRES_AT_UNIX_MS"] = "103000"
    monkeypatch.setattr(time, "time", lambda: clock[0])

    def read_input(_, *, limit):
        clock[0] = 104.0
        return dict(
            request_id="q", **({"message": "Tuesday"} if OPERATION == "steer" else {})
        )

    monkeypatch.setattr(cli, "read_input", read_input)
    with pytest.raises(ProtocolError) as error:
        cli.parse_command(
            [
                OPERATION,
                "--agent",
                "a",
                "--runtime-id",
                "r",
                "--request",
                "-",
                "--timeout-seconds",
                "3",
            ]
        )
    assert error.value.code == OPERATION + "_failed"


def test_provider_expiry_becomes_guest_monotonic_deadline(monkeypatch):
    os.environ["FABRIC_CONTROL_EXPIRES_AT_UNIX_MS"] = "102000"
    monkeypatch.setattr(time, "time", lambda: 100.5)
    args = [
        OPERATION,
        "--agent",
        "a",
        "--runtime-id",
        "r",
        "--request-id",
        "q",
        "--timeout-seconds",
        "3",
    ]
    if OPERATION == "steer":
        args += ["--message", "Tuesday"]
    before = time.monotonic()
    request = cli.parse_command(args)
    assert request["timeout_seconds"] == 1.5
    assert before + 1.4 < request["deadline_monotonic"] <= time.monotonic() + 1.5


@pytest.mark.skipif(transport.fcntl is None, reason="Unix socket transport")
async def test_transport_preserves_provider_expiry_before_connect(
    monkeypatch, socket_path
):
    connect = AsyncMock()
    monkeypatch.setattr(transport.asyncio, "open_unix_connection", connect)
    request = dict(
        interface_version=2,
        operation=OPERATION,
        agent="a",
        runtime_id="r",
        request_id="q",
        timeout_seconds=3.0,
        deadline_monotonic=time.monotonic() - 1,
    )
    if OPERATION == "steer":
        request["message"] = "Tuesday"
    response = await transport.client(request, socket_path=socket_path)
    assert response["status"] == "failed"
    assert response["error"]["effects"] == "none"
    connect.assert_not_awaited()


def test_clock_read_pause_cannot_extend_provider_expiry(monkeypatch):
    os.environ["FABRIC_CONTROL_EXPIRES_AT_UNIX_MS"] = "102000"
    clocks = {"monotonic": 10.0}

    def wall_clock():
        # A scheduling pause after reading wall time advances monotonic time.
        clocks["monotonic"] += 3.0
        return 100.5

    monkeypatch.setattr(time, "monotonic", lambda: clocks["monotonic"])
    monkeypatch.setattr(time, "time", wall_clock)
    args = [
        OPERATION,
        "--agent",
        "a",
        "--runtime-id",
        "r",
        "--request-id",
        "q",
        "--timeout-seconds",
        "3",
    ]
    if OPERATION == "steer":
        args += ["--message", "Tuesday"]
    request = cli.parse_command(args)
    assert request["deadline_monotonic"] == 11.5
    assert request["deadline_monotonic"] < time.monotonic()


@pytest.mark.parametrize("timeout", ["inf", "nan", "301"])
def test_provider_expiry_does_not_validate_an_invalid_timeout(monkeypatch, timeout):
    os.environ["FABRIC_CONTROL_EXPIRES_AT_UNIX_MS"] = "102000"
    monkeypatch.setattr(time, "time", lambda: 100.0)
    args = [
        OPERATION,
        "--agent",
        "a",
        "--runtime-id",
        "r",
        "--request-id",
        "q",
        "--timeout-seconds",
        timeout,
    ]
    if OPERATION == "steer":
        args += ["--message", "Tuesday"]
    with pytest.raises(ProtocolError):
        cli.parse_command(args)


def test_control_rejects_conflicting_flags_before_reading_stdin(monkeypatch):
    def read_input(*args, **kwargs):
        pytest.fail("conflicting flags must fail before stdin is read")

    monkeypatch.setattr(cli, "read_input", read_input)
    args = [
        OPERATION,
        "--agent",
        "a",
        "--runtime-id",
        "r",
        "--request-id",
        "q",
        "--request",
        "-",
    ]
    if OPERATION == "steer":
        args += ["--message", "Tuesday"]
    with pytest.raises(ProtocolError):
        cli.parse_command(args)
