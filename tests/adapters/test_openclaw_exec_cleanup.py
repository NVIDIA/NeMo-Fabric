# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Process ownership and shutdown deadlines for managed OpenClaw Relay runs."""

import asyncio
import os
import signal
from unittest.mock import AsyncMock, MagicMock

import pytest
from nemo_fabric_adapters.openclaw import _exec_cleanup as cleanup
from nemo_fabric_adapters.openclaw import adapter

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")


@pytest.mark.parametrize("deny_groups", [False, True])
async def test_only_signals_detached_exec_jobs_of_owned_broker(
    tmp_path, monkeypatch, deny_groups
):
    def record(pid, name, data):
        path = tmp_path / str(pid) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    record(10, "task/10/children", b"20 21 22")
    record(20, "cmdline", b"node\0/opt/openclaw/dist/process/spawn-broker/worker.js\0")
    record(20, "environ", b"OPENCLAW_SHELL=exec\0")
    record(22, "cmdline", b"sh\0-c\0sleep 30\0")
    record(21, "cmdline", b"node\0/opt/other.js\0")
    record(21, "task/21/children", b"35")
    record(20, "task/20/children", b"30 31 32 33 34")
    record(30, "task/30/children", b"40 41")
    record(40, "task/40/children", b"42")
    record(31, "environ", b"OPENCLAW_SHELL=helper\0")
    for pid in (22, 30, 32, 34, 35):
        record(pid, "environ", b"OPENCLAW_SHELL=exec\0")

    def group(pid):
        if pid == 33:
            raise ProcessLookupError
        return {32: 20, 40: 30, 42: 30}.get(pid, pid)

    signals = []

    def send_group(pid, sig):
        if deny_groups:
            raise PermissionError
        signals.append(("group", pid, sig))

    monkeypatch.setattr(cleanup, "_PROC", tmp_path)
    monkeypatch.setattr(cleanup.sys, "platform", "linux")
    monkeypatch.setattr(os, "getpgid", group)
    monkeypatch.setattr(os, "killpg", send_group)
    monkeypatch.setattr(os, "kill", lambda pid, sig: signals.append(("pid", pid, sig)))
    await cleanup.stop_background_jobs(MagicMock(pid=10, returncode=None))

    if deny_groups:
        assert signals == [("pid", pid, signal.SIGTERM) for pid in (42, 40, 30, 34, 22)]
    else:
        assert signals == [("group", pid, signal.SIGTERM) for pid in (30, 34, 22)]


@pytest.mark.parametrize(
    "atif,storage", [(False, []), (True, []), (True, [{"type": "http"}])]
)
async def test_only_intervenes_for_stalled_atif_shutdown(monkeypatch, atif, storage):
    runtime = adapter.OpenClawRuntime()
    runtime._shutdown_timeout = 0.15
    process = MagicMock(spec=asyncio.subprocess.Process, pid=1234, returncode=None)
    runtime._process = process
    runtime._relay_plugin = MagicMock(
        invoked=False,
        plugin_config={
            "components": [
                {
                    "kind": "observability",
                    "config": {"atif": {"enabled": atif, "storage": storage}},
                }
            ]
        },
    )
    exited = asyncio.Event()
    process.wait = AsyncMock(side_effect=exited.wait)

    def signal_gateway(pid, sig, **kwargs):
        if sig == signal.SIGKILL and process.returncode is None:
            exited.set()
            process.returncode = -sig

    async def drain(gateway):
        assert gateway is process
        exited.set()
        process.returncode = 0

    stop_jobs = AsyncMock(side_effect=drain)
    monkeypatch.setattr(adapter.common_utils, "signal_process_group", signal_gateway)
    monkeypatch.setattr(cleanup, "stop_background_jobs", stop_jobs)
    await asyncio.wait_for(runtime.stop(), timeout=1)
    assert stop_jobs.await_count == int(atif)
    assert process.returncode == (0 if atif else -signal.SIGKILL)


@pytest.mark.skipif(
    cleanup.sys.platform != "darwin", reason="macOS OpenClaw shell snapshots"
)
async def test_mac_discovery_excludes_other_shells(tmp_path):
    snapshot = tmp_path / "cache/shell-snapshots" / ("a" * 64 + ".sh")
    job = await asyncio.create_subprocess_exec(
        "/bin/zsh",
        "-f",
        "-c",
        f"if [ -r '{snapshot}' ]; then . '{snapshot}'; fi\nsleep 15; true",
        start_new_session=True,
    )
    try:
        helper = await asyncio.create_subprocess_exec(
            "/bin/zsh", "-f", "-c", "sleep 15; true", start_new_session=True
        )
        try:
            jobs = cleanup._mac_jobs(os.getpid())
            assert (os.getpid(), job.pid) in jobs
            assert (os.getpid(), helper.pid) not in jobs
        finally:
            os.killpg(helper.pid, signal.SIGTERM)
            await helper.wait()
    finally:
        os.killpg(job.pid, signal.SIGTERM)
        await job.wait()
