# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Process ownership and shutdown deadlines for managed OpenClaw Relay runs."""

import asyncio
import os
import signal
import threading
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


async def test_drain_leaves_jobs_alone_when_gateway_exits_in_grace(monkeypatch):
    process = MagicMock(spec=asyncio.subprocess.Process, returncode=None)

    async def normal_exit():
        process.returncode = 0
        return 0

    process.wait = AsyncMock(side_effect=normal_exit)
    stop_jobs = AsyncMock()
    monkeypatch.setattr(cleanup, "stop_background_jobs", stop_jobs)
    await cleanup.drain(process, 15)
    process.wait.assert_awaited_once()
    stop_jobs.assert_not_awaited()


async def test_mac_skips_job_that_no_longer_belongs_to_gateway(monkeypatch):
    process = MagicMock(pid=10, returncode=None)
    monkeypatch.setattr(cleanup.sys, "platform", "darwin")
    monkeypatch.setattr(cleanup, "_mac_jobs", MagicMock(side_effect=[[(10, 20)], []]))
    monkeypatch.setattr(os, "getpgid", lambda pid: pid)
    send = MagicMock()
    monkeypatch.setattr(os, "killpg", send)
    await cleanup.stop_background_jobs(process)
    send.assert_not_called()


@pytest.mark.parametrize("deny_groups", [False, True])
async def test_shutdown_cancellation_stops_signal_batch(monkeypatch, deny_groups):
    # Model a worker that has finished before the caller awaits its result.
    async def immediate(fn, *args):
        return fn(*args)

    monkeypatch.setattr(cleanup.asyncio, "to_thread", immediate)
    process = MagicMock(pid=10, returncode=None)
    monkeypatch.setattr(cleanup.sys, "platform", "linux")
    monkeypatch.setattr(cleanup, "_linux_jobs", lambda _: [(10, 20), (10, 30)])
    monkeypatch.setattr(cleanup, "_is_exec_job", lambda *_: True)
    monkeypatch.setattr(cleanup, "_group_members", lambda pid: [pid, pid + 1])
    monkeypatch.setattr(os, "getpgid", lambda pid: 20 if pid == 21 else pid)
    signals = []

    def send(pid, sig):
        signals.append(pid)
        task.cancel()

    def send_group(pid, sig):
        if deny_groups:
            raise PermissionError
        send(pid, sig)

    monkeypatch.setattr(os, "killpg", send_group)
    monkeypatch.setattr(os, "kill", send)
    task = asyncio.create_task(cleanup.stop_background_jobs(process))
    with pytest.raises(asyncio.CancelledError):
        await task
    assert signals == ([21] if deny_groups else [20])


async def test_fallback_stops_if_group_leader_is_replaced(monkeypatch):
    process = MagicMock(pid=10, returncode=None)
    monkeypatch.setattr(cleanup.sys, "platform", "linux")
    monkeypatch.setattr(cleanup, "_linux_jobs", lambda _: [(10, 20)])
    monkeypatch.setattr(cleanup, "_is_exec_job", MagicMock(side_effect=[True, False]))
    monkeypatch.setattr(cleanup, "_group_members", lambda pid: [pid, 21])
    monkeypatch.setattr(os, "getpgid", lambda _: 20)
    group = MagicMock(side_effect=PermissionError)
    send = MagicMock()
    monkeypatch.setattr(os, "killpg", group)
    monkeypatch.setattr(os, "kill", send)
    await cleanup.stop_background_jobs(process)
    group.assert_called_once_with(20, signal.SIGTERM)
    send.assert_not_called()


@pytest.mark.parametrize("exit_during", ["job", "members"])
async def test_gateway_exit_during_inspection_prevents_delivery(
    monkeypatch, exit_during
):
    process = MagicMock(pid=10, returncode=None)

    def inspect_job(*args):
        if exit_during == "job":
            process.returncode = 0
        return True

    def inspect_members(pid):
        process.returncode = 0
        return [pid]

    monkeypatch.setattr(cleanup.sys, "platform", "linux")
    monkeypatch.setattr(cleanup, "_linux_jobs", lambda _: [(10, 20)])
    monkeypatch.setattr(cleanup, "_is_exec_job", inspect_job)
    monkeypatch.setattr(cleanup, "_group_members", inspect_members)
    monkeypatch.setattr(os, "getpgid", lambda pid: pid)
    group = MagicMock(side_effect=PermissionError)
    send = MagicMock()
    monkeypatch.setattr(os, "killpg", group)
    monkeypatch.setattr(os, "kill", send)
    await cleanup.stop_background_jobs(process)
    assert process.returncode == 0
    assert group.call_count == int(exit_during == "members")
    send.assert_not_called()


@pytest.mark.parametrize("fallback", [False, True])
async def test_cancel_during_inspection_does_not_signal_after_return(
    monkeypatch, fallback
):
    process = MagicMock(pid=10, returncode=None)
    loop = asyncio.get_running_loop()
    inspecting = asyncio.Event()
    release = threading.Event()
    finished = asyncio.Event()

    def inspect(*args):
        loop.call_soon_threadsafe(inspecting.set)
        try:
            assert release.wait(5)
            return [20] if fallback else True
        finally:
            loop.call_soon_threadsafe(finished.set)

    monkeypatch.setattr(cleanup.sys, "platform", "linux")
    monkeypatch.setattr(cleanup, "_linux_jobs", lambda _: [(10, 20)])
    monkeypatch.setattr(
        cleanup, "_is_exec_job", (lambda *_: True) if fallback else inspect
    )
    monkeypatch.setattr(cleanup, "_group_members", inspect)
    monkeypatch.setattr(os, "getpgid", lambda pid: pid)
    group = MagicMock(side_effect=PermissionError)
    send = MagicMock()
    monkeypatch.setattr(os, "killpg", group)
    monkeypatch.setattr(os, "kill", send)
    task = asyncio.create_task(cleanup.stop_background_jobs(process))
    try:
        await asyncio.wait_for(inspecting.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    await asyncio.wait_for(finished.wait(), 5)
    assert group.call_count == int(fallback)
    send.assert_not_called()
