# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Find detached OpenClaw exec jobs that hold up a managed Gateway drain."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
from pathlib import Path


_PROC = Path("/proc")


def _children(pid: int) -> list[int]:
    # Both the Gateway and its spawn broker launch commands on the main thread.
    try:
        return [
            int(child)
            for child in (_PROC / f"{pid}/task/{pid}/children").read_bytes().split()
        ]
    except (OSError, ValueError):
        return []


def _linux_jobs(gateway: int) -> list[tuple[int, int]]:
    jobs = []
    for child in _children(gateway):
        try:
            argv = (_PROC / f"{child}/cmdline").read_bytes().split(b"\0")
            if len(argv) > 1 and argv[1].endswith(
                b"/dist/process/spawn-broker/worker.js"
            ):
                jobs.extend((child, pid) for pid in _children(child))
            else:
                # A Gateway can also start without the broker.
                jobs.append((gateway, child))
        except OSError:
            continue
    return jobs


def _mac_jobs(gateway: int) -> list[tuple[int, int]]:
    # On macOS 2026.9.34 starts the exec shell directly. Ask only for PIDs.
    result = subprocess.run(
        [
            "/usr/bin/pgrep",
            "-P",
            str(gateway),
            "-f",
            r"^(/[^ ]*/)?(ba|z|da|k)?sh ([-a-z]+ )*-c if \[ -r .*"
            r"/cache/shell-snapshots/[0-9a-f]+[.]sh",
        ],
        capture_output=True,
        timeout=0.5,
        check=False,
    )
    return [(gateway, int(pid)) for pid in result.stdout.split() if pid.isdigit()]


def _signal_members(leader: int) -> None:
    # OpenShell can deny killpg. Visit the server before its shell so the
    # shell can reap it. Bound the work even if a job keeps spawning children.
    members = [leader]
    for pid in members:
        for child in _children(pid):
            try:
                if child > 1 and os.getpgid(child) == leader:
                    members.append(child)
            except OSError:
                continue
            if len(members) >= 256:
                break
        if len(members) >= 256:
            break
    for pid in reversed(members):
        try:
            if os.getpgid(pid) == leader:
                os.kill(pid, signal.SIGTERM)
        except OSError:
            continue


def _signal_job(gateway: int, parent: int, pid: int) -> None:
    if pid <= 1 or pid in (gateway, parent) or os.getpgid(pid) != pid:
        return
    if sys.platform == "linux":
        if (
            parent != gateway and parent not in _children(gateway)
        ) or pid not in _children(parent):
            return
        # The broker also launches helpers. Only exec sets this marker.
        if b"OPENCLAW_SHELL=exec" not in (_PROC / f"{pid}/environ").read_bytes().split(
            b"\0"
        ):
            return
    try:
        os.killpg(pid, signal.SIGTERM)
    except PermissionError:
        if sys.platform == "linux":
            _signal_members(pid)


async def drain(process: asyncio.subprocess.Process, timeout: float) -> None:
    """Give OpenClaw time to drain before stopping jobs that block Relay."""
    try:
        await asyncio.wait_for(process.wait(), min(2.0, timeout / 3))
        return
    except TimeoutError:
        if process.returncode is None:
            await stop_background_jobs(process)
    await process.wait()


async def stop_background_jobs(process: asyncio.subprocess.Process) -> None:
    """Best effort only. Never signal a group after the Gateway has exited."""
    if sys.platform not in {"linux", "darwin"}:
        return
    discover = _linux_jobs if sys.platform == "linux" else _mac_jobs
    try:
        jobs = await asyncio.to_thread(discover, process.pid)
    except (OSError, subprocess.TimeoutExpired):
        return
    for parent, pid in jobs:
        if process.returncode is not None:
            return
        try:
            _signal_job(process.pid, parent, pid)
        except OSError:
            # Jobs can finish or become inaccessible during discovery.
            continue
