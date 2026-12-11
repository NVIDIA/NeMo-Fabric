# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export optional native evidence within a declared byte and time budget."""

import os
import stat
import time
from pathlib import Path
from tempfile import mkdtemp

from nemo_fabric_adapter_contract.models import AgentArtifact

DEFAULT_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_TIMEOUT_SECONDS = 10.0
_CHUNK_BYTES = 64 * 1024


class _CaptureBudgetExceeded(Exception):
    pass


def export_evidence(
    agent,
    context,
    *,
    max_bytes=DEFAULT_MAX_BYTES,
    timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
    cancelled=None,
):
    if context.artifacts.root is None:
        return [], ["artifact_root_missing"]
    deadline = time.monotonic() + timeout_seconds
    if context.deadline_millis is not None:
        deadline = min(
            deadline,
            time.monotonic() + max(0, context.deadline_millis / 1000 - time.time()),
        )
    if cancelled is not None and cancelled.is_set():
        return [], ["capture_time_budget_exceeded"]
    root = Path(context.artifacts.root)
    try:
        root.mkdir(parents=True, exist_ok=True)
        # A fresh direct child avoids following an agent-created `freehand`
        # symlink. The configured artifact root itself is caller-trusted.
        directory = Path(mkdtemp(prefix="freehand-", dir=root))
    except OSError:
        return [], ["artifact_directory_unavailable"]
    sources = (
        (agent.h / "transcript.json", "native_transcript"),
        (agent.log_dir / "journal.jsonl", "native_journal"),
        (agent.trace.blobs, "native_call_trace"),
        (agent.trace.requests, "native_call_trace"),
    )
    artifacts, errors = [], []
    remaining = max_bytes
    for source, kind in sources:
        if time.monotonic() >= deadline or (
            cancelled is not None and cancelled.is_set()
        ):
            errors.append("capture_time_budget_exceeded")
            break
        destination = directory / source.name
        opened_source = created_destination = complete = False
        try:
            fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            opened_source = True
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode):
                    errors.append(f"{source.name}:not_a_regular_file")
                    continue
                if info.st_size > remaining:
                    errors.append(f"{source.name}:capture_byte_budget_exceeded")
                    continue
                with destination.open("xb") as output:
                    created_destination = True
                    os.fchmod(output.fileno(), 0o600)
                    while True:
                        if time.monotonic() >= deadline or (
                            cancelled is not None and cancelled.is_set()
                        ):
                            raise _CaptureBudgetExceeded("capture_time_budget_exceeded")
                        data = stream.read(min(_CHUNK_BYTES, remaining + 1))
                        if not data:
                            break
                        if len(data) > remaining:
                            raise _CaptureBudgetExceeded("capture_byte_budget_exceeded")
                        if time.monotonic() >= deadline or (
                            cancelled is not None and cancelled.is_set()
                        ):
                            raise _CaptureBudgetExceeded("capture_time_budget_exceeded")
                        output.write(data)
                        remaining -= len(data)
                complete = True
        except FileNotFoundError:
            # Native traces may not exist when the provider was never called.
            if opened_source:
                errors.append(f"{source.name}:copy_failed")
        except _CaptureBudgetExceeded as error:
            errors.append(f"{source.name}:{error}")
        except OSError:
            errors.append(f"{source.name}:copy_failed")
        finally:
            if created_destination and not complete:
                try:
                    destination.unlink(missing_ok=True)
                except OSError:
                    errors.append(f"{source.name}:partial_cleanup_failed")
        if complete:
            artifacts.append(
                AgentArtifact(
                    name=source.name,
                    kind=kind,
                    path=destination.relative_to(root).as_posix(),
                    media_type="application/json"
                    if source.suffix == ".json"
                    else "application/x-ndjson",
                )
            )
    return artifacts, errors
