# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retain native execution evidence before the temporary session is removed."""

import os
import shutil
import stat
from pathlib import Path
from tempfile import mkdtemp

from nemo_fabric_adapter_contract.models import AgentArtifact


def export_evidence(agent, context):
    if context.artifacts.root is None:
        return [], ["artifact_root_missing"]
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
    artifacts = []
    errors = []
    for source, kind in sources:
        destination = directory / source.name
        try:
            fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    continue
                with destination.open("xb") as output:
                    os.fchmod(output.fileno(), 0o600)
                    shutil.copyfileobj(stream, output)
        except FileNotFoundError:
            # Native traces are not created when the provider was never called.
            if source.exists():
                errors.append(f"{source.name}:copy_failed")
            destination.unlink(missing_ok=True)
            continue
        except OSError:
            errors.append(f"{source.name}:copy_failed")
            try:
                destination.unlink(missing_ok=True)
            except OSError:
                errors.append(f"{source.name}:partial_cleanup_failed")
            continue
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
