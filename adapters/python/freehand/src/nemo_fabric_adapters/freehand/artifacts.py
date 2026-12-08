# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retain native execution evidence before the temporary session is removed."""

import os
import shutil
import stat
from pathlib import Path
from uuid import uuid4

from nemo_fabric_adapter_contract.models import AgentArtifact


def export_evidence(agent, context):
    if context.artifacts.root is None:
        return []
    root = Path(context.artifacts.root)
    directory = root / "freehand" / uuid4().hex
    try:
        directory.mkdir(parents=True, mode=0o700)
    except OSError:
        return []
    sources = (
        (agent.h / "transcript.json", "native_transcript"),
        (agent.log_dir / "journal.jsonl", "native_journal"),
        (agent.trace.blobs, "native_call_trace"),
        (agent.trace.requests, "native_call_trace"),
    )
    artifacts = []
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
        except OSError:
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
    return artifacts
