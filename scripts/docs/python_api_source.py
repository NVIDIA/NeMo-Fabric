# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select verified SDK source for documentation preceding an implementation merge."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys

SDK = Path("sdk/python/nemo-fabric-runtime/src")


def _metadata(root: Path) -> dict | None:
    path = root / ".github/python-api-docs-source.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if (
        not isinstance(data, dict)
        or set(data) != {"commit", "module"}
        or not isinstance(data["commit"], str)
        or not re.fullmatch(r"[0-9a-f]{40}", data["commit"])
        or not isinstance(data["module"], str)
        or not re.fullmatch(r"nemo_fabric\.[a-z_]+", data["module"])
    ):
        raise ValueError("invalid Python API documentation source metadata")
    return data


def required_commit(root: Path) -> str:
    metadata = _metadata(root)
    if (
        metadata is None
        or (root / SDK / (metadata["module"].replace(".", "/") + ".py")).is_file()
    ):
        return ""
    return metadata["commit"]


def sdk_source(root: Path) -> Path:
    expected = required_commit(root)
    if not expected:
        return root / SDK
    dependency = os.environ.get("NEMO_FABRIC_DOCS_SOURCE_ROOT")
    if not dependency:
        raise ValueError("set NEMO_FABRIC_DOCS_SOURCE_ROOT to the pinned SDK checkout")
    dependency = Path(dependency).resolve()
    actual = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=dependency, text=True, timeout=10
    ).strip()
    if actual != expected:
        raise ValueError("documentation SDK checkout does not match the pinned commit")
    metadata = _metadata(root)
    if not (
        dependency / SDK / (metadata["module"].replace(".", "/") + ".py")
    ).is_file():
        raise ValueError("documentation SDK checkout is missing the required module")
    return dependency / SDK


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    print(required_commit(root) if sys.argv[1:] == ["--commit"] else sdk_source(root))
