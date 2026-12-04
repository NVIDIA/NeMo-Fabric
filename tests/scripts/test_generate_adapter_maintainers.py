# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/ci"))
from generate_adapter_maintainers import (  # noqa: E402
    END,
    START,
    generate_maintainers,
    read_maintainers,
)


@pytest.fixture
def maintainer_repo(tmp_path: Path) -> Path:
    (tmp_path / "MAINTAINERS").write_text(
        "EXAMPLE\nA: example.adapter\nT: 0\n"
        "M: First Maintainer <first@nvidia.com>\nG: @first\nM: Second Maintainer <second@nvidia.com>\nG: @second\n"
        "S: Maintained\nF: adapters/python/example/\n"
        "F: tests/adapters/test_example*.py\n",
        encoding="utf-8",
    )
    codeowners = tmp_path / ".github/CODEOWNERS"
    codeowners.parent.mkdir()
    codeowners.write_text(
        f"* @org/reviewers\n{START}\n{END}\n/docs/ @org/docs\n",
        encoding="utf-8",
    )
    descriptor = tmp_path / "adapters/python/example/example.fabric-adapter.json"
    descriptor.parent.mkdir(parents=True)
    descriptor.write_text(
        '{\n  "adapter_id": "example.adapter",\n  "runner": {"module": "example"}\n}\n',
        encoding="utf-8",
    )
    return tmp_path


def test_generation_preserves_contract_and_other_ownership(maintainer_repo: Path):
    root = maintainer_repo
    generate_maintainers(root)
    descriptor = root / "adapters/python/example/example.fabric-adapter.json"
    data = json.loads(descriptor.read_bytes())
    assert data["runner"] == {"module": "example"}
    assert data["maintenance"] == {
        "tier": 0,
        "status": "Maintained",
        "maintainers": [
            {
                "name": "First Maintainer",
                "email": "first@nvidia.com",
                "github": "first",
            },
            {
                "name": "Second Maintainer",
                "email": "second@nvidia.com",
                "github": "second",
            },
        ],
    }
    assert '"runner": {"module": "example"}' in descriptor.read_text()
    owners = (root / ".github/CODEOWNERS").read_text()
    assert owners.startswith("* @org/reviewers\n")
    assert owners.endswith("/docs/ @org/docs\n")
    assert (
        "/adapters/python/example/ @nvidia/nemo-fabric-reviewers @first @second"
        in owners
    )
    assert (
        "/tests/adapters/test_example*.py @nvidia/nemo-fabric-reviewers @first @second"
        in owners
    )
    generate_maintainers(root, check=True)


def test_ownership_change_is_detected_and_regenerated_without_check_writes(
    maintainer_repo: Path,
):
    root = maintainer_repo
    generate_maintainers(root)
    registry = root / "MAINTAINERS"
    registry.write_text(registry.read_text().replace("@first", "@replacement"))
    files = [root / ".github/CODEOWNERS", *root.glob("adapters/*/*/*.json")]
    before = [path.read_bytes() for path in files]
    with pytest.raises(ValueError, match="Stale maintainer"):
        generate_maintainers(root, check=True)
    assert [path.read_bytes() for path in files] == before
    generate_maintainers(root)
    generate_maintainers(root, check=True)
    assert "@replacement" in files[0].read_text()
    assert (
        json.loads(files[1].read_bytes())["maintenance"]["maintainers"][0]["github"]
        == "replacement"
    )


@pytest.mark.parametrize(
    "directory",
    [
        "crates/fabric-cli/assets/adapters/example",
        "examples/harbor/swebench/adapters/example",
    ],
)
def test_scaffold_and_example_copies_receive_maintenance(
    maintainer_repo: Path, directory: str
):
    copy = maintainer_repo / directory / "example.fabric-adapter.json"
    copy.parent.mkdir(parents=True)
    copy.write_text(
        '{\n  "adapter_id": "example.adapter",\n  "runner": {"module": "copy"}\n}\n'
    )
    registry = maintainer_repo / "MAINTAINERS"
    registry.write_text(registry.read_text() + f"F: {directory}/\n")
    generate_maintainers(maintainer_repo)
    data = json.loads(copy.read_bytes())
    assert data["runner"] == {"module": "copy"}
    assert data["maintenance"]["maintainers"][0]["email"] == "first@nvidia.com"
    copy.write_text(copy.read_text().replace("first@nvidia.com", "stale@nvidia.com"))
    with pytest.raises(ValueError, match="Stale maintainer"):
        generate_maintainers(maintainer_repo, check=True)
    generate_maintainers(maintainer_repo)
    generate_maintainers(maintainer_repo, check=True)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("S: Maintained\n", "", "Incomplete"),
        ("T: 0", "T: 1", "tier-0"),
        ("G: @first", "G: first", "Invalid GitHub"),
        ("first@nvidia.com", "first@example.com", "Invalid maintainer"),
        ("G: @first\n", "", "one GitHub handle"),
        ("T: 0", "T: 0\nT: 0", "Duplicate"),
        ("F: tests/adapters/test_example*.py", "F: ../main", "Unsupported ownership"),
        ("A: example.adapter", "A: unknown.adapter", "Unknown adapter"),
        ("F: adapters/python/example/", "F: adapters/python/other/", "Missing adapter"),
    ],
)
def test_invalid_registry_fails_before_writing(
    maintainer_repo: Path, old: str, new: str, message: str
):
    registry = maintainer_repo / "MAINTAINERS"
    registry.write_text(registry.read_text().replace(old, new))
    owners = maintainer_repo / ".github/CODEOWNERS"
    original = owners.read_bytes()
    with pytest.raises(ValueError, match=message):
        generate_maintainers(maintainer_repo)
    assert owners.read_bytes() == original


def test_committed_ownership_matches_registry():
    root = Path(__file__).resolve().parents[2]
    generate_maintainers(root, check=True)
    entries = read_maintainers(root / "MAINTAINERS")
    assert {entry["A"] for entry in entries} == {
        "nvidia.fabric.claude",
        "nvidia.fabric.codex",
        "nvidia.fabric.hermes",
        "nvidia.fabric.openclaw",
        "nvidia.fabric.pi",
    }
