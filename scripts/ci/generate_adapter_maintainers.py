# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synchronize Linux-style MAINTAINERS with descriptors and GitHub CODEOWNERS."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


START = "# BEGIN GENERATED ADAPTER MAINTAINERS"
END = "# END GENERATED ADAPTER MAINTAINERS"
REVIEWERS = "@nvidia/nemo-fabric-reviewers"


def read_maintainers(path: Path) -> list[dict]:
    entries = []
    entry: dict | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        if not re.match(r"^[A-Z]: ", line):
            entry = {"title": line, "M": [], "G": [], "F": []}
            entries.append(entry)
            continue
        key, value = line.split(": ", 1)
        if entry is None or key not in {"A", "T", "M", "G", "S", "F"}:
            raise ValueError(f"Invalid MAINTAINERS field: {line}")
        if key in {"M", "G", "F"}:
            entry[key].append(value)
        elif key in entry:
            raise ValueError(f"Duplicate MAINTAINERS field: {line}")
        else:
            entry[key] = value
    ids = set()
    for entry in entries:
        if not all(entry.get(key) for key in ("A", "T", "M", "G", "S", "F")):
            raise ValueError(f"Incomplete MAINTAINERS entry: {entry['title']}")
        if entry["A"] in ids:
            raise ValueError(f"Duplicate adapter ID: {entry['A']}")
        ids.add(entry["A"])
        if entry["T"] != "0" or entry["S"] != "Maintained":
            raise ValueError("Expected a Maintained tier-0 harness adapter")
        maintainers = []
        if len(entry["M"]) != len(entry["G"]):
            raise ValueError("Each maintainer requires one GitHub handle")
        for value, github in zip(entry["M"], entry["G"], strict=True):
            match = re.fullmatch(r"(.+) <([A-Za-z0-9._%+-]+@nvidia\.com)>", value)
            if not match:
                raise ValueError(f"Invalid maintainer: {value}")
            if not re.fullmatch(r"@[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", github):
                raise ValueError(f"Invalid GitHub handle: {github}")
            maintainers.append(
                {"name": match[1], "email": match[2], "github": github[1:]}
            )
        entry["maintenance"] = {
            "tier": 0,
            "status": entry["S"],
            "maintainers": maintainers,
        }
        for pattern in entry["F"]:
            if not pattern.startswith(
                (
                    "adapters/",
                    "tests/",
                    "crates/fabric-cli/assets/adapters/",
                    "examples/harbor/swebench/adapters/",
                )
            ) or re.search(r"\s|\.\.|[!#\\\[\]]", pattern):
                raise ValueError(f"Unsupported ownership pattern: {pattern}")
    if not entries:
        raise ValueError("No adapter maintainers found")
    return entries


def generate_maintainers(root: Path, *, check: bool = False) -> None:
    entries = read_maintainers(root / "MAINTAINERS")
    descriptors = {}
    for pattern in (
        "adapters/*/*/*.fabric-adapter.json",
        "crates/fabric-cli/assets/adapters/*/*.fabric-adapter.json",
        "examples/harbor/swebench/adapters/*/*.fabric-adapter.json",
    ):
        for path in sorted(root.glob(pattern)):
            data = json.loads(path.read_bytes())
            descriptors.setdefault(data["adapter_id"], []).append((path, data))
    updates = {}
    lines = [START, "# Generated from MAINTAINERS; run just adapter-maintainers."]
    for entry in entries:
        if entry["A"] not in descriptors:
            raise ValueError(f"Unknown adapter ID: {entry['A']}")
        for path, data in descriptors[entry["A"]]:
            package = path.parent.relative_to(root).as_posix() + "/"
            if package not in entry["F"]:
                raise ValueError(f"Missing adapter package ownership: {package}")
            if data.get("maintenance") != entry["maintenance"]:
                # Preserve the descriptor's existing formatting and unrelated fields.
                original = path.read_text(encoding="utf-8")
                block = json.dumps(entry["maintenance"], indent=2).replace("\n", "\n  ")
                if "maintenance" in data:
                    match = re.search(r'(?m)^  "maintenance":\s*', original)
                    if not match:
                        raise ValueError(
                            f"Expected an indented maintenance field in {path}"
                        )
                    _, end = json.JSONDecoder().raw_decode(original[match.end() :])
                    updates[path] = (
                        original[: match.end()] + block + original[match.end() + end :]
                    )
                else:
                    updates[path] = original.replace(
                        "{", f'{{\n  "maintenance": {block},', 1
                    )
        owners = " ".join(
            "@" + item["github"] for item in entry["maintenance"]["maintainers"]
        )
        lines.append(f"# {entry['title']}")
        lines.extend(f"/{pattern} {REVIEWERS} {owners}" for pattern in entry["F"])
    lines.append(END)
    codeowners = root / ".github/CODEOWNERS"
    original = codeowners.read_text(encoding="utf-8")
    if original.count(START) != 1 or original.count(END) != 1:
        raise ValueError("Expected one generated adapter block in CODEOWNERS")
    before, rest = original.split(START)
    _, after = rest.split(END)
    updates[codeowners] = before + "\n".join(lines) + after
    stale = [
        path
        for path, value in updates.items()
        if path.read_text(encoding="utf-8") != value
    ]
    if check and stale:
        raise ValueError(
            "Stale maintainer metadata; run just adapter-maintainers and just adapter-catalog"
        )
    for path in stale:
        path.write_text(updates[path], encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        generate_maintainers(Path(__file__).resolve().parents[2], check=args.check)
    except (ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
