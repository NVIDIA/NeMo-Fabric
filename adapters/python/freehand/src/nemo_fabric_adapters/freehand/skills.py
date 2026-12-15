# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Make explicitly configured skills discoverable to FreeHand.

Each skills.paths entry may identify a SKILL.md file, a skill directory, or a
parent containing skill directories. Relative paths resolve against the
configuration's base directory. FreeHand's native front-matter parser extracts
metadata from the first 8,000 characters of each file; descriptions are limited
to 500 characters. Duplicate names collapse to one entry, with the last winning.

The resulting <skills> catalog lists names, descriptions, and file paths rather
than full skill instructions. The adapter appends it to the persistent system prompt
so compaction preserves discovery and FreeHand can read relevant files through bash as needed. Missing or unreadable
skills fail explicitly. Files are not copied, so their paths must be accessible
inside the execution environment.

This module handles only explicit skills. It does not manage FreeHand's bundled
or agent-generated skills, and rejects Fabric's directories, bundled, duplicates,
and skill extension options when supplied.
"""

from pathlib import Path

from nemo_fabric_adapters.common.lifecycle import LifecycleError


def skill_context(config, base_dir):
    selected = config.skills
    if selected is None:
        return ""
    if selected.extensions or any(
        value is not None
        for value in (selected.directories, selected.bundled, selected.duplicates)
    ):
        raise LifecycleError(
            "freehand_unsupported_skills", "Only explicit skills.paths are supported"
        )
    from freehand.session import front_matter

    files = []
    for entry in selected.paths:
        path = Path(entry).expanduser()
        if not path.is_absolute():
            path = Path(base_dir) / path
        path = path.resolve()
        found = (
            [path]
            if path.is_file() and path.name == "SKILL.md"
            else (
                [path / "SKILL.md"]
                if (path / "SKILL.md").is_file()
                else sorted(p for p in path.glob("*/SKILL.md") if p.is_file())
            )
        )
        if not found:
            raise LifecycleError(
                "freehand_skill_not_found",
                "A configured skill path contains no SKILL.md",
            )
        files.extend(found)
    rows = {}
    for path in files:
        try:
            with path.open(encoding="utf-8", errors="replace") as stream:
                meta = front_matter(stream.read(8000))
        except (OSError, UnicodeError):
            raise LifecycleError(
                "freehand_skill_invalid", "A configured skill could not be read"
            ) from None
        name = meta.get("name") or path.parent.name
        description = " ".join((meta.get("description") or "").split())[:500]
        rows[name] = f"- {name}: {description} ({path})"
    return (
        (
            "<skills>\nInstructions the person keeps for particular kinds of task, "
            "one file each. Read a file when your task matches its description.\n"
            + "\n".join(rows.values())
            + "\n</skills>"
        )
        if rows
        else ""
    )
