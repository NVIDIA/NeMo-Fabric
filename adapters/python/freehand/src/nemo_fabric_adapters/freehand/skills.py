# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Expose explicitly selected skills using Freehand's native metadata format."""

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
                else sorted(path.glob("*/SKILL.md"))
            )
        )
        if not found:
            raise LifecycleError(
                "freehand_skill_not_found",
                "A configured skill path contains no SKILL.md",
            )
        files.extend(found)
    files = list(dict.fromkeys(files))
    if len(files) > 32:
        raise LifecycleError(
            "freehand_skill_limit", "At most 32 skills can be configured"
        )
    names, rows = set(), []
    for path in files:
        try:
            with path.open(encoding="utf-8") as stream:
                meta = front_matter(stream.read(8000))
        except (OSError, UnicodeError):
            raise LifecycleError(
                "freehand_skill_invalid", "A configured skill could not be read"
            ) from None
        name = meta.get("name", "").strip()
        description = " ".join(meta.get("description", "").split())[:500]
        if not name or len(name) > 128 or not description:
            raise LifecycleError(
                "freehand_skill_invalid",
                "Each skill needs a name and description in front matter",
            )
        if name in names:
            raise LifecycleError(
                "freehand_skill_duplicate", "Configured skills must have distinct names"
            )
        names.add(name)
        rows.append(f"- {name}: {description} ({path})")
    return (
        (
            "<skills>\nRead the matching SKILL.md with bash before performing its task.\n"
            + "\n".join(rows)
            + "\n</skills>"
        )
        if rows
        else ""
    )
