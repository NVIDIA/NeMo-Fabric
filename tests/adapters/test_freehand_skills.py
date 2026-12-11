# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from nemo_fabric_adapter_contract import models as contract
from nemo_fabric_adapters.common.lifecycle import LifecycleError
from nemo_fabric_adapters.freehand.skills import skill_context


pytestmark = pytest.mark.usefixtures("requires_freehand")


@pytest.fixture(name="skill")
def skill_fixture(tmp_path):
    folder = tmp_path / "review"
    folder.mkdir()
    skill = folder / "SKILL.md"
    skill.write_text(
        "---\nname: review\ndescription: Review code carefully.\n---\nCite evidence."
    )
    return skill


@pytest.mark.parametrize("selection", ["file", "directory", "collection"])
def test_explicit_skill_paths(skill, tmp_path, selection):
    path = {"file": skill, "directory": skill.parent, "collection": tmp_path}[selection]
    config = contract.AgentConfig(
        skills=contract.AgentSkillConfig(paths=[path.relative_to(tmp_path)])
    )
    note = skill_context(config, tmp_path)
    assert "review: Review code carefully." in note
    assert str(skill) in note


def test_missing_skill_fails(tmp_path):
    config = contract.AgentConfig(skills=contract.AgentSkillConfig(paths=["missing"]))
    with pytest.raises(LifecycleError, match="no SKILL.md"):
        skill_context(config, tmp_path)


def test_later_skill_with_same_name_replaces_earlier(skill, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "SKILL.md").write_text(skill.read_text())
    config = contract.AgentConfig(
        skills=contract.AgentSkillConfig(paths=[skill, other])
    )
    note = skill_context(config, tmp_path)
    assert note.count("- review:") == 1
    assert str(other / "SKILL.md") in note
    assert str(skill) not in note


def test_skill_without_metadata_uses_native_folder_name(skill, tmp_path):
    skill.write_text("# A file without skill metadata")
    config = contract.AgentConfig(skills=contract.AgentSkillConfig(paths=[skill]))
    assert f"- review:  ({skill})" in skill_context(config, tmp_path)


def test_skill_collection_has_no_adapter_count_or_name_cap(tmp_path):
    for index in range(40):
        folder = tmp_path / str(index)
        folder.mkdir()
        (folder / "SKILL.md").write_text(f"---\nname: {'a' * 140}{index}\n---\n")
    config = contract.AgentConfig(skills=contract.AgentSkillConfig(paths=[tmp_path]))
    note = skill_context(config, tmp_path)
    assert note.count("- " + "a" * 140) == 40


def test_collection_ignores_directories_named_skill_file(skill, tmp_path):
    (tmp_path / "malformed" / "SKILL.md").mkdir(parents=True)
    config = contract.AgentConfig(skills=contract.AgentSkillConfig(paths=[tmp_path]))
    note = skill_context(config, tmp_path)
    assert str(skill) in note
    assert "malformed" not in note
