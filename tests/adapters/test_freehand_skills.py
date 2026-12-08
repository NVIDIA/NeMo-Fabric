# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from nemo_fabric_adapter_contract import models as contract
from nemo_fabric_adapters.common.lifecycle import LifecycleError
from nemo_fabric_adapters.freehand.skills import skill_context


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


def test_duplicate_skill_names_fail(skill, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "SKILL.md").write_text(skill.read_text())
    config = contract.AgentConfig(skills=contract.AgentSkillConfig(paths=[tmp_path]))
    with pytest.raises(LifecycleError, match="distinct names"):
        skill_context(config, tmp_path)


def test_invalid_skill_fails(skill, tmp_path):
    skill.write_text("# A file without skill metadata")
    config = contract.AgentConfig(skills=contract.AgentSkillConfig(paths=[skill]))
    with pytest.raises(LifecycleError, match="name and description"):
        skill_context(config, tmp_path)
