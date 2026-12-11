# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One canonical trajectory when a Harbor trial finalizes several Relay ATIF files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from nemo_fabric import RunResult
from nemo_fabric.integrations.harbor.fabric_agent import trajectory_evidence
from nemo_fabric.integrations.harbor.telemetry import TelemetryValidationError
from nemo_fabric.integrations.harbor.telemetry import publish_telemetry_evidence

RUNTIME_DIR = "/logs/agent/fabric-artifacts/relay/runtime-1"
PLUGINS = """
[[components]]
kind = "observability"
enabled = true
[components.config.atif]
enabled = true
output_directory = "/logs/agent/fabric-artifacts/relay/runtime-1"
filename_template = "trajectory-{session_id}.atif.json"
"""


def step(step_id: int, source: str, message: str, second: int) -> dict[str, Any]:
    return {
        "step_id": step_id,
        "source": source,
        "message": message,
        "timestamp": f"2026-12-08T22:{second // 60:02d}:{second % 60:02d}.000000+00:00",
    }


def trajectory(
    session_id: str,
    steps: list[dict[str, Any]],
    *,
    trajectory_id: str,
    metrics: dict[str, Any] | None = None,
    events: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": "ATIF-v1.7",
        "session_id": session_id,
        "trajectory_id": trajectory_id,
        "agent": {"name": "harbor-demo", "version": "0.11.3"},
        "steps": steps,
        "final_metrics": metrics,
        "extra": {
            "nemo_relay": {"session_instance_id": session_id},
            "observed_events": [{"name": name} for name in events or []],
        },
    }


class Trial:
    def __init__(self, root: Path):
        self.logs = root / "agent"
        self.directory = self.logs / "fabric-artifacts" / "relay" / "runtime-1"
        self.directory.mkdir(parents=True)
        plugin = (
            self.logs / "fabric-artifacts" / ".fabric" / "runtime-1" / "plugins.toml"
        )
        plugin.parent.mkdir(parents=True)
        plugin.write_text(PLUGINS)
        self.declared: list[Path] = []

    def write(self, name: str, value: dict[str, Any], *, declared: bool) -> Path:
        path = self.directory / f"trajectory-{name}.atif.json"
        path.write_text(json.dumps(value))
        if declared:
            self.declared.append(path)
        return path

    def result(self) -> RunResult:
        artifacts = [
            {
                "name": f"relay_atif_{index}",
                "kind": "atif",
                "path": str(Path("/logs/agent") / path.relative_to(self.logs)),
                "media_type": "application/json",
            }
            for index, path in enumerate(self.declared)
        ]
        return RunResult.from_mapping(
            {
                "agent_name": "harbor-demo",
                "harness": "demo",
                "adapter_kind": "python",
                "adapter_id": "nvidia.fabric.demo",
                "status": "succeeded",
                "runtime_id": "runtime-1",
                "invocation_id": "invocation-1",
                "request_id": "request-1",
                "output": {
                    "response": "done",
                    "relay_runtime": {
                        "plugin_config_path": (
                            "/logs/agent/fabric-artifacts/.fabric/runtime-1/plugins.toml"
                        )
                    },
                },
                "error": None,
                "artifacts": {
                    "root": "/logs/agent/fabric-artifacts",
                    "artifacts": artifacts,
                },
                "telemetry": [{"provider": "relay", "kind": "trace", "metadata": {}}],
                "events": [],
                "metadata": {},
            }
        )

    def publish(self, **kwargs: Any) -> dict[str, Any]:
        return publish_telemetry_evidence(
            self.result(), self.logs, strict=True, runtime_stopped=True, **kwargs
        )

    def atif_files(self) -> list[Path]:
        return sorted(self.directory.glob("*.atif.json"))


@pytest.fixture(name="trial")
def trial_fixture(tmp_path: Path) -> Trial:
    return Trial(tmp_path)


def hermes_trial(trial: Trial) -> tuple[Path, Path]:
    task = trial.write(
        "task",
        trajectory(
            "task-session",
            [
                step(1, "user", "build the server", 0),
                step(2, "agent", "done", 10),
            ],
            trajectory_id="task-session",
        ),
        declared=True,
    )
    review = trial.write(
        "review",
        trajectory(
            "review-session",
            [step(1, "user", "Review the conversation above", 20)],
            trajectory_id="review-session",
        ),
        declared=False,
    )
    return task, review


def test_undeclared_post_task_session_is_excluded_and_recorded(trial: Trial):
    task, review = hermes_trial(trial)

    summary = trial.publish()

    verdict = summary["trajectory"]
    assert verdict["status"] == "valid"
    assert verdict["session_id"] == "task-session"
    assert verdict["steps"] == 2
    assert (trial.logs / "trajectory.json").read_bytes() == task.read_bytes()
    assert verdict["merged"] == []
    assert verdict["excluded"] == [
        {
            "path": str(review),
            "sha256": hashlib.sha256(review.read_bytes()).hexdigest(),
            "bytes": review.stat().st_size,
            "retained": True,
            "session_id": "review-session",
            "steps": 1,
            "reason": "not_attributed_to_invocation",
        }
    ]


def test_excluded_session_survives_canonical_retention(trial: Trial):
    task, review = hermes_trial(trial)
    expected = task.read_bytes()

    verdict = trial.publish(retention="canonical")["trajectory"]

    assert (trial.logs / "trajectory.json").read_bytes() == expected
    assert trial.atif_files() == [review]
    assert verdict["source"]["retained"] is False
    assert verdict["excluded"][0]["retained"] is True


def claude_trial(trial: Trial) -> tuple[Path, Path]:
    # Relay names each turn's file after the turn, so name order is not turn order.
    second = trial.write(
        "01a",
        trajectory(
            "claude-session",
            [
                step(1, "agent", "the background command finished", 40),
                step(2, "agent", "all tasks are complete", 50),
            ],
            trajectory_id="turn-2",
            metrics={
                "total_prompt_tokens": 30,
                "total_completion_tokens": 3,
                "total_steps": 2,
            },
            events=["turn-2"],
        ),
        declared=True,
    )
    first = trial.write(
        "01b",
        trajectory(
            "claude-session",
            [
                step(1, "user", "build the server", 0),
                step(2, "agent", "started a background command", 10),
                step(3, "agent", "waiting", 20),
            ],
            trajectory_id="turn-1",
            metrics={
                "total_prompt_tokens": 100,
                "total_completion_tokens": 10,
                "total_cost_usd": 0.5,
                "total_steps": 3,
            },
            events=["turn-1"],
        ),
        declared=True,
    )
    return first, second


def test_turns_of_one_session_are_merged_in_turn_order(trial: Trial):
    first, second = claude_trial(trial)

    verdict = trial.publish()["trajectory"]

    merged = json.loads((trial.logs / "trajectory.json").read_text())
    assert [(item["step_id"], item["message"]) for item in merged["steps"]] == [
        (1, "build the server"),
        (2, "started a background command"),
        (3, "waiting"),
        (4, "the background command finished"),
        (5, "all tasks are complete"),
    ]
    assert merged["session_id"] == "claude-session"
    assert merged["trajectory_id"] not in {"turn-1", "turn-2"}
    # A total one turn does not report stays unknown instead of becoming 0.
    assert merged["final_metrics"] == {
        "total_prompt_tokens": 130,
        "total_completion_tokens": 13,
        "total_steps": 5,
    }
    assert merged["extra"] == {
        "nemo_relay": {"session_instance_id": "claude-session"},
        "observed_events": [{"name": "turn-1"}, {"name": "turn-2"}],
    }
    assert verdict["status"] == "valid"
    assert verdict["steps"] == 5
    assert verdict["source"] is None
    assert [(item["path"], item["steps"]) for item in verdict["merged"]] == [
        (str(first), 3),
        (str(second), 2),
    ]
    assert all(item["retained"] for item in verdict["merged"])
    assert verdict["excluded"] == []
    assert (
        verdict["canonical"]["sha256"]
        == hashlib.sha256((trial.logs / "trajectory.json").read_bytes()).hexdigest()
    )
    assert trial.atif_files() == sorted([first, second])


def test_merged_turns_replace_their_sources_under_canonical_retention(trial: Trial):
    first, second = claude_trial(trial)

    verdict = trial.publish(retention="canonical")["trajectory"]

    assert trial.atif_files() == []
    assert [item["retained"] for item in verdict["merged"]] == [False, False]
    assert verdict["relocated"] == [
        {
            "from": f"{RUNTIME_DIR}/{first.name}",
            "to": "/logs/agent/trajectory.json",
        },
        {
            "from": f"{RUNTIME_DIR}/{second.name}",
            "to": "/logs/agent/trajectory.json",
        },
    ]


def test_merged_turns_pass_harbor_validation(trial: Trial):
    pytest.importorskip("harbor")
    claude_trial(trial)
    summary = trial.publish()

    evidence = trajectory_evidence(
        summary, trial.logs / "trajectory.json", result=trial.result()
    )

    assert evidence["status"] == "valid"
    assert evidence["code"] is None


def test_a_turn_found_only_after_shutdown_joins_its_declared_session(trial: Trial):
    first, second = claude_trial(trial)
    trial.declared.remove(second)

    verdict = trial.publish()["trajectory"]

    assert verdict["status"] == "valid"
    assert verdict["steps"] == 5
    assert verdict["excluded"] == []


@pytest.mark.parametrize("declared", [True, False])
def test_distinct_task_sessions_remain_ambiguous(trial: Trial, declared: bool):
    for name in ("one", "two"):
        trial.write(
            name,
            trajectory(
                f"session-{name}",
                [step(1, "agent", name, 0)],
                trajectory_id=name,
            ),
            declared=declared,
        )

    with pytest.raises(TelemetryValidationError, match="found 2"):
        trial.publish()

    summary = json.loads((trial.logs / "telemetry-validation.json").read_text())
    assert summary["trajectory"]["code"] == "trajectory_ambiguous"
    assert not (trial.logs / "trajectory.json").exists()


@pytest.mark.parametrize(
    "problem",
    [
        "overlap",
        "interior-overlap",
        "no-timestamp",
        "interior-no-timestamp",
        "null-timestamp",
        "agent",
    ],
)
def test_turns_that_cannot_be_ordered_are_ambiguous(trial: Trial, problem: str):
    first, second = claude_trial(trial)
    value = json.loads(second.read_text())
    if problem == "overlap":
        value["steps"][0]["timestamp"] = "2026-12-08T22:00:15.000000+00:00"
    elif problem == "no-timestamp":
        del value["steps"][0]["timestamp"]
    elif problem == "interior-overlap":
        # Turn 1 ends at 20 s by its last step, but an interior step reaches 45 s.
        value = json.loads(first.read_text())
        value["steps"][1]["timestamp"] = "2026-12-08T22:00:45.000000+00:00"
        first.write_text(json.dumps(value))
        value = json.loads(second.read_text())
    elif problem == "interior-no-timestamp":
        del value["steps"][-1]["timestamp"]
    elif problem == "null-timestamp":
        value["steps"][0]["timestamp"] = None
    else:
        value["agent"]["name"] = "other-agent"
    second.write_text(json.dumps(value))

    with pytest.raises(TelemetryValidationError):
        trial.publish()

    summary = json.loads((trial.logs / "telemetry-validation.json").read_text())
    assert summary["trajectory"]["code"] == "trajectory_ambiguous"
    assert not (trial.logs / "trajectory.json").exists()
    assert trial.atif_files() == sorted([first, second])


def test_a_single_trajectory_reports_no_merge_or_exclusion(trial: Trial):
    task, review = hermes_trial(trial)
    review.unlink()

    verdict = trial.publish()["trajectory"]

    assert verdict["merged"] == []
    assert verdict["excluded"] == []
    assert verdict["source"]["path"] == str(task)


def host_fabric(trial: Trial) -> dict[str, Any]:
    mapping = trial.result().to_mapping()
    return {
        key: mapping[key] for key in ("runtime_id", "invocation_id", "request_id")
    } | {"artifacts": mapping["artifacts"]}


def test_host_points_every_merged_turn_at_the_canonical_trajectory(trial: Trial):
    from nemo_fabric.integrations.harbor.fabric_agent import (
        _apply_trajectory_relocation,
    )

    claude_trial(trial)
    fabric = host_fabric(trial)
    summary = trial.publish(retention="canonical")

    _apply_trajectory_relocation(fabric, summary)

    assert [entry["path"] for entry in fabric["artifacts"]["artifacts"]] == [
        "/logs/agent/trajectory.json",
        "/logs/agent/trajectory.json",
    ]


def test_host_rewrites_only_the_turns_that_were_removed(trial: Trial, monkeypatch):
    from nemo_fabric.integrations.harbor.fabric_agent import (
        _apply_trajectory_relocation,
    )

    first, second = claude_trial(trial)
    fabric = host_fabric(trial)
    before = {
        entry["name"]: entry["path"] for entry in fabric["artifacts"]["artifacts"]
    }
    unlink = Path.unlink

    def fail_for_second(path, *args, **kwargs):
        if path == second:
            raise PermissionError("read-only turn")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_for_second)
    summary = trial.publish(retention="canonical")
    monkeypatch.undo()

    assert summary["trajectory"]["status"] == "valid"
    assert [item["retained"] for item in summary["trajectory"]["merged"]] == [
        False,
        True,
    ]
    assert trial.atif_files() == [second]
    _apply_trajectory_relocation(fabric, summary)

    paths = {entry["name"]: entry["path"] for entry in fabric["artifacts"]["artifacts"]}
    # Turn 1 was declared second (relay_atif_1); turn 2 first (relay_atif_0).
    assert paths == {
        "relay_atif_1": "/logs/agent/trajectory.json",
        "relay_atif_0": before["relay_atif_0"],
    }


def test_host_matches_windows_style_artifact_paths(trial: Trial):
    from nemo_fabric.integrations.harbor.fabric_agent import (
        _apply_trajectory_relocation,
    )

    claude_trial(trial)
    fabric = host_fabric(trial)
    for entry in fabric["artifacts"]["artifacts"]:
        entry["path"] = entry["path"].replace("/", "\\")
    summary = trial.publish(retention="canonical")

    _apply_trajectory_relocation(fabric, summary)

    assert {entry["path"] for entry in fabric["artifacts"]["artifacts"]} == {
        "/logs/agent/trajectory.json"
    }


def test_an_undeclared_session_with_no_steps_is_still_excluded(trial: Trial):
    task, review = hermes_trial(trial)
    review.write_text(json.dumps({**json.loads(review.read_text()), "steps": []}))

    verdict = trial.publish()["trajectory"]

    assert verdict["status"] == "valid"
    assert verdict["session_id"] == "task-session"
    assert verdict["excluded"][0]["steps"] == 0


def test_an_undeclared_file_without_a_session_still_fails(trial: Trial):
    hermes_trial(trial)
    trial.write("unknown", {"steps": []}, declared=False)

    with pytest.raises(TelemetryValidationError, match="session_id"):
        trial.publish()


def test_observed_events_survive_a_turn_without_extra(trial: Trial):
    first, second = claude_trial(trial)
    value = json.loads(first.read_text())
    del value["extra"]
    first.write_text(json.dumps(value))

    trial.publish()

    merged = json.loads((trial.logs / "trajectory.json").read_text())
    assert merged["extra"] == {"observed_events": [{"name": "turn-2"}]}


def test_a_cleanup_failure_keeps_the_promotion_error(trial: Trial, monkeypatch):
    from nemo_fabric.integrations.harbor import telemetry

    claude_trial(trial)
    monkeypatch.setattr(telemetry, "_verify", lambda *_: (False, " (mismatch)"))
    unlink = Path.unlink

    def fail_canonical(path, *args, **kwargs):
        if path.name == "trajectory.json":
            raise PermissionError("read-only canonical")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_canonical)
    with pytest.raises(TelemetryValidationError):
        trial.publish()
    monkeypatch.undo()

    summary = json.loads((trial.logs / "telemetry-validation.json").read_text())
    assert summary["trajectory"]["code"] == "trajectory_promotion_failed"
    assert "could not be removed" in summary["trajectory"]["reason"]


def test_a_closing_step_stamped_early_does_not_split_turn_order(trial: Trial):
    # Relay can stamp a turn's closing step before the step that precedes it.
    first, second = claude_trial(trial)
    value = json.loads(first.read_text())
    value["steps"][-1]["timestamp"] = "2026-12-08T22:00:05.000000+00:00"
    first.write_text(json.dumps(value))

    verdict = trial.publish()["trajectory"]

    assert verdict["status"] == "valid"
    assert verdict["steps"] == 5


def subagent(trajectory_id: str, message: str = "delegated") -> dict[str, Any]:
    return {
        "schema_version": "ATIF-v1.7",
        "trajectory_id": trajectory_id,
        "agent": {"name": "subagent", "version": "1.0"},
        "steps": [step(1, "agent", message, 12)],
    }


def test_subagents_from_every_turn_are_kept(trial: Trial):
    first, second = claude_trial(trial)
    for path, embedded in (
        (first, [subagent("shared")]),
        (second, [subagent("shared"), subagent("later")]),
    ):
        value = json.loads(path.read_text())
        value["subagent_trajectories"] = embedded
        path.write_text(json.dumps(value))

    trial.publish(retention="canonical")

    merged = json.loads((trial.logs / "trajectory.json").read_text())
    assert [item["trajectory_id"] for item in merged["subagent_trajectories"]] == [
        "shared",
        "later",
    ]


def test_a_later_turn_s_only_subagent_is_kept(trial: Trial):
    pytest.importorskip("harbor")
    first, second = claude_trial(trial)
    value = json.loads(second.read_text())
    value["subagent_trajectories"] = [subagent("later")]
    second.write_text(json.dumps(value))

    summary = trial.publish()

    merged = json.loads((trial.logs / "trajectory.json").read_text())
    assert [item["trajectory_id"] for item in merged["subagent_trajectories"]] == [
        "later"
    ]
    evidence = trajectory_evidence(
        summary, trial.logs / "trajectory.json", result=trial.result()
    )
    assert evidence["status"] == "valid"


def test_conflicting_subagents_are_ambiguous(trial: Trial):
    first, second = claude_trial(trial)
    for path, message in ((first, "one"), (second, "two")):
        value = json.loads(path.read_text())
        value["subagent_trajectories"] = [subagent("same", message)]
        path.write_text(json.dumps(value))

    with pytest.raises(TelemetryValidationError):
        trial.publish(retention="canonical")

    summary = json.loads((trial.logs / "telemetry-validation.json").read_text())
    assert summary["trajectory"]["code"] == "trajectory_ambiguous"
    assert trial.atif_files() == sorted([first, second])


def test_a_credential_hidden_by_json_escapes_is_caught_after_merging(trial: Trial):
    first, second = claude_trial(trial)
    value = json.loads(second.read_text())
    value["steps"][0]["message"] = "PLACEHOLDER"
    # The raw file spells the dash as \\u002d, so the input scan cannot match it.
    second.write_text(
        json.dumps(value).replace(
            "PLACEHOLDER", "key sk\\u002dabcdefghijklmnopqrstuvwx"
        )
    )
    assert "sk-" not in second.read_text()

    with pytest.raises(TelemetryValidationError, match="credential"):
        trial.publish(retention="canonical")

    assert not (trial.logs / "trajectory.json").exists()
    assert trial.atif_files() == sorted([first, second])


def edit(path: Path, **fields: Any) -> None:
    value = json.loads(path.read_text())
    value.update(fields)
    path.write_text(json.dumps(value))


def add_turn_scope(path: Path, *, parent: str, turn_index: Any) -> None:
    """Open the file with a Relay turn scope, as Relay does for Claude Code."""

    value = json.loads(path.read_text())
    value["extra"]["observed_events"].insert(
        0,
        {
            "kind": "scope",
            "scope_category": "start",
            "name": "claude-code-turn",
            "uuid": value["trajectory_id"],
            "parent_uuid": parent,
            "metadata": {"nemo_relay_scope_role": "turn", "turn_index": turn_index},
        },
    )
    path.write_text(json.dumps(value))


def assert_untouched(trial: Trial, first: Path, second: Path) -> None:
    summary = json.loads((trial.logs / "telemetry-validation.json").read_text())
    assert summary["trajectory"]["code"] == "trajectory_ambiguous"
    assert not (trial.logs / "trajectory.json").exists()
    assert trial.atif_files() == sorted([first, second])


@pytest.mark.parametrize("form", ["sibling", "agent-relative", "trajectory-id"])
def test_a_link_between_merged_turns_does_not_outlive_its_target(
    trial: Trial, form: str
):
    first, second = claude_trial(trial)
    ref = {
        "sibling": second.name,
        "agent-relative": second.relative_to(trial.logs).as_posix(),
        "trajectory-id": "turn-2",
    }[form]
    edit(first, continued_trajectory_ref=ref)

    verdict = trial.publish(retention="canonical")["trajectory"]

    assert verdict["status"] == "valid"
    removed = [item["path"] for item in verdict["merged"] if not item["retained"]]
    assert removed == [str(first), str(second)]
    merged = json.loads((trial.logs / "trajectory.json").read_text())
    link = merged.get("continued_trajectory_ref")
    assert link is None or not any(
        (trial.logs / link).resolve() == Path(path).resolve() for path in removed
    )
    assert "continued_trajectory_ref" not in merged


@pytest.mark.parametrize("location", ["agent-relative", "sibling"])
def test_a_continuation_beyond_the_merged_turns_is_kept(trial: Trial, location: str):
    first, second = claude_trial(trial)
    if location == "agent-relative":
        (trial.logs / "trajectory.cont-1.json").write_text("{}")
    else:
        (trial.directory / "trajectory.cont-1.json").write_text("{}")
    edit(first, continued_trajectory_ref=second.name)
    edit(second, continued_trajectory_ref="trajectory.cont-1.json")

    trial.publish(retention="canonical")

    merged = json.loads((trial.logs / "trajectory.json").read_text())
    link = merged["continued_trajectory_ref"]
    # Harbor resolves the link from the agent directory, where the merge lives.
    assert (trial.logs / link).is_file()
    assert (trial.logs / link).name == "trajectory.cont-1.json"


@pytest.mark.parametrize("problem", ["leaves-mid-chain", "points-back", "canonical"])
def test_continuation_links_that_cannot_be_placed_are_ambiguous(
    trial: Trial, problem: str
):
    first, second = claude_trial(trial)
    if problem == "leaves-mid-chain":
        edit(first, continued_trajectory_ref="trajectory.cont-1.json")
    elif problem == "points-back":
        edit(second, continued_trajectory_ref=first.name)
    else:
        edit(second, continued_trajectory_ref="trajectory.json")

    with pytest.raises(TelemetryValidationError):
        trial.publish(retention="canonical")

    assert_untouched(trial, first, second)


def test_consecutive_relay_turns_of_one_session_instance_are_merged(trial: Trial):
    first, second = claude_trial(trial)
    add_turn_scope(first, parent="instance-1", turn_index=1)
    add_turn_scope(second, parent="instance-1", turn_index=2)

    verdict = trial.publish(retention="canonical")["trajectory"]

    assert verdict["status"] == "valid"
    assert verdict["steps"] == 5


@pytest.mark.parametrize("problem", ["gap", "reversed", "instances", "partial"])
def test_relay_turns_that_are_not_consecutive_are_ambiguous(trial: Trial, problem: str):
    first, second = claude_trial(trial)
    indexes = {"gap": (1, 3), "reversed": (2, 1)}.get(problem, (1, 2))
    add_turn_scope(first, parent="instance-1", turn_index=indexes[0])
    if problem != "partial":
        parent = "instance-2" if problem == "instances" else "instance-1"
        add_turn_scope(second, parent=parent, turn_index=indexes[1])

    with pytest.raises(TelemetryValidationError):
        trial.publish(retention="canonical")

    assert_untouched(trial, first, second)
