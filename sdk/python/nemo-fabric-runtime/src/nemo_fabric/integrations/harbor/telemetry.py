# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate Fabric telemetry and publish Harbor-compatible run evidence."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tomllib
from collections import Counter
from datetime import datetime
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any
from typing import Literal
from uuid import NAMESPACE_URL
from uuid import UUID
from uuid import uuid5

from nemo_fabric import RunResult


class TelemetryValidationError(ValueError):
    """Raised when emitted ATOF or ATIF evidence is malformed or ambiguous."""


class AmbiguousTrajectoryError(TelemetryValidationError):
    """Raised when a run's ATIF files cannot be reduced to one task session."""


class TrajectoryPromotionError(TelemetryValidationError):
    """Raised when a valid trajectory cannot be moved to the canonical path."""


TrajectoryRetention = Literal["diagnostic", "canonical"]


TRAJECTORY_CODES = {
    "missing": "trajectory_missing",
    "atof_only": "trajectory_atof_only",
    "invalid": "trajectory_invalid",
    "ambiguous": "trajectory_ambiguous",
}
TRAJECTORY_PROMOTION_FAILED = "trajectory_promotion_failed"


def publish_telemetry_evidence(
    result: RunResult,
    logs_dir: Path,
    *,
    strict: bool = False,
    harbor_session_id: str | None = None,
    harbor_context_id: str | None = None,
    runtime_stopped: bool = False,
    retention: TrajectoryRetention = "diagnostic",
) -> dict[str, Any]:
    """Validate telemetry, promote ATIF, and write a machine-readable summary.

    ``retention="diagnostic"`` copies the validated trajectory to the canonical
    path and keeps the source. ``retention="canonical"`` moves it, so the trial
    keeps one ATIF file; the source is removed only after the canonical file's
    hash matches, and any failure keeps the source.

    Telemetry quality is deliberately independent from Harbor task correctness.
    By default validation failures are recorded instead of changing the task reward.
    Callers performing an explicit telemetry gate can pass ``strict=True``.
    """

    summary_path = logs_dir / "telemetry-validation.json"
    try:
        summary = validate_telemetry(
            result,
            logs_dir,
            harbor_session_id=harbor_session_id,
            harbor_context_id=harbor_context_id,
            runtime_stopped=runtime_stopped,
            retention=retention,
        )
    except (
        OSError,
        json.JSONDecodeError,
        TelemetryValidationError,
        TypeError,
        ValueError,
    ) as error:
        summary = _base_summary(result)
        summary.update(
            status="failed",
            error=str(error),
            trajectory=_failed_trajectory(error),
        )
        _write_summary(summary_path, summary, strict=strict)
        if strict:
            raise TelemetryValidationError(str(error)) from error
        return summary

    _write_summary(summary_path, summary, strict=strict)
    if strict and summary["status"] == "failed":
        raise TelemetryValidationError(summary["error"])
    return summary


def _write_summary(path: Path, summary: dict[str, Any], *, strict: bool) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    except OSError:
        if strict:
            raise


def validate_telemetry(
    result: RunResult,
    logs_dir: Path,
    *,
    harbor_session_id: str | None = None,
    harbor_context_id: str | None = None,
    runtime_stopped: bool = False,
    retention: TrajectoryRetention = "diagnostic",
) -> dict[str, Any]:
    """Validate telemetry artifacts and promote exactly one valid ATIF trajectory."""

    artifacts = tuple(result.artifacts.artifacts)
    atof_artifacts = [
        Path(artifact.path) for artifact in artifacts if artifact.kind == "atof"
    ]
    atif_paths = [
        _resolve_artifact_path(Path(artifact.path), logs_dir)
        for artifact in artifacts
        if artifact.kind == "atif"
    ]
    # The adapter attributes the trajectories it declares to this invocation.
    declared = set(atif_paths)
    if runtime_stopped:
        atif_paths = sorted(
            set(atif_paths).union(_finalized_relay_atif_paths(result, logs_dir))
        )
    summary = _base_summary(result)
    summary["harbor_session_id"] = harbor_session_id
    summary["harbor_context_id"] = harbor_context_id
    # The raw ATOF log is optional evidence: a malformed log is reported, but
    # it does not block validating and promoting the trajectory.
    atof_error = None
    try:
        atof_paths = [_resolve_artifact_path(path, logs_dir) for path in atof_artifacts]
        summary["atof"] = _validate_atof(atof_paths)
    except (
        OSError,
        json.JSONDecodeError,
        TelemetryValidationError,
        TypeError,
        ValueError,
    ) as error:
        atof_error = str(error)
        summary["atof"] = {
            "files": [str(path) for path in atof_artifacts],
            "records": None,
            "kinds": None,
            "error": atof_error,
        }
    summary["atif"] = _validate_atif(atif_paths, logs_dir, retention, declared)
    summary["status"] = (
        "not_emitted" if not atof_artifacts and not atif_paths else "succeeded"
    )
    if atof_error is not None:
        summary["status"] = "failed"
        summary["error"] = atof_error
    summary["trajectory"] = _trajectory_verdict(summary["atif"], summary["atof"])
    return summary


def _trajectory_verdict(atif: dict[str, Any], atof: dict[str, Any]) -> dict[str, Any]:
    """Classify the canonical trajectory independently of Harbor task correctness."""

    if atif["promoted"] is None:
        status = "atof_only" if atof["files"] else "missing"
        return {"status": status, "code": TRAJECTORY_CODES[status], "reason": None}
    canonical = Path(atif["promoted"])
    data = canonical.read_bytes()
    return {
        "status": "valid",
        "code": None,
        "reason": None,
        "retention": atif["retention"],
        "source": atif["source"],
        "canonical": {
            "path": str(canonical),
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        },
        "relocated": atif["relocated"],
        "schema_version": atif["schema_version"],
        "session_id": atif["session_id"],
        "steps": atif["steps"],
        "merged": atif["merged"],
        "excluded": atif["excluded"],
    }


def _failed_trajectory(error: BaseException) -> dict[str, Any]:
    status = "ambiguous" if isinstance(error, AmbiguousTrajectoryError) else "invalid"
    code = (
        TRAJECTORY_PROMOTION_FAILED
        if isinstance(error, TrajectoryPromotionError)
        else TRAJECTORY_CODES[status]
    )
    return {"status": status, "code": code, "reason": str(error)}


def _finalized_relay_atif_paths(result: RunResult, logs_dir: Path) -> list[Path]:
    """Collect local Relay ATIF only after the one-shot runtime has shut down."""

    paths: list[Path] = []
    root = result.artifacts.root
    if root is None or not any(ref.provider == "relay" for ref in result.telemetry):
        return paths
    run_root = _resolve_artifact_path(root, logs_dir).resolve()
    if not run_root.is_relative_to(logs_dir.resolve()):
        raise TelemetryValidationError(
            "finalized ATIF root escapes the Harbor logs directory"
        )
    output = result.to_mapping()["output"]
    relay_runtime = output.get("relay_runtime") if isinstance(output, dict) else None
    config_path = (
        relay_runtime.get("plugin_config_path")
        if isinstance(relay_runtime, dict)
        else None
    )
    if not isinstance(config_path, str):
        return paths
    plugin_path = _resolve_artifact_path(Path(config_path), logs_dir)
    config_root = run_root / ".fabric" / result.runtime_id
    if plugin_path.is_symlink() or not plugin_path.resolve().is_relative_to(
        config_root
    ):
        raise TelemetryValidationError("finalized Relay config is outside this runtime")
    config = tomllib.loads(plugin_path.read_text(encoding="utf-8"))
    components = config.get("components", [])
    if not isinstance(components, list):
        raise TelemetryValidationError("finalized Relay components must be an array")
    for telemetry in result.telemetry:
        if telemetry.provider != "relay":
            continue
        for component in components:
            if not isinstance(component, dict):
                raise TelemetryValidationError(
                    "finalized Relay component must be a table"
                )
            if (
                component.get("kind") != "observability"
                or component.get("enabled") is False
            ):
                continue
            component_config = component.get("config", {})
            if not isinstance(component_config, dict):
                raise TelemetryValidationError("finalized Relay config must be a table")
            atif = component_config.get("atif", {})
            if not isinstance(atif, dict):
                raise TelemetryValidationError(
                    "finalized Relay ATIF config must be a table"
                )
            if atif.get("enabled") is not True or atif.get("storage"):
                continue
            if not isinstance(atif.get("output_directory"), str) or not isinstance(
                atif.get("filename_template"), str
            ):
                raise TelemetryValidationError(
                    "finalized ATIF requires an output directory and filename template"
                )
            directory = _resolve_artifact_path(Path(atif["output_directory"]), logs_dir)
            # Relay owns the session ID, but Fabric owns the runtime-scoped directory.
            if (
                directory.is_symlink()
                or directory.name != result.runtime_id
                or not directory.resolve().is_relative_to(run_root)
            ):
                raise TelemetryValidationError(
                    "finalized ATIF directory is outside this runtime"
                )
            if not directory.exists():
                continue
            template = atif["filename_template"]
            if "/" in template or "\\" in template:
                raise TelemetryValidationError(
                    "finalized ATIF filename template must be a basename"
                )
            # Adjacent placeholders need a minimum length, not overlapping wildcards.
            pattern = "".join(
                f"[^/]{{{part.count('{')},}}" if index % 2 else re.escape(part)
                for index, part in enumerate(re.split(r"((?:\{[^{}]+\})+)", template))
            )
            for path in directory.iterdir():
                if not re.fullmatch(pattern, path.name) or not path.is_file():
                    continue
                if path.is_symlink() or not path.resolve().is_relative_to(
                    directory.resolve()
                ):
                    raise TelemetryValidationError(
                        "finalized ATIF artifact escapes its runtime directory"
                    )
                paths.append(path)
    return paths


def _resolve_artifact_path(path: Path, logs_dir: Path) -> Path:
    """Resolve collected task paths when validation runs on the Harbor host."""

    task_logs = Path("/logs/agent")
    if ".." in path.parts or not path.is_relative_to(task_logs):
        raise TelemetryValidationError(
            f"telemetry artifact escapes /logs/agent: {path}"
        )
    if logs_dir != task_logs:
        relative = path.relative_to(task_logs)
        return logs_dir / relative
    return path


def _validate_atof(paths: list[Path]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    records = 0
    required = {"atof_version", "kind", "name", "timestamp", "uuid"}
    for path in paths:
        if not path.is_file():
            raise TelemetryValidationError(f"ATOF artifact does not exist: {path}")
        text = path.read_text(encoding="utf-8")
        _reject_obvious_secrets(text, path)
        for line_number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TelemetryValidationError(
                    f"ATOF record must be an object: {path}:{line_number}"
                )
            missing = required.difference(value)
            if missing:
                raise TelemetryValidationError(
                    f"ATOF record missing {sorted(missing)}: {path}:{line_number}"
                )
            _validate_atof_record(value, path, line_number)
            records += 1
            counts[value["kind"]] += 1
    return {
        "files": [str(path) for path in paths],
        "records": records,
        "kinds": dict(sorted(counts.items())),
    }


def _validate_atof_record(value: dict[str, Any], path: Path, line_number: int) -> None:
    location = f"{path}:{line_number}"
    for field in ("atof_version", "kind", "name", "timestamp", "uuid"):
        if not isinstance(value[field], str) or not value[field]:
            raise TelemetryValidationError(
                f"ATOF record field {field} must be a non-empty string: {location}"
            )
    if re.fullmatch(r"\d+\.\d+(?:\.\d+)?", value["atof_version"]) is None:
        raise TelemetryValidationError(
            f"ATOF record atof_version is invalid: {location}"
        )
    try:
        timestamp = datetime.fromisoformat(value["timestamp"].replace("Z", "+00:00"))
    except ValueError as error:
        raise TelemetryValidationError(
            f"ATOF record timestamp is invalid: {location}"
        ) from error
    if timestamp.tzinfo is None:
        raise TelemetryValidationError(
            f"ATOF record timestamp must include a timezone: {location}"
        )
    try:
        UUID(value["uuid"])
    except ValueError as error:
        raise TelemetryValidationError(
            f"ATOF record uuid is invalid: {location}"
        ) from error


def _validate_atif(
    paths: list[Path],
    logs_dir: Path,
    retention: TrajectoryRetention = "diagnostic",
    declared: set[Path] | None = None,
) -> dict[str, Any]:
    """Select one Relay session, validate it, and promote it to ``trajectory.json``.

    Relay writes one ATIF file per turn, so a session can span several files;
    those are merged in turn order. When the trial holds several sessions,
    the one the adapter declared for this invocation wins, and sessions found
    only after shutdown are excluded and recorded. Anything else is ambiguous.
    """

    if not paths:
        return {"files": [], "promoted": None}
    candidates = [_load_atif(path) for path in paths]
    sessions: dict[str, list[dict[str, Any]]] = {}
    for candidate in candidates:
        sessions.setdefault(candidate["session_id"], []).append(candidate)
    selected, excluded = _select_session(
        list(sessions.values()), paths if declared is None else declared
    )
    # Excluded sessions are only identified; the selected one is validated.
    for candidate in selected:
        _validate_atif_structure(candidate["trajectory"], candidate["path"])

    canonical = logs_dir / "trajectory.json"
    relocated: list[dict[str, str]] = []
    if len(selected) == 1:
        candidate = selected[0]
        path = candidate["path"]
        trajectory = candidate["trajectory"]
        sources = [_source_record(candidate, retained=True)]
        if path.resolve() != canonical.resolve():
            if retention == "canonical":
                if _move_to_canonical(path, canonical, candidate["sha256"]):
                    sources[0]["retained"] = False
                    relocated.append(
                        {
                            "from": _task_path(path, logs_dir),
                            "to": _task_path(canonical, logs_dir),
                        }
                    )
            else:
                shutil.copyfile(path, canonical)
    else:
        if any(
            candidate["path"].resolve() == canonical.resolve() for candidate in selected
        ):
            raise TelemetryValidationError(
                f"cannot merge turns into {canonical}, which is one of the turns"
            )
        merged, selected = _merge_turns(selected, logs_dir, canonical)
        trajectory = _validate_atif_structure(merged, canonical)
        text = json.dumps(trajectory, indent=2)
        # Decoding can turn JSON escapes into text the input scan did not see.
        _reject_obvious_secrets(text, canonical)
        _write_canonical(canonical, text.encode("utf-8"))
        sources = [_source_record(candidate, retained=True) for candidate in selected]
        if retention == "canonical":
            for candidate, source in zip(selected, sources, strict=True):
                try:
                    candidate["path"].unlink()
                except OSError:
                    continue
                source["retained"] = False
                relocated.append(
                    {
                        "from": _task_path(candidate["path"], logs_dir),
                        "to": _task_path(canonical, logs_dir),
                    }
                )
    return {
        "files": [str(path) for path in paths],
        "promoted": str(canonical),
        "retention": retention,
        "source": sources[0] if len(sources) == 1 else None,
        "merged": (
            [
                {**source, "steps": len(candidate["trajectory"]["steps"])}
                for candidate, source in zip(selected, sources, strict=True)
            ]
            if len(sources) > 1
            else []
        ),
        "excluded": excluded,
        "relocated": relocated,
        "validator": "fabric_structural",
        "schema_version": trajectory["schema_version"],
        "session_id": trajectory["session_id"],
        "agent": trajectory["agent"]["name"],
        "steps": len(trajectory["steps"]),
        "final_metrics": trajectory.get("final_metrics"),
    }


def _load_atif(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise TelemetryValidationError(f"ATIF artifact does not exist: {path}")
    data = path.read_bytes()
    text = data.decode("utf-8")
    _reject_obvious_secrets(text, path)
    trajectory = json.loads(text)
    session_id = trajectory.get("session_id") if isinstance(trajectory, dict) else None
    if not isinstance(session_id, str) or not session_id:
        # A file whose session cannot be identified cannot be attributed.
        raise TelemetryValidationError(
            f"ATIF session_id must be a non-empty string: {path}"
        )
    return {
        "path": path,
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "session_id": session_id,
        "trajectory": trajectory,
    }


def _source_record(candidate: dict[str, Any], *, retained: bool) -> dict[str, Any]:
    return {
        "path": str(candidate["path"]),
        "sha256": candidate["sha256"],
        "bytes": candidate["bytes"],
        "retained": retained,
    }


def _select_session(
    sessions: list[list[dict[str, Any]]], declared: set[Path] | list[Path]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pick the invocation's session; record the others or report ambiguity."""

    if len(sessions) == 1:
        return sessions[0], []
    attributed = [
        session
        for session in sessions
        if any(candidate["path"] in declared for candidate in session)
    ]
    if len(attributed) != 1:
        found = sorted(session[0]["session_id"] for session in sessions)
        raise AmbiguousTrajectoryError(
            f"expected at most one ATIF session, found {len(sessions)} "
            f"({', '.join(found)}); the adapter attributed {len(attributed)} "
            "to this invocation"
        )
    # A session the adapter did not declare was finalized only at shutdown,
    # such as Hermes's post-task skill review; it holds none of the task.
    excluded = [
        {
            **_source_record(candidate, retained=True),
            "session_id": candidate["session_id"],
            "steps": _step_count(candidate["trajectory"]),
            "reason": "not_attributed_to_invocation",
        }
        for session in sessions
        if session is not attributed[0]
        for candidate in session
    ]
    return attributed[0], excluded


def _step_count(trajectory: dict[str, Any]) -> int | None:
    steps = trajectory.get("steps")
    return len(steps) if isinstance(steps, list) else None


def _merge_turns(
    candidates: list[dict[str, Any]], logs_dir: Path, canonical: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Join one Relay session's per-turn files into one trajectory, in turn order.

    Returns the trajectory and the candidates in the order they were joined.

    Turns must not overlap in time; overlapping or unordered files are not
    turns of one conversation, so they are reported as ambiguous. A turn spans
    its earliest to latest step timestamp: Relay can stamp a turn's closing
    step earlier than the step before it, so the last step is not its end.
    Where Relay records turn lineage, the turns must also be consecutive turns
    of one session instance, and continuation links between the merged files
    are resolved so none points at a file the merge replaces.
    """

    def bounds(candidate: dict[str, Any]) -> tuple[datetime, datetime]:
        try:
            times = [_step_time(step) for step in candidate["trajectory"]["steps"]]
        except (KeyError, TypeError, ValueError) as error:
            raise AmbiguousTrajectoryError(
                f"cannot order the turns of ATIF session {candidate['session_id']}: "
                f"{candidate['path']} has steps without valid timestamps"
            ) from error
        return min(times), max(times)

    spans = {id(candidate): bounds(candidate) for candidate in candidates}
    ordered = sorted(candidates, key=lambda candidate: spans[id(candidate)][0])
    first = ordered[0]["trajectory"]
    for previous, current in zip(ordered, ordered[1:]):
        if spans[id(current)][0] <= spans[id(previous)][1]:
            raise AmbiguousTrajectoryError(
                f"ATIF files {previous['path']} and {current['path']} overlap in "
                f"session {current['session_id']}"
            )
        trajectory = current["trajectory"]
        for field in ("schema_version", "agent"):
            if trajectory[field] != first[field]:
                raise AmbiguousTrajectoryError(
                    f"ATIF files in session {current['session_id']} differ in {field}"
                )
    _check_turn_lineage(ordered)
    continuation = _merge_continuation(ordered, logs_dir, canonical)

    steps: list[dict[str, Any]] = []
    for candidate in ordered:
        for step in candidate["trajectory"]["steps"]:
            steps.append({**step, "step_id": len(steps) + 1})
    merged: dict[str, Any] = {
        key: value
        for key, value in first.items()
        if key
        not in {"steps", "extra", "subagent_trajectories", "continued_trajectory_ref"}
    }
    merged["steps"] = steps
    if continuation is not None:
        merged["continued_trajectory_ref"] = continuation
    subagents = _merge_subagents(ordered)
    if subagents:
        merged["subagent_trajectories"] = subagents
    trajectory_ids = [
        candidate["trajectory"].get("trajectory_id") for candidate in ordered
    ]
    if all(isinstance(value, str) for value in trajectory_ids):
        merged["trajectory_id"] = str(
            uuid5(NAMESPACE_URL, "nemo-fabric:atif-merge:" + "|".join(trajectory_ids))
        )
    merged["final_metrics"] = _merge_final_metrics(
        [candidate["trajectory"] for candidate in ordered], len(steps)
    )
    extra = _merge_extra(
        [candidate["trajectory"].get("extra") for candidate in ordered]
    )
    if extra is not None:
        merged["extra"] = extra
    return merged, ordered


def _turn_scope(candidate: dict[str, Any]) -> dict[str, Any] | None:
    """Return the Relay turn scope that opens this file, if Relay recorded one."""

    extra = candidate["trajectory"].get("extra")
    events = extra.get("observed_events") if isinstance(extra, dict) else None
    if not isinstance(events, list):
        return None
    starts = [
        event
        for event in events
        if isinstance(event, dict)
        and event.get("kind") == "scope"
        and event.get("scope_category") == "start"
        and isinstance(event.get("metadata"), dict)
        and event["metadata"].get("nemo_relay_scope_role") == "turn"
    ]
    if not starts:
        return None
    if len(starts) > 1:
        raise AmbiguousTrajectoryError(
            f"ATIF file {candidate['path']} opens {len(starts)} Relay turns"
        )
    return starts[0]


def _check_turn_lineage(ordered: list[dict[str, Any]]) -> None:
    """Confirm, where Relay recorded it, that the files are consecutive turns."""

    scopes = [_turn_scope(candidate) for candidate in ordered]
    if all(scope is None for scope in scopes):
        return
    session = ordered[0]["session_id"]
    if any(scope is None for scope in scopes):
        raise AmbiguousTrajectoryError(
            f"only some ATIF files in session {session} record a Relay turn"
        )
    parents = {scope.get("parent_uuid") for scope in scopes}  # type: ignore[union-attr]
    if len(parents) != 1 or not isinstance(next(iter(parents)), str):
        raise AmbiguousTrajectoryError(
            f"ATIF files in session {session} are turns of different session instances"
        )
    indexes = [scope["metadata"].get("turn_index") for scope in scopes]  # type: ignore[index]
    if not all(type(index) is int for index in indexes) or any(
        later != earlier + 1 for earlier, later in zip(indexes, indexes[1:])
    ):
        raise AmbiguousTrajectoryError(
            f"ATIF files in session {session} are not consecutive turns in time "
            f"order (turn_index {indexes})"
        )


def _merge_continuation(
    ordered: list[dict[str, Any]], logs_dir: Path, canonical: Path
) -> str | None:
    """Resolve continuation links so the merge keeps only one beyond its turns.

    A link to the next merged turn is dropped, since that turn is now part of
    the merged file. The last turn may continue into a file outside the merge.
    Any other link cannot be placed in one trajectory, so it is ambiguous.
    """

    def resolves_to(candidate: dict[str, Any], ref: str, path: Path) -> bool:
        target = path.resolve()
        return any(
            (base / ref).resolve() == target
            for base in (logs_dir, candidate["path"].parent)
        )

    kept: str | None = None
    for index, candidate in enumerate(ordered):
        ref = candidate["trajectory"].get("continued_trajectory_ref")
        if ref is None:
            continue
        path = candidate["path"]
        if not isinstance(ref, str) or not ref:
            raise AmbiguousTrajectoryError(
                f"ATIF file {path} has an unusable continued_trajectory_ref"
            )
        following = ordered[index + 1] if index + 1 < len(ordered) else None
        targets = [
            other
            for other in ordered
            if ref == other["trajectory"].get("trajectory_id")
            or resolves_to(candidate, ref, other["path"])
        ]
        if targets:
            if targets != [following]:
                raise AmbiguousTrajectoryError(
                    f"ATIF file {path} continues to {ref}, which is not the next "
                    "merged turn"
                )
            continue
        if following is not None:
            raise AmbiguousTrajectoryError(
                f"ATIF file {path} continues to {ref}, outside the merged turns, "
                f"but is followed by {following['path']}"
            )
        if resolves_to(candidate, ref, canonical):
            raise AmbiguousTrajectoryError(
                f"ATIF file {path} continues to {ref}, which the merge replaces"
            )
        kept = ref
        local = path.parent / ref
        if not (logs_dir / ref).exists() and local.exists():
            # Harbor resolves the link from the agent directory, where the
            # merged file lives, not from this turn's own directory.
            kept = os.path.relpath(local, logs_dir).replace(os.sep, "/")
    return kept


def _merge_subagents(candidates: list[dict[str, Any]]) -> list[Any]:
    """Keep every turn's embedded subagent trajectories, in turn order.

    Steps reference subagents by ``trajectory_id``, so each one must survive
    the merge. The same subagent repeated across turns is kept once; two
    different subagents with one ``trajectory_id`` cannot both be referenced.
    """

    merged: list[Any] = []
    by_id: dict[str, Any] = {}
    for candidate in candidates:
        subagents = candidate["trajectory"].get("subagent_trajectories")
        if subagents is None:
            continue
        if not isinstance(subagents, list):
            raise TelemetryValidationError(
                f"ATIF subagent_trajectories must be an array: {candidate['path']}"
            )
        for subagent in subagents:
            identifier = (
                subagent.get("trajectory_id") if isinstance(subagent, dict) else None
            )
            if not isinstance(identifier, str) or not identifier:
                raise TelemetryValidationError(
                    f"ATIF embedded subagent needs a trajectory_id: {candidate['path']}"
                )
            if identifier in by_id:
                if by_id[identifier] != subagent:
                    raise AmbiguousTrajectoryError(
                        f"turns of session {candidate['session_id']} embed different "
                        f"subagent trajectories with trajectory_id {identifier}"
                    )
                continue
            by_id[identifier] = subagent
            merged.append(subagent)
    return merged


def _step_time(step: dict[str, Any]) -> datetime:
    raw = step["timestamp"]
    if not isinstance(raw, str):
        raise ValueError("timestamp is not a string")
    value = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if value.tzinfo is None:
        raise ValueError("timestamp lacks a timezone")
    return value


def _merge_final_metrics(
    trajectories: list[dict[str, Any]], steps: int
) -> dict[str, Any] | None:
    """Sum totals that every turn reports; an unreported total stays unknown."""

    metrics = [trajectory.get("final_metrics") for trajectory in trajectories]
    if not all(isinstance(value, dict) for value in metrics):
        return None
    merged: dict[str, Any] = {}
    for field in (
        "total_prompt_tokens",
        "total_completion_tokens",
        "total_cached_tokens",
        "total_cost_usd",
    ):
        values = [value.get(field) for value in metrics]
        if all(
            isinstance(value, int | float) and not isinstance(value, bool)
            for value in values
        ):
            merged[field] = sum(values)
    merged["total_steps"] = steps
    return merged


def _merge_extra(extras: list[Any]) -> dict[str, Any] | None:
    """Concatenate observed events and keep other fields every turn agrees on."""

    tables = [extra if isinstance(extra, dict) else {} for extra in extras]
    merged: dict[str, Any] = {}
    events = [table.get("observed_events") for table in tables]
    if any(isinstance(value, list) for value in events):
        merged["observed_events"] = [
            event for value in events if isinstance(value, list) for event in value
        ]
    for key in tables[0]:
        if key == "observed_events" or not all(key in table for table in tables):
            continue
        values = [table[key] for table in tables]
        if all(value == values[0] for value in values):
            merged[key] = values[0]
    return merged or None


def _write_canonical(canonical: Path, data: bytes) -> None:
    """Write a merged trajectory atomically and verify it before use."""

    temporary = canonical.with_name(f".{canonical.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as writer:
            writer.write(data)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(temporary, canonical)
    except OSError as error:
        raise TrajectoryPromotionError(
            f"could not write the merged trajectory to {canonical}: {error}"
            + _remove_quietly(temporary)
        ) from error
    verified, detail = _verify(canonical, hashlib.sha256(data).hexdigest())
    if not verified:
        raise TrajectoryPromotionError(
            f"merged trajectory {canonical} could not be verified{detail}"
            + _remove_quietly(canonical)
        )


def _remove_quietly(path: Path) -> str:
    """Remove a partial file; describe a failure instead of raising it."""

    try:
        path.unlink(missing_ok=True)
    except OSError as error:
        return f"; it could not be removed: {error}"
    return ""


def _move_to_canonical(source: Path, canonical: Path, sha256: str) -> bool:
    """Move a validated trajectory into place; keep the source on any failure.

    Returns whether the source is gone. A verified copy whose source cannot be
    removed is still a valid canonical trajectory; the source is then retained.
    """

    try:
        os.replace(source, canonical)
    except OSError:
        # A different device or filesystem: copy, sync, swap in, then verify.
        temporary = canonical.with_name(f".{canonical.name}.{os.getpid()}.tmp")
        try:
            with source.open("rb") as reader, temporary.open("wb") as writer:
                shutil.copyfileobj(reader, writer)
                writer.flush()
                os.fsync(writer.fileno())
            os.replace(temporary, canonical)
        except OSError as error:
            temporary.unlink(missing_ok=True)
            raise TrajectoryPromotionError(
                f"could not move the trajectory to {canonical}; "
                f"the source is kept at {source}: {error}"
            ) from error
        verified, detail = _verify(canonical, sha256)
        if not verified:
            canonical.unlink(missing_ok=True)
            raise TrajectoryPromotionError(
                f"canonical trajectory {canonical} could not be verified{detail}; "
                f"the source is kept at {source}"
            )
        try:
            source.unlink()
        except OSError:
            return False
        return True
    verified, detail = _verify(canonical, sha256)
    if not verified:
        # A rename keeps the bytes, so a mismatch means a concurrent writer;
        # either way, put the source back before reporting the failure.
        try:
            os.replace(canonical, source)
        except OSError as error:
            location = f"the trajectory could not be restored and remains at {canonical} ({error})"
        else:
            location = f"the source is restored to {source}"
        raise TrajectoryPromotionError(
            f"canonical trajectory {canonical} could not be verified{detail}; {location}"
        )
    # A rename keeps the source's mode (Relay writes 0600). Give the canonical
    # file the mode a fresh copy gets, as in diagnostic mode, so a verifier
    # running as another user can read it.
    try:
        os.chmod(canonical, _new_file_mode())
    except OSError:
        pass
    return True


def _new_file_mode() -> int:
    """The mode a newly created file gets under the current umask."""

    mask = os.umask(0)
    os.umask(mask)
    return 0o666 & ~mask


def _verify(path: Path, sha256: str) -> tuple[bool, str]:
    """Compare a file's hash, treating an unreadable file as unverified."""

    try:
        actual = _sha256(path)
    except OSError as error:
        return False, f" ({error})"
    if actual != sha256:
        return False, " (sha256 mismatch)"
    return True, ""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _task_path(path: Path, logs_dir: Path) -> str:
    """Express a host-side path in the task's /logs/agent namespace."""

    # Task paths are POSIX inside the environment, whatever the host platform.
    task_logs = PurePosixPath("/logs/agent")
    if logs_dir == Path(task_logs):
        return path.as_posix()
    return str(task_logs.joinpath(*path.relative_to(logs_dir).parts))


def _validate_atif_structure(value: Any, path: Path) -> dict[str, Any]:
    """Validate the portable ATIF boundary without importing Harbor in the task."""

    if not isinstance(value, dict):
        raise TelemetryValidationError(f"ATIF trajectory must be an object: {path}")
    schema_version = value.get("schema_version")
    supported_versions = {f"ATIF-v1.{minor}" for minor in range(9)}
    if not isinstance(schema_version, str) or schema_version not in supported_versions:
        raise TelemetryValidationError(
            f"unsupported ATIF schema_version {schema_version!r}: {path}"
        )
    session_id = value.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        raise TelemetryValidationError(
            f"ATIF session_id must be a non-empty string: {path}"
        )
    agent = value.get("agent")
    if (
        not isinstance(agent, dict)
        or not isinstance(agent.get("name"), str)
        or not agent["name"]
    ):
        raise TelemetryValidationError(
            f"ATIF agent.name must be a non-empty string: {path}"
        )
    if not isinstance(agent.get("version"), str) or not agent["version"]:
        raise TelemetryValidationError(
            f"ATIF agent.version must be a non-empty string: {path}"
        )
    steps = value.get("steps")
    if not isinstance(steps, list) or not steps:
        raise TelemetryValidationError(f"ATIF steps must be a non-empty array: {path}")
    for index, step in enumerate(steps, 1):
        if not isinstance(step, dict):
            raise TelemetryValidationError(
                f"ATIF step {index} must be an object: {path}"
            )
        if not isinstance(step.get("step_id"), int) or step["step_id"] < 1:
            raise TelemetryValidationError(
                f"ATIF step {index} has an invalid step_id: {path}"
            )
        source = step.get("source")
        if not isinstance(source, str) or source not in {"system", "user", "agent"}:
            raise TelemetryValidationError(
                f"ATIF step {index} has an invalid source: {path}"
            )
        if not isinstance(step.get("message"), str | list):
            raise TelemetryValidationError(
                f"ATIF step {index} has an invalid message: {path}"
            )
    final_metrics = value.get("final_metrics")
    if final_metrics is not None and not isinstance(final_metrics, dict):
        raise TelemetryValidationError(
            f"ATIF final_metrics must be an object or null: {path}"
        )
    return value


def _base_summary(result: RunResult) -> dict[str, Any]:
    return {
        "schema_version": "fabric.harbor.telemetry/v1alpha1",
        "status": "pending",
        "runtime_id": result.runtime_id,
        "invocation_id": result.invocation_id,
        "request_id": result.request_id,
        "harness": result.harness,
        "adapter_id": result.adapter_id,
    }


_SECRET_PATTERNS = (
    re.compile(r"\b(?:sk|nvapi)-[A-Za-z0-9_-]{16,}\b"),
    re.compile(
        r'(?i)["\'](?:api[_-]?key|access[_-]?token|authorization)["\']\s*:\s*["\'][^"\']{8,}["\']'
    ),
)


def _reject_obvious_secrets(text: str, path: Path) -> None:
    if any(pattern.search(text) for pattern in _SECRET_PATTERNS):
        raise TelemetryValidationError(
            f"telemetry contains a value that resembles a credential: {path}"
        )
