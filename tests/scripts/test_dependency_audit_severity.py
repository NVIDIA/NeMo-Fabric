# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/ci"))
import check_dependency_audits as audits  # noqa: E402


@pytest.mark.parametrize(
    "vector,expected",
    [
        ("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H", 9.8),
        ("CVSS:3.0/AV:N/AC:L/PR:N/UI:N/S:U/C:N/I:N/A:H", 7.5),
        ("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:N/A:N", 5.3),
        ("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:N/I:N/A:N", 0.0),
        ("CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:H/A:H", 9.9),
    ],
)
def test_cvss3_reference_base_scores(vector, expected):
    assert audits.cvss3_score(vector) == expected


@pytest.mark.parametrize("rating", ["LOW", "MODERATE", "HIGH", "CRITICAL"])
def test_published_severity(monkeypatch, rating):
    monkeypatch.setattr(
        audits,
        "advisory",
        Mock(
            return_value={
                "database_specific": {"severity": rating},
            }
        ),
    )
    assert audits.severity("GHSA-test", []) == rating


def test_alias_rating_is_used_for_pysec_and_rustsec(monkeypatch):
    records = {
        "RUSTSEC-test": {"aliases": ["GHSA-test"]},
        "GHSA-test": {"database_specific": {"severity": "HIGH"}},
    }
    monkeypatch.setattr(audits, "advisory", Mock(side_effect=records.__getitem__))
    assert audits.severity("RUSTSEC-test", []) == "HIGH"


def test_scored_rustsec_without_label_uses_cvss(monkeypatch):
    monkeypatch.setattr(
        audits,
        "advisory",
        Mock(
            return_value={
                "severity": [
                    {
                        "type": "CVSS_V3",
                        "score": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:N/I:N/A:H",
                    }
                ],
            }
        ),
    )
    assert audits.severity("RUSTSEC-test", []) == "HIGH"


def test_unrated_is_reported_without_inventing_a_low_rating(monkeypatch):
    monkeypatch.setattr(audits, "advisory", Mock(return_value={"aliases": []}))
    assert audits.severity("RUSTSEC-test", []) == "UNRATED"


@pytest.mark.parametrize(
    "name,ecosystem,expected",
    [
        ("example-pkg", "PyPI", "HIGH"),
        ("Example.Pkg", "PyPI", "HIGH"),
        ("other", "PyPI", "LOW"),
        ("example-pkg", "crates.io", "UNRATED"),
    ],
)
def test_package_scoped_scores_do_not_disappear_or_cross_package_boundaries(
    monkeypatch, name, ecosystem, expected
):
    monkeypatch.setattr(
        audits,
        "advisory",
        Mock(
            return_value={
                "affected": [
                    {
                        "package": {"name": "example_pkg", "ecosystem": "PyPI"},
                        "severity": [
                            {
                                "type": "CVSS_V3",
                                "score": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:N/I:N/A:H",
                            }
                        ],
                    },
                    {
                        "package": {"name": "other", "ecosystem": "PyPI"},
                        "severity": [
                            {
                                "type": "CVSS_V3",
                                "score": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:N/I:N/A:N",
                            }
                        ],
                    },
                ],
            }
        ),
    )
    assert audits.severity("GHSA-test", [], name, ecosystem) == expected


@pytest.mark.parametrize("advisory_id", sorted(audits.CRITICAL_ADVISORIES))
def test_known_critical_orjson_advisories_cannot_bypass_missing_ratings(
    monkeypatch, advisory_id
):
    mock_lookup = Mock(side_effect=AssertionError("No lookup needed"))
    monkeypatch.setattr(audits, "advisory", mock_lookup)
    assert audits.severity("PYSEC-test", [advisory_id]) == "CRITICAL"
    mock_lookup.assert_not_called()


def test_missing_primary_record_is_an_error(monkeypatch):
    monkeypatch.setattr(audits, "advisory", Mock(return_value=None))
    with pytest.raises(ValueError, match="metadata unavailable"):
        audits.severity("GHSA-test", [])


def test_unhandled_scored_format_is_an_error(monkeypatch):
    monkeypatch.setattr(
        audits,
        "advisory",
        Mock(
            return_value={
                "severity": [{"type": "CVSS_V4", "score": "CVSS:4.0/AV:N"}],
            }
        ),
    )
    with pytest.raises(ValueError, match="Unsupported CVSS"):
        audits.severity("GHSA-test", [])


@pytest.mark.parametrize(
    "rating,expected",
    [
        ("LOW", 0),
        ("MODERATE", 0),
        ("UNRATED", 0),
        ("HIGH", 1),
        ("CRITICAL", 1),
    ],
)
@pytest.mark.parametrize("ecosystem", ["python", "rust"])
def test_gate_threshold_and_visible_lower_ratings(
    monkeypatch, capsys, rating, expected, ecosystem
):
    monkeypatch.setattr(
        audits,
        "scan",
        Mock(
            return_value=[
                {
                    "id": "GHSA-test",
                    "dependency": {"name": "example", "version": "1.0"},
                }
            ]
        ),
    )
    if ecosystem == "rust":
        monkeypatch.setattr(
            audits,
            "scan",
            Mock(
                return_value=[
                    {
                        "advisory": {"id": "GHSA-test"},
                        "package": {"name": "example", "version": "1.0"},
                    }
                ]
            ),
        )
    monkeypatch.setattr(audits, "severity", Mock(return_value=rating))
    assert audits.check(["scanner"], ecosystem) == expected
    assert f"{rating}: example 1.0: GHSA-test" in capsys.readouterr().out


@pytest.mark.parametrize(
    "code,output",
    [
        (2, ""),
        (0, "not JSON"),
        (
            1,
            '{"summary":{"vulnerabilities":0},"vulnerabilities":[],"adverse_statuses":[]}',
        ),
        (
            0,
            '{"summary":{"vulnerabilities":1},"vulnerabilities":[],"adverse_statuses":[]}',
        ),
    ],
)
def test_scan_failures_are_not_successful_empty_scans(monkeypatch, code, output):
    monkeypatch.setattr(
        audits.subprocess,
        "run",
        Mock(return_value=subprocess.CompletedProcess([], code, output, "")),
    )
    with pytest.raises(ValueError):
        audits.scan(["uv"], "python")


def test_rust_scanner_operational_errors_block_even_with_valid_output(monkeypatch):
    result = subprocess.CompletedProcess(
        [],
        1,
        json.dumps(
            {
                "vulnerabilities": [],
                "warnings": {},
            }
        ),
        json.dumps(
            {
                "fields": {
                    "severity": "error",
                    "code": "fetch-error",
                    "message": "offline",
                }
            }
        ),
    )
    monkeypatch.setattr(audits.subprocess, "run", Mock(return_value=result))
    with pytest.raises(ValueError, match="cargo-deny error"):
        audits.scan(["cargo"], "rust")


def test_metadata_failure_blocks_but_does_not_skip_later_projects(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["audit", "python", ".", "other"])
    mock_check = Mock(side_effect=[OSError("offline"), 0])
    monkeypatch.setattr(audits, "check", mock_check)
    assert audits.main() == 2
    assert mock_check.call_count == 2


@pytest.mark.skipif(os.name == "nt", reason="CI summary uses POSIX bash")
@pytest.mark.parametrize(
    "python_outcome,rust_outcome,expected",
    [
        ("success", "success", 0),
        ("failure", "success", 1),
        ("success", "failure", 1),
        ("skipped", "success", 1),
    ],
)
def test_ci_job_blocks_either_audit_failure(
    tmp_path, python_outcome, rust_outcome, expected
):
    root = Path(__file__).resolve().parents[2]
    job = yaml.safe_load((root / ".github/workflows/ci_check.yml").read_text())["jobs"][
        "dependency-audits"
    ]
    assert not job.get("continue-on-error", False)
    summary = job["steps"][-1]
    result = subprocess.run(
        ["bash", "-e", "-c", summary["run"]],
        env=dict(
            os.environ,
            PYTHON_OUTCOME=python_outcome,
            RUST_OUTCOME=rust_outcome,
            GITHUB_STEP_SUMMARY=str(tmp_path / "summary"),
        ),
        capture_output=True,
        text=True,
    )
    assert result.returncode == expected
