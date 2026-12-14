# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Apply the High/Critical CI policy to uv and cargo-deny findings."""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
import re
import subprocess
import sys
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen


# The disclosure classifies these as critical-priority despite missing CVSS data.
# https://blog.trailofbits.com/2026/12/10/unpatched-critical-vulnerabilities-in-orjson/
CRITICAL_ADVISORIES = {
    "CVE-2026-111182",
    "CVE-2026-111186",
    "CVE-2026-111189",
    "CVE-2026-120505",
    "CVE-2026-120506",
}
RATINGS = {"LOW", "MODERATE", "HIGH", "CRITICAL"}


def cvss3_score(vector: str) -> float:
    """Calculate the CVSS v3.0/v3.1 base score, excluding temporal metrics."""
    parts = vector.split("/")
    if parts[0] not in {"CVSS:3.0", "CVSS:3.1"}:
        raise ValueError(f"Unsupported CVSS vector: {vector}")
    metrics = dict(part.split(":", 1) for part in parts[1:])
    if len(metrics) != len(parts) - 1:
        raise ValueError("Duplicate CVSS metrics")
    changed = {"U": False, "C": True}[metrics["S"]]
    impact = 1 - math.prod(
        1 - {"N": 0.0, "L": 0.22, "H": 0.56}[metrics[key]] for key in ("C", "I", "A")
    )
    impact = (
        7.52 * (impact - 0.029) - 3.25 * (impact - 0.02) ** 15
        if changed
        else 6.42 * impact
    )
    exploitability = (
        8.22
        * {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.2}[metrics["AV"]]
        * {"L": 0.77, "H": 0.44}[metrics["AC"]]
        * {"N": 0.85, "L": 0.68 if changed else 0.62, "H": 0.5 if changed else 0.27}[
            metrics["PR"]
        ]
        * {"N": 0.85, "R": 0.62}[metrics["UI"]]
    )
    if impact <= 0:
        return 0.0
    score = min((impact + exploitability) * (1.08 if changed else 1), 10)
    return math.ceil(score * 10 - 1e-10) / 10


@lru_cache(maxsize=None)
def advisory(advisory_id: str) -> dict | None:
    """Read severity metadata, not package matching, from the scanner's backend."""
    try:
        with urlopen(
            "https://api.osv.dev/v1/vulns/" + quote(advisory_id, safe=""),
            timeout=30,
        ) as response:
            record = json.load(response)
    except HTTPError as error:
        if error.code == 404:
            return None
        raise
    if not isinstance(record, dict) or record["id"] != advisory_id:
        raise ValueError(f"Unexpected advisory identity for {advisory_id}")
    return record


def score_rating(scores: list[dict]) -> str:
    # Unknown scored formats are errors, rather than silently dropping findings.
    score = max(cvss3_score(s["score"]) for s in scores)
    return (
        "CRITICAL"
        if score >= 9
        else "HIGH"
        if score >= 7
        else "MODERATE"
        if score >= 4
        else "LOW"
    )


def package_scores(record: dict, name: str | None, ecosystem: str | None) -> list[dict]:
    def normalized(value: str) -> str:
        return re.sub(r"[-_.]+", "-", value).lower() if ecosystem == "PyPI" else value

    return [
        score
        for affected in record.get("affected", [])
        if affected.get("package", {}).get("ecosystem") == ecosystem
        and name is not None
        and normalized(affected["package"]["name"]) == normalized(name)
        for score in affected.get("severity", [])
    ]


def severity(
    advisory_id: str,
    aliases: list[str],
    name: str | None = None,
    ecosystem: str | None = None,
) -> str:
    if CRITICAL_ADVISORIES.intersection([advisory_id, *aliases]):
        return "CRITICAL"
    record = advisory(advisory_id)
    if record is None:
        raise ValueError(f"Severity metadata unavailable for {advisory_id}")
    if CRITICAL_ADVISORIES.intersection(record.get("aliases", [])):
        return "CRITICAL"
    scoped = package_scores(record, name, ecosystem)
    if scoped:
        return score_rating(scoped)
    records = [record]
    rating = record.get("database_specific", {}).get("severity")
    if rating is not None and rating not in RATINGS | {"UNKNOWN"}:
        raise ValueError(f"Unsupported severity rating: {rating}")
    if rating in RATINGS:
        return rating
    # PYSEC/RustSec often defer their rating to a GitHub advisory alias.
    for alias in sorted(set(aliases + record.get("aliases", []))):
        if alias.startswith("GHSA-") and alias != advisory_id:
            other = advisory(alias)
            if other is not None:
                records.append(other)
                scoped = package_scores(other, name, ecosystem)
                if scoped:
                    return score_rating(scoped)
                rating = other.get("database_specific", {}).get("severity")
                if rating in RATINGS:
                    return rating
    scores = [s for r in records for s in r.get("severity", [])]
    if not scores:
        return "UNRATED"
    return score_rating(scores)


def scan(command: list[str], ecosystem: str) -> list[dict]:
    result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if result.returncode not in {0, 1}:
        raise ValueError(f"Scanner exited {result.returncode}: {result.stderr}")
    data = json.loads(result.stdout)
    if ecosystem == "python":
        findings = data["vulnerabilities"]
        if data["summary"]["vulnerabilities"] != len(findings):
            raise ValueError("uv vulnerability count does not match its findings")
        if data["adverse_statuses"]:
            raise ValueError(
                f"uv reported adverse package statuses: {data['adverse_statuses']}"
            )
    else:
        findings = data["vulnerabilities"] + [
            item for entries in data["warnings"].values() for item in entries
        ]
        advisory_codes = {"vulnerability", "unmaintained", "unsound", "notice"}
        for line in result.stderr.splitlines():
            diagnostic = json.loads(line)
            fields = diagnostic.get("fields", {})
            if (
                fields.get("severity") == "error"
                and fields.get("code") not in advisory_codes
            ):
                raise ValueError(f"cargo-deny error: {fields}")
    if result.returncode == 1 and not findings:
        raise ValueError("Scanner failed without reporting findings")
    return findings


def check(command: list[str], ecosystem: str) -> int:
    blocked = 0
    for finding in scan(command, ecosystem):
        item = finding if ecosystem == "python" else finding["advisory"]
        package = finding["dependency"] if ecosystem == "python" else finding["package"]
        rating = severity(
            item["id"],
            item.get("aliases", []),
            package["name"],
            "PyPI" if ecosystem == "python" else "crates.io",
        )
        print(
            f"{rating}: {package['name']} {package['version']}: {item['id']}",
            flush=True,
        )
        blocked += rating in {"HIGH", "CRITICAL"}
    print(f"{blocked} High/Critical findings", flush=True)
    return int(blocked > 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ecosystem", choices=["python", "rust"])
    parser.add_argument("projects", nargs="*")
    args = parser.parse_args()
    if args.ecosystem == "python" and not args.projects:
        parser.error("Python audit requires at least one project")
    status = 0
    commands = (
        [
            ["uv", "audit", "--locked", "--output-format", "json", "--project", p]
            for p in args.projects
        ]
        if args.ecosystem == "python"
        else [
            [
                "cargo",
                "deny",
                "--locked",
                "--all-features",
                "--format",
                "json",
                "check",
                "advisories",
                "--audit-compatible-output",
            ]
        ]
    )
    for command in commands:
        print("Auditing: " + " ".join(command), flush=True)
        try:
            status = max(status, check(command, args.ecosystem))
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        ) as error:
            print(f"Audit error: {error}", file=sys.stderr, flush=True)
            status = 2
    return status


if __name__ == "__main__":
    raise SystemExit(main())
