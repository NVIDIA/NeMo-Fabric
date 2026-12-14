# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = yaml.safe_load(
    (REPO_ROOT / ".github/workflows/fern-docs.yml").read_text(encoding="utf-8")
)
JOBS = WORKFLOW["jobs"]


def _enabled(
    job,
    *,
    event="pull_request",
    action="opened",
    branch="786/merge",
    base="main",
    fork=False,
    docs=True,
    tag="",
    ref_type="branch",
    merged=False,
):
    # Evaluate the workflow's routing expressions, limited to their boolean,
    # equality, and startsWith subset. Missing context properties are empty.
    context = {
        "github.event_name": event,
        "github.event.action": action,
        "github.ref_name": branch,
        "github.base_ref": base,
        "github.ref_type": ref_type,
        "github.repository": "NVIDIA/NeMo-Fabric",
        "github.event.pull_request.head.repo.full_name": (
            "contributor/NeMo-Fabric" if fork else "NVIDIA/NeMo-Fabric"
        ),
        "github.event.pull_request.merged": merged,
        "needs.changed-files.outputs.docs": str(docs).lower(),
        "inputs.tag": tag,
    }
    return _evaluate(JOBS[job]["if"], context)


def _evaluate(expression, context):
    expression = expression.strip().removeprefix("${{").removesuffix("}}")
    expression = re.sub(
        r"\b(?:github|needs|inputs|steps)(?:\.[\w-]+)+",
        lambda match: repr(context.get(match[0], "")),
        expression,
    )
    expression = expression.replace("&&", " and ").replace("||", " or ")
    return bool(
        eval(
            " ".join(expression.split()),
            {"__builtins__": {}},
            {
                "startsWith": str.startswith,
                "true": True,
                "false": False,
                "null": None,
            },
        )
    )


@pytest.mark.parametrize(
    "action", ["opened", "synchronize", "reopened", "ready_for_review"]
)
@pytest.mark.parametrize("base", ["main", "feat/freehand"])
def test_native_pr_previews_include_stacked_prs(action, base):
    triggers = WORKFLOW[True]["pull_request"]
    assert action in triggers["types"]
    assert "branches" not in triggers  # Stacked PR bases must not be filtered out.
    assert _enabled("changed-files", action=action, base=base)
    assert _enabled("preview-docs", action=action, base=base)
    assert not _enabled("publish-dev-docs", action=action, base=base)
    assert not _enabled("release-version-docs", action=action, base=base)


def test_non_doc_pr_skips_preview():
    assert not _enabled("preview-docs", docs=False)


def test_fork_prs_require_the_vetted_mirror():
    assert not _enabled("changed-files", fork=True)
    assert not _enabled("preview-docs", fork=True)
    assert _enabled("changed-files", event="push", branch="pull-request/786")
    assert _enabled("preview-docs", event="push", branch="pull-request/786")
    assert not _enabled("publish-dev-docs", event="push", branch="pull-request/786")


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.skipif(
    os.name == "nt", reason="The Fern workflow runs on Ubuntu with Bash."
)
def test_native_mirrors_do_not_duplicate_preview_deployments(tmp_path, native):
    job = JOBS["changed-files"]
    step = next(s for s in job["steps"] if s.get("id") == "mirror")
    repo = "NVIDIA/NeMo-Fabric"
    head_repo = repo if native else "contributor/NeMo-Fabric"
    gh = tmp_path / "gh"
    gh.write_text(f"#!/bin/bash\nprintf '%s\\n' '{head_repo}'\n")
    gh.chmod(0o755)
    output = tmp_path / "output"
    output.touch()
    subprocess.run(
        ["bash", "-c", step["run"]],
        check=True,
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "GITHUB_REF_NAME": "pull-request/813",
            "GITHUB_REPOSITORY": repo,
            "GITHUB_OUTPUT": str(output),
        },
    )
    assert output.read_text() == ("native=true\n" if native else "")
    assert _evaluate(
        job["outputs"]["docs"],
        {
            "steps.mirror.outputs.native": "true" if native else "",
            "steps.filter.outputs.docs": "true",
            "github.event_name": "push",
        },
    ) == (not native)


@pytest.mark.parametrize("merged", [False, True])
def test_closed_prs_do_not_build_or_publish(merged):
    assert not _enabled("changed-files", action="closed", merged=merged)
    assert not _enabled("preview-docs", action="closed", merged=merged)
    assert not _enabled("publish-dev-docs", action="closed", merged=merged)
    assert _enabled("cleanup-preview-docs", action="closed", merged=merged) == merged


@pytest.mark.parametrize(
    "event,branch,tag,ref_type,dev,release",
    [
        ("push", "main", "", "branch", True, False),
        ("workflow_dispatch", "main", "", "branch", True, False),
        ("workflow_dispatch", "docs/freehand", "", "branch", False, False),
        ("workflow_dispatch", "pull-request/786", "", "branch", False, False),
        ("workflow_dispatch", "main", "v0.8.0", "branch", False, True),
        ("push", "v0.8.0", "", "tag", False, True),
    ],
)
def test_publish_routing(event, branch, tag, ref_type, dev, release):
    context = dict(event=event, branch=branch, tag=tag, ref_type=ref_type)
    assert not _enabled("preview-docs", **context)
    assert _enabled("publish-dev-docs", **context) == dev
    assert _enabled("release-version-docs", **context) == release


def test_native_preview_uses_head_commit_and_pr_metadata_permission():
    checkout = JOBS["preview-docs"]["steps"][0]
    assert (
        checkout["with"]["ref"]
        == "${{ github.event.pull_request.head.sha || github.sha }}"
    )
    assert JOBS["changed-files"]["permissions"]["pull-requests"] == "read"
    step = next(s for s in JOBS["preview-docs"]["steps"] if s.get("id") == "preview")
    assert step["env"]["PR_NUMBER"] == "${{ github.event.pull_request.number }}"
    assert step["env"]["FERN_DOCS_DEPLOY_MODE"] == "legacy"


@pytest.mark.parametrize(
    "pr_number,ref_name", [("786", "786/merge"), ("", "pull-request/786")]
)
@pytest.mark.parametrize("fern_exit", [0, 1])
@pytest.mark.skipif(
    os.name == "nt", reason="The Fern workflow runs on Ubuntu with Bash."
)
def test_preview_shell_preserves_id_url_and_failures(
    tmp_path, pr_number, ref_name, fern_exit
):
    step = next(s for s in JOBS["preview-docs"]["steps"] if s.get("id") == "preview")
    fern = tmp_path / "source-checkout/docs/node_modules/.bin/fern"
    fern.parent.mkdir(parents=True)
    fern.write_text(
        "#!/bin/bash\n"
        'printf "%s\\n" "$@" > "$GITHUB_WORKSPACE/fern-args"\n'
        'echo "Published docs to https://preview.example/nemo/fabric"\n'
        f"exit {fern_exit}\n"
    )
    fern.chmod(0o755)
    output = tmp_path / "output"
    result = subprocess.run(
        ["bash", "-c", step["run"]],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "GITHUB_WORKSPACE": str(tmp_path),
            "GITHUB_OUTPUT": str(output),
            "PR_NUMBER": pr_number,
            "GITHUB_REF_NAME": ref_name,
        },
    )
    assert result.returncode == fern_exit
    assert (tmp_path / "fern-args").read_text().splitlines() == [
        "generate",
        "--docs",
        "--preview",
        "--id",
        "nemo-fabric-pull-request-786",
    ]
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert values["pr_number"] == "786"
    if fern_exit:
        assert "url" not in values
        assert "Fern docs preview generation failed" in result.stdout
    else:
        assert values["url"] == (
            "https://preview.example/nemo/fabric/dev/about-nemo-fabric/overview"
        )


def test_preview_checks_the_published_page_before_commenting():
    steps = JOBS["preview-docs"]["steps"]
    names = [step["name"] for step in steps]
    assert names.index("Verify docs preview") < names.index("Comment preview URL on PR")
    verify = steps[names.index("Verify docs preview")]
    assert verify["env"]["PREVIEW_URL"] == "${{ steps.preview.outputs.url }}"
    assert "--fail" in verify["run"]
    assert '"$PREVIEW_URL" > /dev/null' in verify["run"]
    comment = steps[names.index("Comment preview URL on PR")]
    assert comment["with"]["message"] == (
        "Fern docs preview (PR changes, dev): ${{ steps.preview.outputs.url }}"
    )
    cleanup = next(
        s
        for s in JOBS["cleanup-preview-docs"]["steps"]
        if s["name"] == "Delete preview deployment"
    )
    assert 'preview_id="nemo-fabric-pull-request-${PR_NUMBER}"' in cleanup["run"]
