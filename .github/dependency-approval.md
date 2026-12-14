<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dependency Approval Operations

When `nemo-fabric-dep-approvers` has been requested, an active member must submit
the complete phrase `Approved for dependencies` in a standalone PR comment or
an approved review. Capitalization and surrounding whitespace are ignored.
Edited bodies do not qualify. A review must be the author's current opinionated
review and remain approved.

A verified standalone comment is sufficient without querying reviews. Review
approvals also require the PR to target the default branch and retain its trusted
notification workflow in the merge ref. The evaluator checks the complete PR
file list, including removals and renames. PRs that change
`.github/workflows/dependency-approval-review.yml` must use a standalone comment.
Existing PRs inherit a newly added notification workflow from the base branch.

## Rechecks and Recovery

Review submissions, edits, and dismissals notify the trusted default-branch
workflow. The notification contains no approval authority: the evaluator reads
current PR data, edit history, and team membership itself.
The source PR is identified through GitHub's run associations or commit metadata,
not the notification's display title. Retargeting a PR also triggers a recheck.

Every status writer holds the same concurrency lock for its commit from the
approval reads through publication. Scheduled and individual rechecks use the
same worker. When open PRs share a commit, every PR on that commit must qualify
before its shared status can succeed.
Unchanged final decisions do not append more commit statuses. Bulk planning
keeps at most 256 heads in one matrix and dispatches additional single-head runs
for the remainder; those workers use the same commit locks.

The trusted workflow also rechecks all open PRs on a five-minute schedule and
when the default-branch policy changes. This recovers missed notifications and
transient API errors. Reconciliation continues to other PRs if one check fails.
GitHub Actions scheduling and API availability can delay these checks; a
withdrawn review does not synchronously invalidate an already-published status.

To request recovery without posting a comment, run:

```bash
gh workflow run dependency-approval.yml --repo NVIDIA/NeMo-Fabric \
  -f pull_request_number=801
```

Use `pull_request_number=all` to recheck every open PR. After the run completes,
verify the separate `Dependency approval` status on the current head:

```bash
head_sha=$(gh pr view 801 --repo NVIDIA/NeMo-Fabric --json headRefOid --jq .headRefOid)
gh api "repos/NVIDIA/NeMo-Fabric/commits/$head_sha/status" \
  --jq '.statuses[] | select(.context == "Dependency approval") | {state, description}'
```

## Rollback to Comment-Only Approval

A code revert does not erase statuses previously granted by a review. Inventory
open PRs and closed, unmerged PR heads before rollback. Pause the Dependency Approval workflow and drain
or cancel its in-flight runs before restoring comment-only evaluation, so a
worker using the previous policy cannot publish after recovery. Re-enable the
restored workflow, then recheck each current head using an event it supports.

Reset the status on each closed, unmerged head so reopening cannot reuse an
earlier review-only grant. Use an authorized administrator credential:

```bash
gh api --method POST repos/NVIDIA/NeMo-Fabric/statuses/CLOSED_HEAD_SHA \
  -f state=failure -f context='Dependency approval' \
  -f description='Dependency approval needs rechecking after policy rollback.'
```

After resetting closed heads, recheck every open head, including any that shared
a commit with a closed PR. Reopened PRs trigger the restored evaluator normally.

The original workflow handles `pull_request_target` and `issue_comment`. For
each affected PR, rerun a **Check dependency approval** workflow run associated
with that PR from before review support was introduced. Its trusted checkout
executes the restored evaluator:

```bash
gh run rerun PREVIOUS_RUN_ID --repo NVIDIA/NeMo-Fabric
```

Verify the `Dependency approval` status on each current head with the command
above. A review-only approval must become a failure; an independently valid
standalone comment may remain successful. Do not treat the revert as complete
until each affected head has a replacement status. If no prior eligible run is
available, a new standalone comment triggers the restored workflow.
