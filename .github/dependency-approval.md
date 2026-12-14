<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dependency Approval Operations

When `nemo-fabric-dep-approvers` has been requested, an active member must submit
the complete phrase `Approved for dependencies` in a standalone PR comment or
a submitted review. Capitalization and surrounding whitespace are ignored.
The GitHub review vote (Approve, Comment, or Request changes) is separate from
the explicit dependency sign-off. Edited bodies, pending reviews, and dismissed
reviews do not qualify. Later unrelated review feedback does not erase a
matching sign-off; edit its body or dismiss that review to withdraw it.
Pushing new commits does not itself withdraw dependency approval. Each new head
is evaluated using the existing qualifying sign-offs on that PR; another
approval comment is not required.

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
The source commit is identified through GitHub's run metadata,
not the notification's display title. Retargeting a PR also triggers a recheck.

Every status writer holds the same concurrency lock for its commit from the
approval reads through publication. Event and manual rechecks use the same
worker. When open PRs share a commit, every PR on that commit must qualify
before its shared status can succeed. A recheck publishes pending before reading
approvals, so an interrupted worker does not retain an earlier success.

GitHub Actions delivery and API availability can delay checks; a withdrawn
review does not synchronously invalidate an already-published status. If a
notification or planner fails, request a manual recheck and verify its result.
Scheduled bulk reconciliation and scaling are deferred to a separate change.

To request recovery without posting a comment, run:

```bash
gh workflow run dependency-approval.yml --repo NVIDIA/NeMo-Fabric \
  -f pull_request_number=801
```

After the run completes, verify the separate `Dependency approval` status on the current head:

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
