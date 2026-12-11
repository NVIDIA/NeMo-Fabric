---
id: docs-split
name: Separate documentation from code
mode: warning
report: platform
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

Stacked PRs are allowed. Evaluate only this PR's diff against its declared base
branch; do not combine changes from separate PRs in a stack or warn merely
because a documentation PR depends on a code PR. Inspect the changed-file list,
including old and new paths for renames.

Fail if the PR changes both code and either files under `docs/` outside
`docs/reference/api/` or the repository-root `README.md`. Generated API reference
changes under `docs/reference/api/` may stay in the same PR as code and must not
trigger a split recommendation.

Code includes application or library source, tests, executable examples, and
build or runtime configuration. Documentation snippets, prose, and
documentation-only metadata or configuration do not count as code for this check.

On failure, list the triggering documentation and code paths in the check result
and recommend separate, linked PRs: keep non-exempt `docs/` and root `README.md`
changes in a non-code documentation PR and put code changes in a separate PR.
Coordinate their merge timing so the documentation stays aligned with the
implementation.

Pass when only documentation or only code is changed, or when documentation is
combined only with other non-code changes. This is advisory guidance: report a
warning rather than a merge-blocking failure.
