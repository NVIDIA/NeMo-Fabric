<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dependency approval smoke test

Temporary fixture for testing the dependency approval workflow from PR #799.
Close this test PR after validation.

Once the workflow is deployed and its membership credential is configured:

1. Request review from `NVIDIA/nemo-fabric-dep-approvers`.
2. Confirm `Dependency approval` fails without an explicit sign-off.
3. Confirm an ordinary GitHub approval does not satisfy the check.
4. Have an active team member comment exactly `Approved for dependencies`.
5. Confirm the status passes, then delete or edit that comment and confirm it fails.

This fixture changes no dependency manifests, lockfiles, or attributions.
