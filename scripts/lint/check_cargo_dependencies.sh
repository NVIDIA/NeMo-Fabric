#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# cargo-deny refreshes a separate Git checkout for its advisory database.
# Do not let a commit hook's repository-local Git environment affect it.
while IFS= read -r git_local_variable; do
    unset "$git_local_variable"
done < <(git rev-parse --local-env-vars)

# License policy and evidence remain with cargo-about and the attribution hooks.
exec cargo deny --locked --all-features check advisories
