#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

: "${FABRIC_WHEELS_DIR:?Set FABRIC_WHEELS_DIR to portable wheels from the committed revision}"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(git -C "$script_dir" rev-parse --show-toplevel)"
mkdir -p "$repo_root/.tmp/harbor/fabric-swebench"
run_root="${FREEHAND_SWEBENCH_RUN_ROOT:-$(mktemp -d "$repo_root/.tmp/harbor/fabric-swebench/freehand.XXXXXX")}"
mkdir -p "$run_root"
stage_dir="$(mktemp -d "$run_root/.prepare.XXXXXX")"
trap 'rm -rf "$stage_dir"' EXIT
task_dir="$run_root/task"
if [[ -e "$task_dir" ]]; then
    echo "Task output already exists: $task_dir; choose a new run directory" >&2
    exit 2
fi
"${HARBOR_BIN:-harbor}" download swe-bench/django__django-13741 \
    --output-dir "$stage_dir" --export --overwrite
downloaded="$stage_dir/django__django-13741"
test -f "$downloaded/task.toml"
mkdir -p "$downloaded/environment/wheels"
shopt -s nullglob
for package in nemo_fabric nemo_fabric_runtime nemo_fabric_evidence nemo_fabric_adapter_contract nemo_fabric_adapter_catalog nemo_fabric_adapters_common nemo_fabric_adapters_freehand; do
    wheels=("$FABRIC_WHEELS_DIR/${package}-"*.whl)
    if [[ ${#wheels[@]} != 1 ]]; then
        echo "Expected one portable wheel for $package" >&2
        exit 2
    fi
    cp "${wheels[0]}" "$downloaded/environment/wheels/"
done
cp "$script_dir/freehand/Dockerfile" "$downloaded/environment/Dockerfile"
git -C "$repo_root" rev-parse HEAD > "$run_root/source-commit.txt"
mv "$downloaded" "$task_dir"
(cd "$run_root" && sha256sum task/environment/wheels/*.whl) > "$run_root/wheel-sha256.txt"
printf 'Prepared Freehand SWE-Bench task: %s\n' "$task_dir"
