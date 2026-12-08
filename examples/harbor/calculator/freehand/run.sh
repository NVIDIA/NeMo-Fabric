#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

: "${FABRIC_WHEELS_DIR:?Set FABRIC_WHEELS_DIR to wheels built from the committed revision}"
: "${FREEHAND_BASE_URL:?Set the container-reachable Chat Completions base URL}"
: "${FREEHAND_MODEL:?Set the served model identifier}"
export FREEHAND_AUTH="${FREEHAND_AUTH:-none}"
credential_args=()
if [[ "$FREEHAND_AUTH" == api_key ]]; then
    : "${MODEL_API_KEY:?Set MODEL_API_KEY for API-key authentication}"
    credential_args=(--ae 'MODEL_API_KEY=${MODEL_API_KEY}')
elif [[ "$FREEHAND_AUTH" != none ]]; then
    echo "FREEHAND_AUTH must be none or api_key" >&2
    exit 2
fi
root="$(git rev-parse --show-toplevel)"
mkdir -p "$root/.tmp"
run_root="${FREEHAND_RUN_ROOT:-$(mktemp -d "$root/.tmp/freehand-harbor.XXXXXX")}"
mkdir -p "$run_root/tmp"
export TMPDIR="$run_root/tmp"
task_dir="$run_root/task"
mkdir -p "$task_dir/environment/wheels"
cp "$root/examples/harbor/calculator/task/instruction.md" "$task_dir/"
cp "$root/examples/harbor/calculator/task/task.toml" "$task_dir/"
cp -r "$root/examples/harbor/calculator/task/tests" "$task_dir/"
cp "$root/examples/harbor/calculator/task/environment/calculator.py" "$task_dir/environment/"
cp "$root/examples/harbor/calculator/freehand/Dockerfile" "$task_dir/environment/Dockerfile"
shopt -s nullglob
for package in nemo_fabric nemo_fabric_runtime nemo_fabric_evidence nemo_fabric_adapter_contract nemo_fabric_adapter_catalog nemo_fabric_adapters_common nemo_fabric_adapters_freehand; do
    wheels=("$FABRIC_WHEELS_DIR/${package}-"*.whl)
    if [[ ${#wheels[@]} != 1 ]]; then
        echo "Expected one wheel for $package" >&2
        exit 1
    fi
    cp "${wheels[0]}" "$task_dir/environment/wheels/"
done
image="fabric-freehand:$(git rev-parse --short HEAD)"
python3 - "$task_dir/task.toml" "$image" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
path.write_text(path.read_text().replace('[environment]', '[environment]\ndocker_image = "' + sys.argv[2] + '"'))
PY
git rev-parse HEAD > "$run_root/source-commit.txt"
sha256sum "$task_dir/environment/wheels/"*.whl > "$run_root/wheel-sha256.txt"
docker build -t "$image" "$task_dir/environment"
docker image inspect "$image" --format '{{.Id}}' > "$run_root/image-id.txt"
model_config="$(python3 - <<'PY'
import json, os
model = {"provider": "openai-chat", "model": os.environ["FREEHAND_MODEL"],
    "base_url": os.environ["FREEHAND_BASE_URL"], "settings": {"auth": os.environ["FREEHAND_AUTH"]},
    "max_tokens": 4096}
if os.environ["FREEHAND_AUTH"] == "api_key":
    model["api_key_env"] = "MODEL_API_KEY"
print(json.dumps(model))
PY
)"
"${HARBOR_BIN:-harbor}" run --path "$task_dir" \
    --agent nemo_fabric.integrations.harbor:FabricAgent \
    --model "$FREEHAND_MODEL" \
    --ak fabric_adapter_id=nvidia.fabric.freehand \
    --ak "fabric_model_config=$model_config" \
    --ak 'fabric_harness_settings={"capture_native_artifacts":true}' \
    --ak 'fabric_enabled_tools=["bash"]' \
    --ak fabric_config_base_dir=/app --ak fabric_workspace=/app \
    --ak fabric_runtime_timeout_seconds=300 --ak fabric_max_turns=20 \
    ${credential_args[@]+"${credential_args[@]}"} \
    --job-name freehand-live --jobs-dir "$run_root/jobs" \
    --n-concurrent 1 --n-attempts 1
python3 - "$run_root/jobs/freehand-live/result.json" <<'PYRESULT'
import json, sys
from pathlib import Path
result = json.loads(Path(sys.argv[1]).read_text())
stats = result["stats"]
if stats["n_errored_trials"] or stats["n_completed_trials"] != 1:
    raise SystemExit("Harbor trial failed; inspect the retained result.json and trial logs")
PYRESULT
printf 'Evidence: %s\n' "$run_root"
