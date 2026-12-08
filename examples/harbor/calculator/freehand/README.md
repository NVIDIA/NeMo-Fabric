<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Freehand Calculator Profile

This profile runs Harbor → NVIDIA NeMo Fabric → Freehand → a live model → the unchanged calculator verifier. Use Python 3.12, Docker, and an existing container-reachable Chat Completions endpoint. It installs Fabric from the same noneditable wheels on the host and task.

## Prepare the Task and Wheels

Run from the repository root with the revision committed. Build portable wheels with `just wheels`, then stage only the packages this profile needs:

```bash
mkdir -p "$PWD/.tmp"
export FREEHAND_RUN_ROOT="$(mktemp -d "$PWD/.tmp/freehand-harbor.XXXXXX")"
export TASK_DIR="$FREEHAND_RUN_ROOT/task"
export TMPDIR="$FREEHAND_RUN_ROOT/tmp"
mkdir -p "$TASK_DIR/environment/wheels" "$TMPDIR"
cp examples/harbor/calculator/task/{instruction.md,task.toml} "$TASK_DIR/"
cp -r examples/harbor/calculator/task/tests "$TASK_DIR/"
cp examples/harbor/calculator/task/environment/calculator.py "$TASK_DIR/environment/"
cp examples/harbor/calculator/freehand/Dockerfile "$TASK_DIR/environment/Dockerfile"

for package in nemo_fabric nemo_fabric_runtime nemo_fabric_evidence nemo_fabric_adapter_contract nemo_fabric_adapter_catalog nemo_fabric_adapters_common nemo_fabric_adapters_freehand; do
  cp dist/"${package}-"*.whl "$TASK_DIR/environment/wheels/"
done
export FREEHAND_IMAGE="fabric-freehand:$(git rev-parse --short HEAD)"
python3 - <<'PY'
import os
from pathlib import Path
path = Path(os.environ["TASK_DIR"]) / "task.toml"
path.write_text(path.read_text().replace(
    "[environment]", '[environment]\ndocker_image = "' + os.environ["FREEHAND_IMAGE"] + '"'))
PY
docker build -t "$FREEHAND_IMAGE" "$TASK_DIR/environment"
```

The workspace-local `TMPDIR` keeps Harbor's generated Compose files visible to Snap Docker. The task copy changes only its image selection; instructions and verifier files stay unchanged. The existing calculator vendor tree is not replaced.

## Prepare the Host and Model

Install the same wheels into an isolated host environment and select the live model. For an authenticated endpoint, supply `MODEL_API_KEY` through your normal credential source rather than putting its value in commands. Use `unused` only for an explicitly unauthenticated endpoint.

```bash
uv venv --python 3.12 "$FREEHAND_RUN_ROOT/host"
uv pip install --python "$FREEHAND_RUN_ROOT/host/bin/python" \
  "$TASK_DIR/environment/wheels/"*.whl 'harbor==0.24.0' 'freehand-ai==0.1.2'
export FREEHAND_MODEL="your-served-model-id"
export FREEHAND_BASE_URL="http://your-model-host:8000/v1"
# For an unauthenticated endpoint only:
export MODEL_API_KEY=unused
export FREEHAND_MODEL_CONFIG="$(python3 - <<'PY'
import json, os
print(json.dumps({"provider": "openai-chat", "model": os.environ["FREEHAND_MODEL"],
    "base_url": os.environ["FREEHAND_BASE_URL"], "api_key_env": "MODEL_API_KEY",
    "max_tokens": 4096, "temperature": 0.2, "top_p": 0.9}))
PY
)"
```

## Run One Trial

Run the public Harbor CLI with one attempt and explicit Fabric settings:

```bash
"$FREEHAND_RUN_ROOT/host/bin/harbor" run \
  --path "$TASK_DIR" \
  --agent nemo_fabric.integrations.harbor:FabricAgent \
  --model "$FREEHAND_MODEL" \
  --ak fabric_adapter_id=nvidia.fabric.freehand \
  --ak "fabric_model_config=$FREEHAND_MODEL_CONFIG" \
  --ak 'fabric_harness_settings={"bash_timeout_s":30,"tool_output_max_chars":16000,"request_max_retries":1,"retry_budget_s":5}' \
  --ak 'fabric_enabled_tools=["bash"]' \
  --ak fabric_config_base_dir=/app --ak fabric_workspace=/app \
  --ak fabric_runtime_timeout_seconds=300 --ak fabric_max_turns=20 \
  --ae 'MODEL_API_KEY=${MODEL_API_KEY}' \
  --job-name freehand-live --jobs-dir "$FREEHAND_RUN_ROOT/jobs" \
  --n-concurrent 1 --n-attempts 1
```

Inspect `jobs/freehand-live/result.json` and the trial's normalized Fabric result and verifier logs. The expected result is one completed trial, zero exceptions, and reward 1.0. Harbor's CLI exit code alone does not prove a trial passed. This calculator smoke does not establish full-catalog or benchmark qualification.

The optional [replay helper](./run.sh) automates these steps, records source/image/wheel identities, and fails if Harbor reports a trial error. It accepts `FABRIC_WHEELS_DIR`, `FREEHAND_BASE_URL`, `FREEHAND_MODEL`, `MODEL_API_KEY`, and optional `HARBOR_BIN` and `FREEHAND_RUN_ROOT` environment variables.
