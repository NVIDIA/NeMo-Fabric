<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Freehand Calculator Profile

This profile runs Harbor → NVIDIA NeMo Fabric → Freehand → a live model → the unchanged calculator verifier. Use a Linux host with Python 3.12, Docker, and an existing container-reachable Chat Completions endpoint. It installs NeMo Fabric from the same noneditable wheels on the host and task. Build the wheels on Linux so the native runtime wheel is compatible with the Linux task image.

## Prepare the Task and Wheels

Run from the repository root with the revision committed. Install the [source-build prerequisites](../../../../CONTRIBUTING.md#source-development), including `just` >= 1.50.0 and Rust. Build portable wheels outside the shared Harbor environment, then stage only the packages this profile needs:

```bash
(
  unset UV_PROJECT_ENVIRONMENT VIRTUAL_ENV
  just wheels
)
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

Install the same wheels into an isolated host environment and select the live model. The example below selects explicit no-auth mode. For an authenticated endpoint, export its HTTPS `FREEHAND_BASE_URL`, set `FREEHAND_AUTH=api_key`, and obtain `MODEL_API_KEY` through your normal credential source before running the setup below. Existing URL and authentication selections are preserved.

```bash
uv venv --python 3.12 "$FREEHAND_RUN_ROOT/host"
uv pip install --python "$FREEHAND_RUN_ROOT/host/bin/python" \
  "$TASK_DIR/environment/wheels/"*.whl 'harbor==0.24.0' 'freehand-ai==0.1.2'
export FREEHAND_MODEL="your-served-model-id"
export FREEHAND_BASE_URL="${FREEHAND_BASE_URL:-http://your-model-host:8000/v1}"
export FREEHAND_AUTH="${FREEHAND_AUTH:-none}"
export FREEHAND_MODEL_CONFIG="$(python3 - <<'PY'
import json, os
model = {"provider": "openai-chat", "model": os.environ["FREEHAND_MODEL"],
         "base_url": os.environ["FREEHAND_BASE_URL"],
         "settings": {"auth": os.environ["FREEHAND_AUTH"]}, "max_tokens": 4096}
if model["settings"]["auth"] == "api_key":
    model["api_key_env"] = "MODEL_API_KEY"
print(json.dumps(model))
PY
)"
freehand_agent_env=()
if [[ "$FREEHAND_AUTH" == api_key ]]; then
  : "${MODEL_API_KEY:?Export MODEL_API_KEY from your credential source}"
  freehand_agent_env=(--ae 'MODEL_API_KEY=${MODEL_API_KEY}')
fi
```

## Run One Trial

Run the public Harbor CLI with one attempt and explicit NeMo Fabric settings:

```bash
"$FREEHAND_RUN_ROOT/host/bin/harbor" run \
  "${freehand_agent_env[@]}" \
  --path "$TASK_DIR" \
  --agent nemo_fabric.integrations.harbor:FabricAgent \
  --model "$FREEHAND_MODEL" \
  --ak fabric_adapter_id=nvidia.fabric.freehand \
  --ak "fabric_model_config=$FREEHAND_MODEL_CONFIG" \
  --ak 'fabric_harness_settings={"capture_native_artifacts":true}' \
  --ak 'fabric_enabled_tools=["bash"]' \
  --ak fabric_config_base_dir=/app --ak fabric_workspace=/app \
  --ak fabric_runtime_timeout_seconds=300 --ak fabric_max_turns=20 \
  --job-name freehand-live --jobs-dir "$FREEHAND_RUN_ROOT/jobs" \
  --n-concurrent 1 --n-attempts 1
```

Inspect `$FREEHAND_RUN_ROOT/jobs/freehand-live/result.json` and the trial's normalized NeMo Fabric result and verifier logs. The expected result is one completed trial, zero exceptions, and reward 1.0. Harbor's CLI exit code alone does not prove a trial passed. This calculator smoke does not establish full-catalog or benchmark qualification.

The optional [replay helper](./run.sh) automates these steps, records source/image/wheel identities, and fails if Harbor reports a trial error. It accepts `FABRIC_WHEELS_DIR`, `FREEHAND_BASE_URL`, `FREEHAND_MODEL`, `FREEHAND_AUTH` (default `none`, or `api_key` with `MODEL_API_KEY`), and optional `HARBOR_BIN` and `FREEHAND_RUN_ROOT` environment variables.


After preparing the host above, run the helper with that Harbor executable and a fresh evidence directory:

```bash
(
  export FABRIC_WHEELS_DIR="$TASK_DIR/environment/wheels"
  export HARBOR_BIN="$FREEHAND_RUN_ROOT/host/bin/harbor"
  unset FREEHAND_RUN_ROOT
  bash examples/harbor/calculator/freehand/run.sh
)
```

Keep the model connection exports from the setup above. For API-key access, also export `MODEL_API_KEY` through your normal credential source before launching the helper.
