#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build the code-review base first using demo-openshell-freehand-sdk.sh.
WORKLOAD_NAME=freehand-qualification
SUPPORTED_MODES=(fabric_owned)
IMAGE_DOCKERFILE="${FABRIC_ROOT}/tests/e2e/Dockerfile.openshell-freehand"
IMAGE_TAG=fabric-openshell-freehand:qualification
POLICY_FILE="${FABRIC_ROOT}/examples/code_review_agent/openshell-sdk-policy.yaml"
MODEL_ENV_ARGS=()

stage_workload_image() { :; }

run_workload_consumer() {
  shift # ownership is fixed to fabric_owned for this workload
  local sandbox_name=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --sandbox-name) sandbox_name="$2"; shift 2 ;;
      *) echo "Unexpected qualification option: $1" >&2; return 2 ;;
    esac
  done
  : "${sandbox_name:?Shared launcher must supply --sandbox-name}"
  OPENSHELL_FREEHAND_SANDBOX_NAME="${sandbox_name}" \
    OPENSHELL_FREEHAND_GATEWAY="http://127.0.0.1:${GATEWAY_PORT}" \
    OPENSHELL_FREEHAND_IMAGE="${RUNTIME_IMAGE}" \
    OPENSHELL_FREEHAND_CLI="${OPENSHELL_CLI}" \
    OPENSHELL_FREEHAND_RESULTS="${RESULT_DIR}" \
    "${DEMO_PYTHON_ENV}/bin/python" -m pytest tests/e2e/test_freehand_openshell.py -v -s
}
