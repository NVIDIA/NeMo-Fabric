#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Sourced by examples/openshell/run-demo.sh.
WORKLOAD_NAME=code-review-freehand
SUPPORTED_MODES=(caller_owned fabric_owned)
IMAGE_DOCKERFILE="${WORKLOAD_ROOT}/Dockerfile.openshell-freehand-sdk"
IMAGE_TAG="fabric-code-review-freehand-sdk:local"
POLICY_FILE="${OPENSHELL_CODE_REVIEW_POLICY:-${WORKLOAD_ROOT}/openshell-sdk-policy.yaml}"
FREEHAND_MODEL_AUTH="${OPENSHELL_CODE_REVIEW_AUTH:-none}"
: "${OPENSHELL_CODE_REVIEW_MODEL:?Set the exact served model ID}"
: "${OPENSHELL_CODE_REVIEW_BASE_URL:?Set a model URL reachable from the sandbox}"
if [[ "${FREEHAND_MODEL_AUTH}" != none && "${FREEHAND_MODEL_AUTH}" != api_key ]]; then
  echo "ERROR: OPENSHELL_CODE_REVIEW_AUTH must be none or api_key" >&2
  exit 2
fi
MODEL_ENV_ARGS=()
if [[ "${FREEHAND_MODEL_AUTH}" == api_key ]]; then
  MODEL_ENV_ARGS=(--provider hosted)
fi

stage_workload_image() {
  if [[ "${FREEHAND_MODEL_AUTH}" == none && -z "${OPENSHELL_CODE_REVIEW_POLICY:-}" ]]; then
    POLICY_FILE="${RESULT_DIR}/freehand-policy.json"
    "${DEMO_PYTHON_ENV}/bin/python" -m examples.code_review_agent.openshell_freehand_policy \
      --base-url "${OPENSHELL_CODE_REVIEW_BASE_URL}" --output "${POLICY_FILE}"
  fi
}

configure_workload_gateway() {
  if [[ "${FREEHAND_MODEL_AUTH}" == none ]]; then
    return
  fi
  local profile="${OPENSHELL_MODEL_PROVIDER_PROFILE:-${WORKLOAD_ROOT}/openshell-provider.yaml}"
  local key provider_type
  if [[ -n "${OPENSHELL_MODEL_PROVIDER_PROFILE:-}" ]]; then
    key="${OPENAI_API_KEY:?Set OPENAI_API_KEY for the selected provider profile}"
  else
    key="${NVIDIA_API_KEY:?Set NVIDIA_API_KEY for the NVIDIA provider profile}"
  fi
  provider_type="$(sed -nE 's/^id:[[:space:]]*([[:alnum:]][[:alnum:]_.-]*)[[:space:]]*$/\1/p' "${profile}")"
  if [[ -z "${provider_type}" ]]; then
    echo "ERROR: provider profile needs a top-level unquoted id" >&2
    return 2
  fi
  "${OPENSHELL_CLI}" --gateway-endpoint "http://127.0.0.1:${GATEWAY_PORT}" \
    provider profile import --file "${profile}"
  OPENAI_API_KEY="${key}" "${OPENSHELL_CLI}" --gateway-endpoint "http://127.0.0.1:${GATEWAY_PORT}" \
    provider create --name hosted --type "${provider_type}" --credential OPENAI_API_KEY
}

run_workload_consumer() {
  local ownership="$1"
  shift
  uv run --no-sync python -m examples.code_review_agent.openshell_sdk_consumer \
    --harness freehand --auth "${FREEHAND_MODEL_AUTH}" \
    --ownership "${ownership}" --gateway "http://127.0.0.1:${GATEWAY_PORT}" \
    --image "${RUNTIME_IMAGE}" --policy-file "${POLICY_FILE}" \
    --results-file "${RESULT_DIR}/${ownership}-report.json" \
    --model "${OPENSHELL_CODE_REVIEW_MODEL}" --base-url "${OPENSHELL_CODE_REVIEW_BASE_URL}" "$@"
}
