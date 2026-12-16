<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Selected Software Reports

The standard-library `nemo_fabric_evidence.evidence` module, also re-exported by `nemo_fabric_adapter_contract.evidence`, defines `ExecutionEvidence` and its inventory/observation types. These are shared report types; the closed `AgentRunResult` shape is unchanged. A caller can supply an explicit owner report through `FabricConfig.provenance.reports`. NeMo Fabric's shared lifecycle hosts also collect selected adapter software at initialization when provenance is enabled. Missing or invalid optional evidence must not fail an invocation. Preserve original capture time and full versions; report only selected components and existing owner reports, without new network or executable probes.
