<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Durable Session Resume

- Declare `capabilities.session_resume` only when the adapter implements durable
  native sessions. Read `RuntimeContext.session_ref` at startup: a supplied
  reference reopens that conversation in `state_dir`. Omission starts fresh.
  `state_dir` controls retention. Native APIs own identifier interpretation and
  history restoration.
  Confirm identity in start output as `session_id` and in every
  `AgentRunResult.session_id`. Do not silently fall back after failed resume.
  Return structured startup `recovery_warnings` for safely restored but uncertain
  turns. Preserve native history and do not replay work. Require
  `AgentRunRequest.acknowledge_recovery` before new NeMo Fabric-controlled work.
  Keep native interface writers covered by the inherited state lock on Unix.
