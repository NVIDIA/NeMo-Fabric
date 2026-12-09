// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Control an exact invocation through the adapter's authenticated side channel.
use super::{artifact_manifest, default_artifact_root, results};
use crate::{FabricError, Result, RunPlan, RuntimeHandle};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::time::{Duration, Instant};

/// Select the original request. NVIDIA NeMo Fabric resolves the invocation before dispatch.
#[derive(Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CancelRequest {
    /// Original consumer request identifier within this runtime.
    #[schemars(length(min = 1), regex(pattern = r"^[^\u0000]*[^\s\u0000][^\u0000]*$"))]
    pub request_id: String,
    /// Total dispatch and acknowledgement budget in seconds.
    #[serde(default = "default_timeout")]
    #[schemars(extend("exclusiveMinimum"=0.0, "maximum"=300.0))]
    pub timeout_seconds: f64,
}
fn default_timeout() -> f64 {
    3.0
}

/// Evidence obtained from a cancellation attempt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CancelOutcome {
    /// The original native turn returned interrupted and incomplete.
    Cancelled,
    /// Hermes accepted cancellation; the original result is still pending.
    Pending,
    /// The original invocation completed before cancellation.
    AlreadyCompleted,
    /// The target is inactive or the request cannot be admitted.
    Rejected,
    /// The selected adapter does not expose turn cancellation.
    Unsupported,
    /// The owning runtime confirmed that cancellation failed.
    Failed,
    /// The available evidence cannot confirm the outcome.
    Unknown,
}
/// Readiness of the native session after the control attempt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SessionReadiness {
    /// The adapter observed that the session can accept a follow-up.
    Ready,
    /// The session must finish work or recover before a follow-up.
    Blocked,
    /// Session readiness has not been established.
    Unknown,
}
/// Evidence about external tool effects after cancellation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ToolEffects {
    /// The adapter confirmed that no tool effects remain outstanding.
    NoneOutstanding,
    /// Tool work is known to remain in progress.
    Ongoing,
    /// The adapter cannot establish whether tool effects remain.
    Unknown,
}

/// Evidence for the selected invocation, independent of its original RunResult.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CancelReport {
    /// Exact owning agent name.
    #[schemars(length(min = 1))]
    pub agent_name: String,
    /// Selected runtime lifecycle identifier.
    #[schemars(length(min = 1))]
    pub runtime_id: String,
    /// Original consumer request identifier within this runtime.
    #[schemars(length(min = 1))]
    pub request_id: String,
    /// Resolved invocation identifier, or null for an unresolved target.
    #[schemars(length(min = 1))]
    pub invocation_id: Option<String>,
    /// Evidence obtained from this control attempt.
    pub outcome: CancelOutcome,
    /// Bounded diagnostic identifier without native error text.
    #[schemars(regex(pattern = r"^[a-z][a-z0-9_]{0,63}$"))]
    pub reason_code: Option<String>,
    /// Whether the interrupted session can accept a follow-up.
    pub session_readiness: SessionReadiness,
    /// Whether unfinished external tool work is known to remain.
    pub tool_effects: ToolEffects,
}

/// Cancel one selected invocation while preserving its runtime and native session.
pub fn cancel_runtime(
    plan: &RunPlan,
    runtime: &RuntimeHandle,
    request: &CancelRequest,
) -> Result<CancelReport> {
    if request.request_id.trim().is_empty()
        || request.request_id.contains('\0')
        || !request.timeout_seconds.is_finite()
        || !(0.0 < request.timeout_seconds && request.timeout_seconds <= 300.0)
        || runtime.agent_name != plan.agent_name
    {
        return Err(FabricError::InvalidConfig {
            field: "cancel".into(),
            reason: "a valid target and finite positive deadline are required".into(),
        });
    }
    super::validate_runtime_handle(plan, runtime)?;
    let started = Instant::now();
    let mut report = CancelReport {
        agent_name: runtime.agent_name.clone(),
        runtime_id: runtime.runtime_id.clone(),
        request_id: request.request_id.clone(),
        invocation_id: None,
        outcome: CancelOutcome::Rejected,
        reason_code: Some("target_inactive".into()),
        session_readiness: SessionReadiness::Unknown,
        tool_effects: ToolEffects::Unknown,
    };
    if runtime.environment.provider == "openshell" {
        let command = crate::task_command::TaskCommand::Cancel {
            agent: runtime.agent_name.clone(),
            runtime_id: runtime.runtime_id.clone(),
            request_id: request.request_id.clone(),
            timeout_seconds: request.timeout_seconds,
        };
        let response = crate::environment::command_runtime(
            &runtime.environment,
            &command,
            Some(request.timeout_seconds.ceil() as u64),
        )?;
        return checked_command_response(response, report);
    }
    if !plan.capabilities.cancellation {
        report.outcome = CancelOutcome::Unsupported;
        report.reason_code = Some("unsupported_adapter".into());
        return Ok(report);
    }
    let root = artifact_manifest(plan)?
        .root
        .map_or_else(default_artifact_root, Ok)?;
    let Some(target) = results::invocation_target(
        &root,
        &runtime.agent_name,
        &runtime.runtime_id,
        &request.request_id,
    )?
    else {
        return Ok(report);
    };
    report.invocation_id = Some(target.handle.invocation_id.clone());
    if let Some(completed) = target.result {
        report.outcome = if completed.status == crate::RunStatus::Cancelled {
            CancelOutcome::Cancelled
        } else {
            CancelOutcome::AlreadyCompleted
        };
        report.reason_code = None;
        return Ok(report);
    }
    let remaining = request.timeout_seconds - started.elapsed().as_secs_f64();
    if remaining <= 0.0 {
        report.outcome = CancelOutcome::Unknown;
        report.reason_code = Some("control_timeout".into());
        return Ok(report);
    }
    let payload = json!({"operation":"cancel", "runtime_id":runtime.runtime_id,
        "invocation_id":target.handle.invocation_id,"timeout_seconds":remaining,  });
    match crate::check::adapter_request(&runtime.runtime_id, &payload, Duration::from_secs_f64(remaining)) {
        Ok(value) => {
            // Adapter reports carry only outcome evidence; identity is supplied by the reservation.
            let mut full = serde_json::to_value(&report).map_err(FabricError::SerializeJson)?;
            let Some(fields) = value.as_object() else {
                report.outcome = CancelOutcome::Unknown;
                report.reason_code = Some("control_unconfirmed".into());
                return Ok(report);
            };
            for (key, value) in fields {
                if ![
                    "outcome",
                    "reason_code",
                    "session_readiness",
                    "tool_effects",
                ]
                .contains(&key.as_str())
                {
                    report.outcome = CancelOutcome::Unknown;
                    report.reason_code = Some("control_unconfirmed".into());
                    return Ok(report);
                }
                full[key] = value.clone();
            }
            checked_report(full, report)
        }
        Err(_) => {
            report.outcome = CancelOutcome::Unknown;
            report.reason_code = Some("control_unconfirmed".into());
            Ok(report)
        }
    }
}

fn checked_command_response(
    response: crate::task_command::TaskCommandResponse,
    mut report: CancelReport,
) -> Result<CancelReport> {
    match response {
        crate::task_command::TaskCommandResponse::Returned { value } => {
            checked_report(value, report)
        }
        crate::task_command::TaskCommandResponse::Rejected { error }
            if error.effects == "none" && valid_reason_code(&error.code) =>
        {
            report.outcome = CancelOutcome::Rejected;
            report.reason_code = Some(error.code);
            Ok(report)
        }
        crate::task_command::TaskCommandResponse::Rejected { .. } => {
            report.outcome = CancelOutcome::Unknown;
            report.reason_code = Some("control_unconfirmed".into());
            Ok(report)
        }
    }
}

fn checked_report(value: Value, mut fallback: CancelReport) -> Result<CancelReport> {
    if let Ok(report) = serde_json::from_value::<CancelReport>(value) {
        if report.agent_name == fallback.agent_name
            && report.runtime_id == fallback.runtime_id
            && report.request_id == fallback.request_id
            && report.invocation_id.as_ref().is_none_or(|v| !v.is_empty())
            && (fallback.invocation_id.is_none() || report.invocation_id == fallback.invocation_id)
            && (!matches!(
                report.outcome,
                CancelOutcome::Cancelled | CancelOutcome::Pending | CancelOutcome::AlreadyCompleted
            ) || report.invocation_id.as_ref().is_some_and(|v| !v.is_empty()))
            && report.reason_code.as_deref().is_none_or(valid_reason_code)
        {
            return Ok(report);
        }
    }
    fallback.outcome = CancelOutcome::Unknown;
    fallback.reason_code = Some("control_unconfirmed".into());
    Ok(fallback)
}

fn valid_reason_code(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 64
        && value
            .bytes()
            .enumerate()
            .all(|(i, c)| c.is_ascii_lowercase() || i > 0 && (c.is_ascii_digit() || c == b'_'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openshell_cancel_rejections_preserve_definitive_evidence_and_bound_diagnostics() {
        let fallback = CancelReport {
            agent_name: "agent".into(),
            runtime_id: "runtime".into(),
            request_id: "request".into(),
            invocation_id: None,
            outcome: CancelOutcome::Rejected,
            reason_code: Some("target_inactive".into()),
            session_readiness: SessionReadiness::Unknown,
            tool_effects: ToolEffects::Unknown,
        };
        for (effects, code, outcome, reason) in [
            (
                "none",
                "runtime_unavailable".to_owned(),
                CancelOutcome::Rejected,
                "runtime_unavailable",
            ),
            ("none", "a".repeat(64), CancelOutcome::Rejected, ""),
            (
                "unknown",
                "runtime_unavailable".into(),
                CancelOutcome::Unknown,
                "control_unconfirmed",
            ),
            (
                "partial",
                "runtime_unavailable".into(),
                CancelOutcome::Unknown,
                "control_unconfirmed",
            ),
            (
                "none",
                "".into(),
                CancelOutcome::Unknown,
                "control_unconfirmed",
            ),
            (
                "none",
                "a".repeat(65),
                CancelOutcome::Unknown,
                "control_unconfirmed",
            ),
            (
                "none",
                "Private native error text".into(),
                CancelOutcome::Unknown,
                "control_unconfirmed",
            ),
            (
                "none",
                "1invalid".into(),
                CancelOutcome::Unknown,
                "control_unconfirmed",
            ),
        ] {
            let response = serde_json::from_value(json!({
                "status": "rejected", "error": {
                    "code": code, "stage": "steer", "effects": effects,
                    "details": {"private": "must not enter the report"}
                }
            }))
            .unwrap();
            let report = checked_command_response(response, fallback.clone()).unwrap();
            assert_eq!(report.outcome, outcome);
            assert_eq!(
                report.reason_code.as_deref(),
                Some(if reason.is_empty() {
                    code.as_str()
                } else {
                    reason
                })
            );
            assert_eq!(report.request_id, fallback.request_id);
            assert_eq!(report.runtime_id, fallback.runtime_id);
            assert!(report.invocation_id.is_none());
        }
    }
}
