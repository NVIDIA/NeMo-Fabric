// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Control an exact invocation through the adapter's authenticated side channel.
use super::{artifact_manifest, default_artifact_root, results};
use crate::{FabricError, Result, RunPlan, RuntimeHandle};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Select the original request. NVIDIA NeMo Fabric resolves the invocation before dispatch.
#[derive(Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CancelRequest {
    /// Original consumer request identifier within this runtime.
    #[schemars(
        length(min = 1),
        regex(
            pattern = r"^[\u0009-\u000d\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]*[^\u0000\u0009-\u000d\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000][^\u0000]*$"
        )
    )]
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
    /// The original cancelled result has been saved.
    Cancelled,
    /// Hermes accepted cancellation.
    /// The original result is still pending.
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
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[schemars(transform = report_schema)]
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

fn report_schema(schema: &mut schemars::Schema) {
    let required = schema
        .get_mut("required")
        .and_then(Value::as_array_mut)
        .expect("required report fields");
    required.push(json!("invocation_id"));
    required.push(json!("reason_code"));
    schema.insert("allOf".into(), serde_json::json!([{"if":{"properties":{"outcome":{"enum":["cancelled", "pending", "already_completed"]}}},"then":{"properties":{"invocation_id":{"type":"string","minLength":1}}}}]));
}

impl<'de> Deserialize<'de> for CancelReport {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        use serde::de::Error;
        let value = Value::deserialize(deserializer)?;
        let object = value
            .as_object()
            .ok_or_else(|| D::Error::custom("invalid cancellation report"))?;
        let keys = [
            "agent_name",
            "runtime_id",
            "request_id",
            "invocation_id",
            "outcome",
            "reason_code",
            "session_readiness",
            "tool_effects",
        ];
        if object.len() != keys.len() || keys.iter().any(|key| !object.contains_key(*key)) {
            return Err(D::Error::custom("invalid cancellation report fields"));
        }
        let required = |key| {
            object[key]
                .as_str()
                .filter(|text| !text.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| D::Error::custom("empty cancellation report identifier"))
        };
        let invocation_id = match &object["invocation_id"] {
            Value::Null => None,
            Value::String(text) if !text.is_empty() => Some(text.clone()),
            _ => {
                return Err(D::Error::custom(
                    "invalid cancellation invocation identifier",
                ));
            }
        };
        let reason_code = match &object["reason_code"] {
            Value::Null => None,
            Value::String(text) if valid_reason_code(text) => Some(text.clone()),
            _ => return Err(D::Error::custom("invalid cancellation reason code")),
        };
        let outcome: CancelOutcome =
            serde_json::from_value(object["outcome"].clone()).map_err(D::Error::custom)?;
        if matches!(
            outcome,
            CancelOutcome::Cancelled | CancelOutcome::Pending | CancelOutcome::AlreadyCompleted
        ) && invocation_id.is_none()
        {
            return Err(D::Error::custom(
                "cancellation outcome requires an invocation identifier",
            ));
        }
        Ok(Self {
            agent_name: required("agent_name")?,
            runtime_id: required("runtime_id")?,
            request_id: required("request_id")?,
            invocation_id,
            outcome,
            reason_code,
            session_readiness: serde_json::from_value(object["session_readiness"].clone())
                .map_err(D::Error::custom)?,
            tool_effects: serde_json::from_value(object["tool_effects"].clone())
                .map_err(D::Error::custom)?,
        })
    }
}

/// Cancel one selected invocation while preserving its runtime and native session.
pub fn cancel_runtime(
    plan: &RunPlan,
    runtime: &RuntimeHandle,
    request: &CancelRequest,
) -> Result<CancelReport> {
    cancel_runtime_with_deadline(plan, runtime, request, None)
}

/// Preserve an SDK caller's absolute expiry through native request processing.
#[doc(hidden)]
pub fn cancel_runtime_with_deadline(
    plan: &RunPlan,
    runtime: &RuntimeHandle,
    request: &CancelRequest,
    deadline_millis: Option<u64>,
) -> Result<CancelReport> {
    let entered_at = SystemTime::now();
    let started = Instant::now();
    if !super::valid_request_id(&request.request_id)
        || !request.timeout_seconds.is_finite()
        || !(0.0 < request.timeout_seconds && request.timeout_seconds <= 300.0)
        || runtime.agent_name != plan.agent_name
    {
        return Err(FabricError::InvalidConfig {
            field: "cancel".into(),
            reason: "a valid target and finite positive deadline are required".into(),
        });
    }
    let expiry = entered_at
        .checked_add(Duration::from_secs_f64(request.timeout_seconds))
        .and_then(|value| value.duration_since(UNIX_EPOCH).ok())
        .and_then(|value| u64::try_from(value.as_millis()).ok())
        .ok_or_else(|| FabricError::InvalidConfig {
            field: "cancel".into(),
            reason: "a representable control deadline is required".into(),
        })?;
    let deadline_millis = deadline_millis.map_or(expiry, |original| original.min(expiry));
    let remaining_budget = || {
        let relative = request.timeout_seconds - started.elapsed().as_secs_f64();
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();
        relative.min(deadline_millis as f64 / 1000.0 - now)
    };
    super::validate_runtime_handle(plan, runtime)?;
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
    let remaining = remaining_budget();
    if remaining <= 0.0 {
        report.outcome = CancelOutcome::Unknown;
        report.reason_code = Some("control_timeout".into());
        return Ok(report);
    }
    if runtime.environment.provider == "openshell" {
        let command = crate::task_command::TaskCommand::Cancel {
            agent: runtime.agent_name.clone(),
            runtime_id: runtime.runtime_id.clone(),
            request_id: request.request_id.clone(),
            timeout_seconds: remaining,
        };
        let response = crate::environment::command_runtime_with_deadline(
            &runtime.environment,
            &command,
            Some(remaining.ceil() as u64),
            crate::config::ResponseLimits::default(),
            Some(deadline_millis),
        );
        return checked_provider_response(response, report);
    }
    if !plan.capabilities.cancellation
        || !plan
            .adapter_descriptor
            .as_ref()
            .is_some_and(|adapter| adapter.descriptor.capabilities.cancellation)
    {
        report.outcome = CancelOutcome::Unsupported;
        report.reason_code = Some("unsupported_adapter".into());
        return Ok(report);
    }
    let root = artifact_manifest(plan)?
        .root
        .map_or_else(default_artifact_root, Ok)?;
    let target = results::invocation_target(
        &root,
        &runtime.agent_name,
        &runtime.runtime_id,
        &request.request_id,
    )?;
    report.invocation_id = target
        .as_ref()
        .map(|target| target.handle.invocation_id.clone());
    if remaining_budget() <= 0.0 {
        report.outcome = CancelOutcome::Unknown;
        report.reason_code = Some("control_timeout".into());
        return Ok(report);
    }
    let Some(target) = target else {
        return Ok(report);
    };
    if let Some(completed) = target.result {
        set_prior_completed_outcome(
            &mut report,
            super::response_limits::terminal_status(&completed),
        );
        return Ok(report);
    }
    let remaining = remaining_budget();
    if remaining <= 0.0 {
        report.outcome = CancelOutcome::Unknown;
        report.reason_code = Some("control_timeout".into());
        return Ok(report);
    }
    let payload = json!({"operation":"cancel", "runtime_id":runtime.runtime_id,
        "invocation_id":target.handle.invocation_id,"timeout_seconds":remaining, "deadline_millis": deadline_millis });
    let report = match crate::check::adapter_request(
        &runtime.runtime_id,
        &payload,
        Duration::from_secs_f64(remaining),
    ) {
        Ok(value) => {
            // Adapter reports carry only outcome evidence; identity is supplied by the reservation.
            let mut full = serde_json::to_value(&report).map_err(FabricError::SerializeJson)?;
            let Some(fields) = value.as_object().filter(|fields| {
                [
                    "outcome",
                    "reason_code",
                    "session_readiness",
                    "tool_effects",
                ]
                .iter()
                .all(|key| fields.contains_key(*key))
            }) else {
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
    }?;
    confirm_stored_result(
        report,
        || {
            let target = results::invocation_target(
                &root,
                &runtime.agent_name,
                &runtime.runtime_id,
                &request.request_id,
            )?;
            Ok(target.map(|target| {
                (
                    target.handle.invocation_id,
                    target
                        .result
                        .map(|result| super::response_limits::terminal_status(&result)),
                )
            }))
        },
        remaining_budget,
    )
}

fn set_prior_completed_outcome(report: &mut CancelReport, status: crate::RunStatus) {
    report.outcome = if status == crate::RunStatus::Cancelled {
        CancelOutcome::Cancelled
    } else {
        CancelOutcome::AlreadyCompleted
    };
    report.reason_code = None;
}

fn set_completed_outcome(report: &mut CancelReport, status: crate::RunStatus) {
    report.outcome = match status {
        crate::RunStatus::Cancelled => CancelOutcome::Cancelled,
        crate::RunStatus::Failed => CancelOutcome::Failed,
        crate::RunStatus::Succeeded => CancelOutcome::AlreadyCompleted,
    };
    report.reason_code = (report.outcome == CancelOutcome::Failed).then(|| "turn_failed".into());
}

fn confirm_stored_result(
    mut report: CancelReport,
    mut lookup: impl FnMut() -> Result<Option<(String, Option<crate::RunStatus>)>>,
    remaining: impl Fn() -> f64,
) -> Result<CancelReport> {
    let completed_rejection = report.outcome == CancelOutcome::Rejected
        && report.reason_code.as_deref() == Some("target_completed");
    let inactive_rejection = report.outcome == CancelOutcome::Rejected
        && report.reason_code.as_deref() == Some("target_inactive");
    let lost_reply = report.outcome == CancelOutcome::Unknown
        && report.reason_code.as_deref() == Some("control_unconfirmed");
    let one_lookup = inactive_rejection || lost_reply;
    if !completed_rejection
        && !one_lookup
        && !matches!(
            report.outcome,
            CancelOutcome::Cancelled
                | CancelOutcome::Pending
                | CancelOutcome::Failed
                | CancelOutcome::AlreadyCompleted
        )
    {
        return Ok(report);
    }
    if lost_reply {
        report.session_readiness = SessionReadiness::Unknown;
        report.tool_effects = ToolEffects::Unknown;
    }
    loop {
        if remaining() <= 0.0 {
            if one_lookup || report.outcome == CancelOutcome::Failed {
                return Ok(report);
            }
            if completed_rejection || report.outcome == CancelOutcome::AlreadyCompleted {
                report.outcome = CancelOutcome::Unknown;
                report.reason_code = Some("control_unconfirmed".into());
            } else {
                report.outcome = CancelOutcome::Pending;
                report.reason_code = Some("turn_result_pending".into());
            }
            return Ok(report);
        }
        let stored = match lookup() {
            Ok(value) => value,
            Err(_) => {
                report.outcome = CancelOutcome::Unknown;
                report.reason_code = Some("control_unconfirmed".into());
                return Ok(report);
            }
        };
        if remaining() <= 0.0 {
            continue;
        }
        match stored {
            Some((invocation_id, status))
                if Some(&invocation_id) == report.invocation_id.as_ref() =>
            {
                if let Some(status) = status {
                    if lost_reply && status == crate::RunStatus::Failed {
                        return Ok(report);
                    }
                    if report.outcome == CancelOutcome::Pending {
                        report.session_readiness = SessionReadiness::Unknown;
                        report.tool_effects = ToolEffects::Unknown;
                    }
                    if completed_rejection
                        || inactive_rejection
                        || report.outcome == CancelOutcome::AlreadyCompleted
                    {
                        set_prior_completed_outcome(&mut report, status);
                    } else {
                        set_completed_outcome(&mut report, status);
                    }
                    return Ok(report);
                }
            }
            _ if one_lookup => return Ok(report),
            _ => {
                report.outcome = CancelOutcome::Unknown;
                report.reason_code = Some("target_changed".into());
                return Ok(report);
            }
        }
        if one_lookup {
            return Ok(report);
        }
        let budget = remaining();
        if budget > 0.0 {
            std::thread::sleep(Duration::from_secs_f64(budget.min(0.01)));
        }
    }
}

fn checked_provider_response(
    response: Result<crate::task_command::TaskCommandResponse>,
    mut report: CancelReport,
) -> Result<CancelReport> {
    match response {
        Ok(value) => checked_command_response(value, report),
        Err(FabricError::EnvironmentProviderOperation { code, .. }) if code == "probe_timeout" => {
            report.outcome = CancelOutcome::Unknown;
            report.reason_code = Some("control_timeout".into());
            Ok(report)
        }
        Err(error) => Err(error),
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
    if value.get("invocation_id").is_some()
        && value.get("reason_code").is_some()
        && let Ok(report) = serde_json::from_value::<CancelReport>(value)
    {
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
    fn public_report_schema_matches_registered_contract() {
        let direct = serde_json::to_value(schemars::schema_for!(CancelReport)).unwrap();
        let registered =
            crate::schema::generate_schema(crate::schema::SchemaName::CancelReport).unwrap();
        assert_eq!(direct, registered);
    }

    #[test]
    fn public_report_rejects_confirmed_outcomes_without_invocation() {
        let mut value = serde_json::to_value(report_for_test(CancelOutcome::Rejected)).unwrap();
        value["invocation_id"] = Value::Null;
        assert!(serde_json::from_value::<CancelReport>(value.clone()).is_ok());
        for outcome in ["cancelled", "pending", "already_completed"] {
            value["outcome"] = Value::from(outcome);
            assert!(serde_json::from_value::<CancelReport>(value.clone()).is_err());
        }
    }

    #[test]
    fn failed_ack_stays_failed_when_result_publication_times_out() {
        let mut report = report_for_test(CancelOutcome::Failed);
        report.reason_code = Some("turn_failed".into());
        let checked =
            confirm_stored_result(report, || Ok(Some(("original".into(), None))), || 0.0).unwrap();
        assert_eq!(checked.outcome, CancelOutcome::Failed);
        assert_eq!(checked.reason_code.as_deref(), Some("turn_failed"));
    }

    #[test]
    fn already_completed_without_published_result_stays_unconfirmed() {
        let checked = confirm_stored_result(
            report_for_test(CancelOutcome::AlreadyCompleted),
            || Ok(Some(("original".into(), None))),
            || 0.0,
        )
        .unwrap();
        assert_eq!(checked.outcome, CancelOutcome::Unknown);
        assert_eq!(checked.reason_code.as_deref(), Some("control_unconfirmed"));
    }

    #[test]
    fn lost_reply_does_not_attribute_an_independent_failure_to_cancel() {
        let mut report = report_for_test(CancelOutcome::Unknown);
        report.reason_code = Some("control_unconfirmed".into());
        let checked = confirm_stored_result(
            report,
            || Ok(Some(("original".into(), Some(crate::RunStatus::Failed)))),
            || 1.0,
        )
        .unwrap();
        assert_eq!(checked.outcome, CancelOutcome::Unknown);
        assert_eq!(checked.reason_code.as_deref(), Some("control_unconfirmed"));
    }

    #[test]
    fn already_completed_ack_preserves_prior_failure() {
        let checked = confirm_stored_result(
            report_for_test(CancelOutcome::AlreadyCompleted),
            || Ok(Some(("original".into(), Some(crate::RunStatus::Failed)))),
            || 0.1,
        )
        .unwrap();
        assert_eq!(checked.outcome, CancelOutcome::AlreadyCompleted);
    }

    #[test]
    fn completed_target_waits_for_result_publication() {
        let mut report = report_for_test(CancelOutcome::Rejected);
        report.reason_code = Some("target_completed".into());
        let mut reads = 0;
        let checked = confirm_stored_result(
            report,
            || {
                reads += 1;
                Ok(Some((
                    "original".into(),
                    (reads > 1).then_some(crate::RunStatus::Succeeded),
                )))
            },
            || 0.1,
        )
        .unwrap();
        assert_eq!(reads, 2);
        assert_eq!(checked.outcome, CancelOutcome::AlreadyCompleted);
    }

    #[test]
    fn lost_control_reply_checks_exact_saved_result() {
        let mut report = report_for_test(CancelOutcome::Unknown);
        report.reason_code = Some("control_unconfirmed".into());
        let checked = confirm_stored_result(
            report,
            || Ok(Some(("original".into(), Some(crate::RunStatus::Cancelled)))),
            || 0.1,
        )
        .unwrap();
        assert_eq!(checked.outcome, CancelOutcome::Cancelled);
        assert_eq!(checked.session_readiness, SessionReadiness::Unknown);
        assert_eq!(checked.tool_effects, ToolEffects::Unknown);
    }

    #[test]
    fn provider_timeout_returns_a_typed_control_report() {
        let fallback: CancelReport = serde_json::from_value(json!({"agent_name":"a", "runtime_id":"r", "request_id":"q", "invocation_id":null, "outcome":"rejected", "reason_code":"target_inactive", "session_readiness":"unknown", "tool_effects":"unknown"})).unwrap();
        let report = checked_provider_response(
            Err(FabricError::EnvironmentProviderOperation {
                operation: "command".into(),
                provider: "openshell".into(),
                code: "probe_timeout".into(),
                message: "deadline expired".into(),
            }),
            fallback,
        )
        .unwrap();
        assert_eq!(report.outcome, CancelOutcome::Unknown);
        assert_eq!(report.reason_code.as_deref(), Some("control_timeout"));
    }

    #[test]
    fn remote_reports_require_explicit_nullable_fields() {
        let value = json!({"agent_name":"agent", "runtime_id":"runtime", "request_id":"request", "invocation_id":null, "outcome":"rejected", "reason_code":null , "session_readiness":"unknown", "tool_effects":"unknown"});
        let fallback: CancelReport = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(
            checked_report(value.clone(), fallback.clone())
                .unwrap()
                .outcome,
            CancelOutcome::Rejected
        );
        for key in ["reason_code", "invocation_id"] {
            let mut missing = value.clone();
            missing.as_object_mut().unwrap().remove(key);
            assert_eq!(
                checked_report(missing, fallback.clone()).unwrap().outcome,
                CancelOutcome::Unknown
            );
        }
    }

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

    fn report_for_test(outcome: CancelOutcome) -> CancelReport {
        CancelReport {
            agent_name: "agent".into(),
            runtime_id: "runtime".into(),
            request_id: "request".into(),
            invocation_id: Some("original".into()),
            outcome,
            reason_code: None,
            session_readiness: SessionReadiness::Blocked,
            tool_effects: ToolEffects::Unknown,
        }
    }

    #[test]
    fn prior_failure_is_already_completed_and_prior_cancel_is_preserved() {
        for (status, expected) in [
            (crate::RunStatus::Failed, CancelOutcome::AlreadyCompleted),
            (crate::RunStatus::Succeeded, CancelOutcome::AlreadyCompleted),
            (crate::RunStatus::Cancelled, CancelOutcome::Cancelled),
        ] {
            let mut report = report_for_test(CancelOutcome::Rejected);
            set_prior_completed_outcome(&mut report, status);
            assert_eq!(report.outcome, expected);
            assert_eq!(report.reason_code, None);
        }
    }

    #[test]
    fn post_dispatch_storage_failure_preserves_target_and_uncertainty() {
        let report = report_for_test(CancelOutcome::Pending);
        let checked = confirm_stored_result(
            report,
            || {
                Err(FabricError::InvalidConfig {
                    field: "test".into(),
                    reason: "private".into(),
                })
            },
            || 1.0,
        )
        .unwrap();
        assert_eq!(checked.outcome, CancelOutcome::Unknown);
        assert_eq!(checked.invocation_id.as_deref(), Some("original"));
        assert_eq!(checked.reason_code.as_deref(), Some("control_unconfirmed"));
    }

    #[test]
    fn completed_rejection_rechecks_result_without_claiming_an_interrupt() {
        for reason in ["target_completed", "target_inactive"] {
            for status in [
                None,
                Some(crate::RunStatus::Succeeded),
                Some(crate::RunStatus::Failed),
            ] {
                let mut report = report_for_test(CancelOutcome::Rejected);
                report.reason_code = Some(reason.into());
                let checks = std::cell::Cell::new(0);
                let checked = confirm_stored_result(
                    report,
                    || Ok(Some(("original".into(), status.clone()))),
                    || {
                        let count = checks.get();
                        checks.set(count + 1);
                        if count < 2 { 1.0 } else { 0.0 }
                    },
                )
                .unwrap();
                assert_eq!(
                    checked.outcome,
                    if status.is_some() {
                        CancelOutcome::AlreadyCompleted
                    } else if reason == "target_completed" {
                        CancelOutcome::Unknown
                    } else {
                        CancelOutcome::Rejected
                    }
                );
            }
        }
    }

    #[test]
    fn saved_result_discards_pending_readiness() {
        let mut report = report_for_test(CancelOutcome::Pending);
        report.tool_effects = ToolEffects::Ongoing;
        let checked = confirm_stored_result(
            report,
            || Ok(Some(("original".into(), Some(crate::RunStatus::Cancelled)))),
            || 1.0,
        )
        .unwrap();
        assert_eq!(checked.outcome, CancelOutcome::Cancelled);
        assert_eq!(checked.session_readiness, SessionReadiness::Unknown);
        assert_eq!(checked.tool_effects, ToolEffects::Unknown);
    }

    #[test]
    fn cancellation_confirmation_requires_the_original_stored_result() {
        let report = CancelReport {
            agent_name: "agent".into(),
            runtime_id: "runtime".into(),
            request_id: "request".into(),
            invocation_id: Some("original".into()),
            outcome: CancelOutcome::Cancelled,
            reason_code: None,
            session_readiness: SessionReadiness::Ready,
            tool_effects: ToolEffects::Unknown,
        };
        // A native result without a saved RunResult stays pending even after a host crash.
        let pending = confirm_stored_result(
            report.clone(),
            || Ok(Some(("original".into(), None))),
            || 0.0,
        )
        .unwrap();
        assert_eq!(pending.outcome, CancelOutcome::Pending);
        assert_eq!(pending.session_readiness, SessionReadiness::Ready);
        // A delayed save establishes confirmation within the same cancellation budget.
        let mut reads = 0;
        let saved = confirm_stored_result(
            report.clone(),
            || {
                reads += 1;
                Ok(Some((
                    "original".into(),
                    (reads > 1).then_some(crate::RunStatus::Cancelled),
                )))
            },
            || 0.1,
        )
        .unwrap();
        assert_eq!(saved.outcome, CancelOutcome::Cancelled);
        assert_eq!(reads, 2);
        let failed = confirm_stored_result(
            report.clone(),
            || Ok(Some(("original".into(), Some(crate::RunStatus::Failed)))),
            || 0.1,
        )
        .unwrap();
        assert_eq!(failed.outcome, CancelOutcome::Failed);
        let changed = confirm_stored_result(
            report,
            || {
                Ok(Some((
                    "replacement".into(),
                    Some(crate::RunStatus::Cancelled),
                )))
            },
            || 0.1,
        )
        .unwrap();
        assert_eq!(changed.outcome, CancelOutcome::Unknown);
        assert_eq!(changed.reason_code.as_deref(), Some("target_changed"));
    }
}
