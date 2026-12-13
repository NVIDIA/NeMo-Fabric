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
pub struct SteerRequest {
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
    /// Correction delivered to the active turn.
    #[schemars(
        length(min = 1, max = 2048),
        regex(
            pattern = r"^[\s\S]*[^\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000][\s\S]*$"
        )
    )]
    pub message: String,
}
fn default_timeout() -> f64 {
    3.0
}

/// Evidence obtained from a steering attempt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SteerOutcome {
    /// Hermes accepted the correction.
    /// The turn can finish before consuming the correction.
    Accepted,
    /// The correction was observed in the active turn context.
    Applied,
    /// The target is inactive or cannot accept the correction.
    Rejected,
    /// The selected adapter does not expose steering.
    Unsupported,
    /// The available evidence cannot confirm acceptance.
    Unknown,
}

/// Evidence for the selected invocation, independent of its original RunResult.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[schemars(transform = report_schema)]
#[serde(deny_unknown_fields)]
pub struct SteerReport {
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
    pub outcome: SteerOutcome,
    /// Bounded diagnostic identifier without native error text.
    #[schemars(regex(pattern = r"^[a-z][a-z0-9_]{0,63}$"))]
    pub reason_code: Option<String>,
}

fn report_schema(schema: &mut schemars::Schema) {
    let required = schema
        .get_mut("required")
        .and_then(Value::as_array_mut)
        .expect("required report fields");
    required.push(json!("invocation_id"));
    required.push(json!("reason_code"));
    schema.insert("allOf".into(), serde_json::json!([{"if":{"properties":{"outcome":{"enum":["accepted", "applied"]}}},"then":{"properties":{"invocation_id":{"type":"string","minLength":1}}}}]));
}

impl<'de> Deserialize<'de> for SteerReport {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        use serde::de::Error;
        let value = Value::deserialize(deserializer)?;
        let object = value
            .as_object()
            .ok_or_else(|| D::Error::custom("invalid steering report"))?;
        let keys = [
            "agent_name",
            "runtime_id",
            "request_id",
            "invocation_id",
            "outcome",
            "reason_code",
        ];
        if object.len() != keys.len() || keys.iter().any(|key| !object.contains_key(*key)) {
            return Err(D::Error::custom("invalid steering report fields"));
        }
        let required = |key| {
            object[key]
                .as_str()
                .filter(|text| !text.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| D::Error::custom("empty steering report identifier"))
        };
        let invocation_id = match &object["invocation_id"] {
            Value::Null => None,
            Value::String(text) if !text.is_empty() => Some(text.clone()),
            _ => return Err(D::Error::custom("invalid steering invocation identifier")),
        };
        let reason_code = match &object["reason_code"] {
            Value::Null => None,
            Value::String(text) if valid_reason_code(text) => Some(text.clone()),
            _ => return Err(D::Error::custom("invalid steering reason code")),
        };
        let outcome: SteerOutcome =
            serde_json::from_value(object["outcome"].clone()).map_err(D::Error::custom)?;
        if matches!(outcome, SteerOutcome::Accepted | SteerOutcome::Applied)
            && invocation_id.is_none()
        {
            return Err(D::Error::custom(
                "steering outcome requires an invocation identifier",
            ));
        }
        Ok(Self {
            agent_name: required("agent_name")?,
            runtime_id: required("runtime_id")?,
            request_id: required("request_id")?,
            invocation_id,
            outcome,
            reason_code,
        })
    }
}

/// Steer one selected invocation while preserving its runtime and native session.
pub fn steer_runtime(
    plan: &RunPlan,
    runtime: &RuntimeHandle,
    request: &SteerRequest,
) -> Result<SteerReport> {
    steer_runtime_with_deadline(plan, runtime, request, None)
}

/// Preserve an SDK caller's absolute expiry through native request processing.
#[doc(hidden)]
pub fn steer_runtime_with_deadline(
    plan: &RunPlan,
    runtime: &RuntimeHandle,
    request: &SteerRequest,
    deadline_millis: Option<u64>,
) -> Result<SteerReport> {
    let entered_at = SystemTime::now();
    let started = Instant::now();
    if !super::valid_request_id(&request.request_id)
        || !request.timeout_seconds.is_finite()
        || !(0.0 < request.timeout_seconds && request.timeout_seconds <= 300.0)
        || runtime.agent_name != plan.agent_name
        || request
            .message
            .chars()
            .all(|c| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
        || request.message.chars().count() > 2048
    {
        return Err(FabricError::InvalidConfig {
            field: "steer".into(),
            reason: "a valid target and finite positive deadline are required".into(),
        });
    }
    let deadline_millis = Some(steering_deadline(
        entered_at,
        request.timeout_seconds,
        deadline_millis,
    )?);
    super::validate_runtime_handle(plan, runtime)?;
    let mut report = SteerReport {
        agent_name: runtime.agent_name.clone(),
        runtime_id: runtime.runtime_id.clone(),
        request_id: request.request_id.clone(),
        invocation_id: None,
        outcome: SteerOutcome::Rejected,
        reason_code: Some("target_inactive".into()),
    };
    let remaining_budget = || {
        let remaining = request.timeout_seconds - started.elapsed().as_secs_f64();
        deadline_millis.map_or(remaining, |expiry| {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default();
            remaining.min(expiry as f64 / 1000.0 - now.as_secs_f64())
        })
    };
    let remaining = remaining_budget();
    if remaining <= 0.0 {
        report.outcome = SteerOutcome::Unknown;
        report.reason_code = Some("control_timeout".into());
        return Ok(report);
    }
    if runtime.environment.provider == "openshell" {
        let command = crate::task_command::TaskCommand::Steer {
            agent: runtime.agent_name.clone(),
            runtime_id: runtime.runtime_id.clone(),
            request_id: request.request_id.clone(),
            timeout_seconds: remaining,
            message: request.message.clone(),
        };
        let response = crate::environment::command_runtime_with_deadline(
            &runtime.environment,
            &command,
            Some(remaining.ceil() as u64),
            crate::config::ResponseLimits::default(),
            deadline_millis,
        );
        return checked_provider_response(response, report);
    }
    if !plan.capabilities.steering
        || !plan
            .adapter_descriptor
            .as_ref()
            .is_some_and(|adapter| adapter.descriptor.capabilities.steering)
    {
        report.outcome = SteerOutcome::Unsupported;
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
        report.outcome = SteerOutcome::Unknown;
        report.reason_code = Some("control_timeout".into());
        return Ok(report);
    }
    let Some(target) = target else {
        return Ok(report);
    };
    if let Some(completed) = target.result {
        let _ = completed;
        report.reason_code = Some("target_completed".into());
        return Ok(report);
    }
    let remaining = remaining_budget();
    if remaining <= 0.0 {
        report.outcome = SteerOutcome::Unknown;
        report.reason_code = Some("control_timeout".into());
        return Ok(report);
    }
    let mut payload = json!({"operation":"steer", "runtime_id":runtime.runtime_id,
        "invocation_id":target.handle.invocation_id,"timeout_seconds":remaining, "message":request.message, });
    if let Some(expiry) = deadline_millis {
        payload["deadline_millis"] = json!(expiry);
    }
    match crate::check::adapter_request(
        &runtime.runtime_id,
        &payload,
        Duration::from_secs_f64(remaining),
    ) {
        Ok(value) => checked_adapter_response(value, report),
        Err(_) => {
            report.outcome = SteerOutcome::Unknown;
            report.reason_code = Some("control_unconfirmed".into());
            Ok(report)
        }
    }
}

fn steering_deadline(entered_at: SystemTime, timeout: f64, inherited: Option<u64>) -> Result<u64> {
    let expiry = entered_at
        .checked_add(Duration::from_secs_f64(timeout))
        .and_then(|deadline| deadline.duration_since(UNIX_EPOCH).ok())
        .and_then(|duration| u64::try_from(duration.as_millis()).ok())
        .ok_or_else(|| FabricError::InvalidConfig {
            field: "steer".into(),
            reason: "a representable control deadline is required".into(),
        })?;
    Ok(inherited.map_or(expiry, |deadline| deadline.min(expiry)))
}

fn checked_adapter_response(value: Value, mut report: SteerReport) -> Result<SteerReport> {
    // Adapter reports carry only outcome evidence; identity is supplied by the reservation.
    let mut full = serde_json::to_value(&report).map_err(FabricError::SerializeJson)?;
    let Some(fields) = value
        .as_object()
        .filter(|fields| fields.contains_key("outcome") && fields.contains_key("reason_code"))
    else {
        report.outcome = SteerOutcome::Unknown;
        report.reason_code = Some("control_unconfirmed".into());
        return Ok(report);
    };
    for (key, value) in fields {
        if !["outcome", "reason_code"].contains(&key.as_str()) {
            report.outcome = SteerOutcome::Unknown;
            report.reason_code = Some("control_unconfirmed".into());
            return Ok(report);
        }
        full[key] = value.clone();
    }
    checked_report(full, report)
}

fn checked_provider_response(
    response: Result<crate::task_command::TaskCommandResponse>,
    mut report: SteerReport,
) -> Result<SteerReport> {
    match response {
        Ok(value) => checked_command_response(value, report),
        Err(FabricError::EnvironmentProviderOperation { code, .. }) if code == "probe_timeout" => {
            report.outcome = SteerOutcome::Unknown;
            report.reason_code = Some("control_timeout".into());
            Ok(report)
        }
        Err(error) => Err(error),
    }
}

fn checked_command_response(
    response: crate::task_command::TaskCommandResponse,
    mut report: SteerReport,
) -> Result<SteerReport> {
    match response {
        crate::task_command::TaskCommandResponse::Returned { value } => {
            checked_report(value, report)
        }
        crate::task_command::TaskCommandResponse::Rejected { error }
            if error.effects == "none" && valid_reason_code(&error.code) =>
        {
            report.outcome = SteerOutcome::Rejected;
            report.reason_code = Some(error.code);
            Ok(report)
        }
        crate::task_command::TaskCommandResponse::Rejected { .. } => {
            report.outcome = SteerOutcome::Unknown;
            report.reason_code = Some("control_unconfirmed".into());
            Ok(report)
        }
    }
}

fn checked_report(value: Value, mut fallback: SteerReport) -> Result<SteerReport> {
    if value.get("invocation_id").is_some()
        && value.get("reason_code").is_some()
        && let Ok(report) = serde_json::from_value::<SteerReport>(value)
    {
        if report.agent_name == fallback.agent_name
            && report.runtime_id == fallback.runtime_id
            && report.request_id == fallback.request_id
            && report.invocation_id.as_ref().is_none_or(|v| !v.is_empty())
            && (fallback.invocation_id.is_none() || report.invocation_id == fallback.invocation_id)
            && (!matches!(
                report.outcome,
                SteerOutcome::Accepted | SteerOutcome::Applied
            ) || report.invocation_id.as_ref().is_some_and(|v| !v.is_empty()))
            && report.reason_code.as_deref().is_none_or(valid_reason_code)
        {
            return Ok(report);
        }
    }
    fallback.outcome = SteerOutcome::Unknown;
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
        let direct = serde_json::to_value(schemars::schema_for!(SteerReport)).unwrap();
        let registered =
            crate::schema::generate_schema(crate::schema::SchemaName::SteerReport).unwrap();
        assert_eq!(direct, registered);
    }

    #[test]
    fn public_reports_reject_invalid_wire_shapes() {
        let valid = json!({"agent_name":"a","runtime_id":"r","request_id":"q","invocation_id":null,"outcome":"rejected","reason_code":null});
        assert!(serde_json::from_value::<SteerReport>(valid.clone()).is_ok());
        for key in ["invocation_id", "reason_code"] {
            let mut invalid = valid.clone();
            invalid.as_object_mut().unwrap().remove(key);
            assert!(serde_json::from_value::<SteerReport>(invalid).is_err());
        }
        for (key, value) in [
            ("outcome", json!("accepted")),
            ("agent_name", json!("")),
            ("runtime_id", json!("")),
            ("request_id", json!("")),
            ("invocation_id", json!("")),
            ("reason_code", json!("private text")),
        ] {
            let mut invalid = valid.clone();
            invalid[key] = value;
            assert!(
                serde_json::from_value::<SteerReport>(invalid).is_err(),
                "invalid {key}"
            );
        }
    }

    #[test]
    fn provider_timeout_returns_a_typed_control_report() {
        let fallback: SteerReport = serde_json::from_value(json!({"agent_name":"a", "runtime_id":"r", "request_id":"q", "invocation_id":null, "outcome":"rejected", "reason_code":"target_inactive"})).unwrap();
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
        assert_eq!(report.outcome, SteerOutcome::Unknown);
        assert_eq!(report.reason_code.as_deref(), Some("control_timeout"));
    }

    #[test]
    fn remote_reports_require_explicit_nullable_fields() {
        let value = json!({"agent_name":"agent", "runtime_id":"runtime", "request_id":"request", "invocation_id":null, "outcome":"rejected", "reason_code":null });
        let fallback: SteerReport = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(
            checked_report(value.clone(), fallback.clone())
                .unwrap()
                .outcome,
            SteerOutcome::Rejected
        );
        for key in ["reason_code", "invocation_id"] {
            let mut missing = value.clone();
            missing.as_object_mut().unwrap().remove(key);
            assert_eq!(
                checked_report(missing, fallback.clone()).unwrap().outcome,
                SteerOutcome::Unknown
            );
        }
    }

    #[test]
    fn steering_deadline_stays_at_api_entry_and_preserves_earlier_expiry() {
        let entered_at = UNIX_EPOCH + Duration::from_secs(100);
        // A downstream dispatch at second 102 must still see the expired 101-second deadline.
        assert_eq!(steering_deadline(entered_at, 1.0, None).unwrap(), 101_000);
        assert_eq!(
            steering_deadline(entered_at, 1.0, Some(100_500)).unwrap(),
            100_500
        );
        assert_eq!(
            steering_deadline(entered_at, 1.0, Some(102_000)).unwrap(),
            101_000
        );
    }

    #[test]
    fn adapter_reply_requires_outcome_and_preserves_explicit_rejection() {
        for (reply, outcome, reason) in [
            (json!({}), SteerOutcome::Unknown, "control_unconfirmed"),
            (
                json!({"reason_code": "target_inactive"}),
                SteerOutcome::Unknown,
                "control_unconfirmed",
            ),
            (
                json!({"outcome": "rejected", "reason_code": "target_completed"}),
                SteerOutcome::Rejected,
                "target_completed",
            ),
        ] {
            let report = checked_adapter_response(
                reply,
                SteerReport {
                    agent_name: "agent".into(),
                    runtime_id: "runtime".into(),
                    request_id: "request".into(),
                    invocation_id: Some("invocation".into()),
                    outcome: SteerOutcome::Rejected,
                    reason_code: Some("target_inactive".into()),
                },
            )
            .unwrap();
            assert_eq!(report.outcome, outcome);
            assert_eq!(report.reason_code.as_deref(), Some(reason));
            assert_eq!(report.invocation_id.as_deref(), Some("invocation"));
        }
    }

    #[test]
    fn openshell_steer_rejections_preserve_definitive_evidence_and_bound_diagnostics() {
        let fallback = SteerReport {
            agent_name: "agent".into(),
            runtime_id: "runtime".into(),
            request_id: "request".into(),
            invocation_id: None,
            outcome: SteerOutcome::Rejected,
            reason_code: Some("target_inactive".into()),
        };
        for (effects, code, outcome, reason) in [
            (
                "none",
                "runtime_unavailable".to_owned(),
                SteerOutcome::Rejected,
                "runtime_unavailable",
            ),
            ("none", "a".repeat(64), SteerOutcome::Rejected, ""),
            (
                "unknown",
                "runtime_unavailable".into(),
                SteerOutcome::Unknown,
                "control_unconfirmed",
            ),
            (
                "partial",
                "runtime_unavailable".into(),
                SteerOutcome::Unknown,
                "control_unconfirmed",
            ),
            (
                "none",
                "".into(),
                SteerOutcome::Unknown,
                "control_unconfirmed",
            ),
            (
                "none",
                "a".repeat(65),
                SteerOutcome::Unknown,
                "control_unconfirmed",
            ),
            (
                "none",
                "Private native error text".into(),
                SteerOutcome::Unknown,
                "control_unconfirmed",
            ),
            (
                "none",
                "1invalid".into(),
                SteerOutcome::Unknown,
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
