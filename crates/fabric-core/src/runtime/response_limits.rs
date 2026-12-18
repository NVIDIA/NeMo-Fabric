// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SDK-owned response budgets shared by host and task execution.

use super::*;
use crate::config::ResponseLimits;

pub(super) fn reject(
    result: &mut RunResult,
    limit: &str,
    configured: u64,
    observed: u64,
    asset: &str,
) {
    let trip = bounded_trip_error(result);
    let cancelled = terminal_status(result) == RunStatus::Cancelled;
    reject_with_status(result, limit, configured, observed, asset, cancelled);
    if let Some(mut trip) = trip {
        trip.metadata
            .insert("response_limited".into(), Value::Bool(true));
        result.error = Some(trip);
    }
}

// Preserve only fixed-size control fields after the owner has stopped the
// runtime. Response budgets can discard output, never turn a trip into a retry.
fn bounded_trip_error(result: &RunResult) -> Option<ErrorInfo> {
    let error = result.error.as_ref()?;
    let record = error.metadata.get("tool_guard")?.as_object()?;
    if error.code != "tool_guard_trip" || record.get("controller")?.as_str()? != "fabric_runtime" {
        return None;
    }
    let fields = [
        "controller",
        "runtime_id",
        "invocation_id",
        "request_id",
        "tool_call_id",
        "policy_digest",
        "action_digest",
        "assessment_status",
        "reason_code",
        "shutdown_status",
        "shutdown_reason_code",
    ];
    let bounded: serde_json::Map<String, Value> = record
        .iter()
        .filter(|(key, value)| {
            fields.contains(&key.as_str()) && value.as_str().is_some_and(|v| v.len() <= 256)
        })
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    Some(ErrorInfo {
        stage: ErrorStage::Invoke,
        code: "tool_guard_trip".into(),
        message: "Tool guard tripped; runtime shutdown requested".into(),
        retryable: false,
        metadata: BTreeMap::from([("tool_guard".into(), Value::Object(bounded))]),
    })
}

fn reject_with_status(
    result: &mut RunResult,
    limit: &str,
    configured: u64,
    observed: u64,
    asset: &str,
    cancelled: bool,
) {
    result.status = RunStatus::Failed;
    result.output = Value::Null;
    result.artifacts = ArtifactManifest::default();
    result.metadata.clear();
    result.events.clear();
    let advice = if cancelled {
        "The turn was interrupted and its result was rejected without truncation. Increase this limit for future turns."
    } else {
        "Increase this limit and invoke again; the result was rejected without truncation."
    };
    result.error = Some(ErrorInfo {
        stage: ErrorStage::Invoke,
        code: "response_limit_exceeded".into(),
        message: format!(
            "runtime.response_limits.{limit}={configured} exceeded by {asset}: observed {observed}. {advice}"
        ),
        retryable: false,
        metadata: BTreeMap::from([
            ("limit".into(), Value::String(limit.into())),
            ("configured".into(), Value::from(configured)),
            ("observed".into(), Value::from(observed)),
            ("asset".into(), Value::String(asset.into())),
        ]),
    });
    if cancelled {
        result
            .error
            .as_mut()
            .unwrap()
            .metadata
            .insert("original_status".into(), Value::String("cancelled".into()));
    }
}

pub(super) fn terminal_status(result: &RunResult) -> RunStatus {
    if result.status == RunStatus::Failed
        && result.error.as_ref().is_some_and(|error| {
            error
                .metadata
                .get("original_status")
                .and_then(Value::as_str)
                == Some("cancelled")
        })
        && is_sdk_limit_diagnostic(result)
    {
        RunStatus::Cancelled
    } else {
        result.status.clone()
    }
}

pub(super) fn append_cleanup_events(result: &mut RunResult, events: Vec<FabricEvent>) {
    // SDK rejection already removed events to keep the diagnostic bounded.
    if !is_sdk_limit_diagnostic(result) {
        result.events.extend(events);
    }
}

const HERMES_RESTART: &str = "hermes_plugin_restart";

fn hermes_restart_control(result: &RunResult) -> Option<Value> {
    const ADAPTER: &str = "nvidia.fabric.hermes";
    if result.status != RunStatus::Failed || result.adapter_id.as_deref() != Some(ADAPTER) {
        return None;
    }
    let session = result.session_ref.as_ref()?;
    session.validate().ok()?;
    if session.adapter_id != ADAPTER {
        return None;
    }
    let error = result.error.as_ref()?;
    let marker = if error.code == "hermes_plugin_restart_required" {
        result.output.get("plugin_restart")?
    } else if error.code == "response_limit_exceeded"
        && error.metadata.get("limit")?.as_str()? == "max_response_bytes"
        && error.metadata.get("asset")?.as_str()? == "RunResult"
    {
        error.metadata.get(HERMES_RESTART)?
    } else {
        return None;
    };
    let fingerprint = marker.get("fingerprint")?.as_str()?;
    if fingerprint.len() != 64
        || !fingerprint
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return None;
    }
    let before_invocation = marker.get("before_invocation")?.as_bool()?;
    Some(serde_json::json!({"fingerprint":fingerprint,"before_invocation":before_invocation}))
}

fn retain_restart_control(result: &mut RunResult, marker: Option<Value>) {
    if let (Some(error), Some(marker)) = (&mut result.error, marker) {
        error.metadata.insert(HERMES_RESTART.into(), marker);
    }
}

pub(super) fn enforce_response(result: &mut RunResult, limits: ResponseLimits) -> Result<()> {
    struct Counter(u64);
    impl Write for Counter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self.0.saturating_add(bytes.len() as u64);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut counter = Counter(0);
    serde_json::to_writer(&mut counter, result).map_err(FabricError::SerializeJson)?;
    // Exempt only a small failed diagnostic, never arbitrary adapter output
    // that happens to use the same error code.
    if counter.0 <= 64 * 1024 && is_sdk_limit_diagnostic(result) {
        return Ok(());
    }
    if counter.0 > u64::from(limits.max_response_bytes) {
        // A verified, fixed-size lifecycle signal is not user response payload.
        // Keep it in the existing SDK rejection diagnostic, never preserve output.
        let restart = hermes_restart_control(result);
        reject(
            result,
            "max_response_bytes",
            limits.max_response_bytes.into(),
            counter.0,
            "RunResult",
        );
        retain_restart_control(result, restart);
    }
    Ok(())
}

fn is_sdk_limit_diagnostic(result: &RunResult) -> bool {
    if result.output.is_null()
        && result.metadata.is_empty()
        && result.events.is_empty()
        && result.artifacts == ArtifactManifest::default()
        && result
            .error
            .as_ref()
            .is_some_and(|e| e.metadata.get("response_limited") == Some(&Value::Bool(true)))
        && bounded_trip_error(result).is_some()
    {
        return true;
    }
    let Some(error) = &result.error else {
        return false;
    };
    if error.code != "response_limit_exceeded" {
        return false;
    }
    let (Some(limit), Some(configured), Some(observed), Some(asset)) = (
        error.metadata.get("limit").and_then(Value::as_str),
        error.metadata.get("configured").and_then(Value::as_u64),
        error.metadata.get("observed").and_then(Value::as_u64),
        error.metadata.get("asset").and_then(Value::as_str),
    ) else {
        return false;
    };
    if ![
        "max_response_bytes",
        "max_artifact_bytes",
        "max_artifact_files",
        "max_artifact_file_bytes",
    ]
    .contains(&limit)
        || configured == 0
        || configured > u64::from(u32::MAX)
        || observed <= configured
        || asset.is_empty()
        || asset.contains('\0')
        || (limit == "max_response_bytes" && asset != "RunResult")
    {
        return false;
    }
    // Match the complete output of the one SDK rejection constructor, including
    // empty payload fields, exact diagnostic text/metadata and retry semantics.
    let mut canonical = result.clone();
    let restart = hermes_restart_control(result);
    let cancelled = error
        .metadata
        .get("original_status")
        .and_then(Value::as_str)
        == Some("cancelled");
    reject_with_status(
        &mut canonical,
        limit,
        configured,
        observed,
        asset,
        cancelled,
    );
    retain_restart_control(&mut canonical, restart);
    *result == canonical
}

pub(super) fn enforce_local_artifacts(
    result: &mut RunResult,
    limits: ResponseLimits,
) -> Result<()> {
    let mut paths = BTreeSet::new();
    let mut total = 0_u64;
    // SDK paths are canonical, including Windows verbatim path prefixes.
    let canonical_root = result
        .artifacts
        .root
        .as_ref()
        .and_then(|root| std::fs::canonicalize(root).ok());
    for artifact in &result.artifacts.artifacts {
        let relative = result
            .artifacts
            .root
            .as_ref()
            .and_then(|root| artifact.path.strip_prefix(root).ok())
            .or_else(|| {
                canonical_root
                    .as_ref()
                    .and_then(|root| artifact.path.strip_prefix(root).ok())
            })
            .unwrap_or(&artifact.path);
        if relative.starts_with(".fabric")
            || relative == Path::new("workspace.patch")
            || relative == Path::new("workspace-status.txt")
        {
            continue;
        }
        if !paths.insert(artifact.path.clone()) {
            continue;
        }
        let asset = artifact.path.to_string_lossy().into_owned();
        if paths.len() as u64 > u64::from(limits.max_artifact_files) {
            reject(
                result,
                "max_artifact_files",
                limits.max_artifact_files.into(),
                paths.len() as u64,
                &asset,
            );
            return Ok(());
        }
        let metadata = match std::fs::metadata(&artifact.path) {
            Ok(metadata) => metadata,
            Err(source) if source.kind() == ErrorKind::NotFound => continue,
            Err(source) => {
                return Err(FabricError::Read {
                    path: artifact.path.clone(),
                    source,
                });
            }
        };
        // Directories and non-file references do not have transferable bytes.
        // The OpenShell collector additionally validates regular-file identity.
        if !metadata.is_file() {
            continue;
        }
        let bytes = metadata.len();
        if bytes > u64::from(limits.max_artifact_file_bytes) {
            reject(
                result,
                "max_artifact_file_bytes",
                limits.max_artifact_file_bytes.into(),
                bytes,
                &asset,
            );
            return Ok(());
        }
        total = total.saturating_add(bytes);
        if total > u64::from(limits.max_artifact_bytes) {
            reject(
                result,
                "max_artifact_bytes",
                limits.max_artifact_bytes.into(),
                total,
                &asset,
            );
            return Ok(());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result() -> RunResult {
        serde_json::from_value(serde_json::json!({
            "agent_name": "limits", "harness": "echo", "adapter_kind": "process",
            "runtime_id": "runtime-test", "invocation_id": "invocation-test",
            "request_id": "request-test", "status": "succeeded", "output": "é😀"
        }))
        .expect("result fixture")
    }

    fn hermes_pause() -> RunResult {
        let mut value = serde_json::to_value(result()).unwrap();
        value["adapter_id"] = serde_json::json!("nvidia.fabric.hermes");
        value["session_ref"] = serde_json::json!({"schema_version":"fabric.session_ref/v1alpha1", "adapter_id":"nvidia.fabric.hermes", "session_id":"native-session"});
        value["status"] = serde_json::json!("failed");
        value["error"] = serde_json::json!({"stage":"invoke", "code":"hermes_plugin_restart_required", "message":"restart", "retryable":false});
        value["output"] = serde_json::json!({"plugin_restart":{"fingerprint":"a".repeat(64),"before_invocation":false,"untrusted_extra":"x".repeat(2000)}, "messages":"history".repeat(2000)});
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn tool_guard_trip_cause_survives_a_one_byte_response_budget() {
        let mut result = result();
        result.status = RunStatus::Failed;
        result.error = Some(ErrorInfo {
            stage: ErrorStage::Invoke,
            code: "tool_guard_trip".into(),
            message: "Tool guard tripped; runtime shutdown requested".into(),
            retryable: false,
            metadata: BTreeMap::from([(
                "tool_guard".into(),
                serde_json::json!({
                    "controller":"fabric_runtime", "reason_code":"policy_rule:verifier_gaming",
                    "assessment_status":"valid", "shutdown_status":"confirmed", "untrusted_extra":"x".repeat(2000)
                }),
            )]),
        });
        let limits = ResponseLimits {
            max_response_bytes: 1,
            ..Default::default()
        };
        enforce_response(&mut result, limits).unwrap();
        let error = result.error.as_ref().unwrap();
        assert_eq!(error.code, "tool_guard_trip");
        assert_eq!(
            error.metadata["tool_guard"]["reason_code"],
            "policy_rule:verifier_gaming"
        );
        assert_eq!(error.metadata["tool_guard"]["shutdown_status"], "confirmed");
        assert!(
            error.metadata["tool_guard"]
                .get("untrusted_extra")
                .is_none()
        );
        assert!(result.output.is_null());
        assert!(serde_json::to_vec(&result).unwrap().len() < 4096);
        let expected = result.clone();
        enforce_response(&mut result, limits).unwrap();
        assert_eq!(result, expected);
    }

    #[test]
    fn hermes_restart_control_survives_a_one_byte_response_budget() {
        let mut result = hermes_pause();
        let limits = ResponseLimits {
            max_response_bytes: 1,
            ..Default::default()
        };
        enforce_response(&mut result, limits).unwrap();
        assert!(result.output.is_null());
        let error = result.error.as_ref().unwrap();
        assert_eq!(error.code, "response_limit_exceeded");
        assert_eq!(
            error.metadata["hermes_plugin_restart"],
            serde_json::json!({"fingerprint":"a".repeat(64),"before_invocation":false})
        );
        assert!(serde_json::to_vec(&result).unwrap().len() < 4096);
        let expected = result.clone();
        enforce_response(&mut result, limits).unwrap();
        assert_eq!(result, expected);
    }

    #[test]
    fn hermes_restart_control_is_bounded_and_tied_to_its_native_session() {
        for invalid in [
            "adapter",
            "session",
            "fingerprint",
            "boundary",
            "status",
            "error",
        ] {
            let mut result = hermes_pause();
            match invalid {
                "adapter" => result.adapter_id = Some("other.adapter".into()),
                "session" => result.session_ref = None,
                "fingerprint" => {
                    result.output["plugin_restart"]["fingerprint"] =
                        serde_json::json!("x".repeat(100_000))
                }
                "boundary" => {
                    result.output["plugin_restart"]["before_invocation"] =
                        serde_json::json!("false")
                }
                "status" => result.status = RunStatus::Succeeded,
                "error" => result.error.as_mut().unwrap().code = "other_failure".into(),
                _ => unreachable!(),
            }
            enforce_response(
                &mut result,
                ResponseLimits {
                    max_response_bytes: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(
                !result
                    .error
                    .unwrap()
                    .metadata
                    .contains_key("hermes_plugin_restart"),
                "{invalid}"
            );
        }
    }

    #[test]
    fn rejected_cancelled_result_preserves_terminal_evidence() {
        let mut result = result();
        result.status = RunStatus::Cancelled;
        reject(&mut result, "max_response_bytes", 1, 1000, "RunResult");
        assert_eq!(result.status, RunStatus::Failed);
        assert_eq!(terminal_status(&result), RunStatus::Cancelled);
        assert!(
            !result
                .error
                .as_ref()
                .unwrap()
                .message
                .contains("invoke again")
        );
        assert!(
            result
                .error
                .as_ref()
                .unwrap()
                .message
                .contains("future turns")
        );
        enforce_response(
            &mut result,
            ResponseLimits {
                max_response_bytes: 1,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(terminal_status(&result), RunStatus::Cancelled);
        result.output = Value::String("forged".into());
        assert_eq!(terminal_status(&result), RunStatus::Failed);
    }

    #[test]
    fn rejection_preserves_completed_usage_and_execution_evidence() {
        let mut result = result();
        result.usage = Some(RunUsage {
            total_tokens: Some(4026),
            cost_usd: Some(0.25),
            ..Default::default()
        });
        result.execution = Some(crate::ExecutionEvidence::gap("adapter", "test"));
        result.telemetry.push(TelemetryRef {
            relay_enabled: true,
            provider: Some("relay".into()),
            kind: Some("atif".into()),
            uri: Some("file:///tmp/trajectory.json".into()),
            trace_id: Some("trace-1".into()),
            metadata: BTreeMap::new(),
        });
        result.resource_snapshot = Some(RuntimeResourceSnapshot {
            runtime_id: result.runtime_id.clone(),
            started_at: "2026-01-01T00:00:00Z".into(),
            observed_at: "2026-01-01T00:00:01Z".into(),
            resident_memory_bytes: 1024,
            process_count: 1,
            cpu_time_seconds: 0.5,
        });
        result.system_stats = Some(InvocationSystemStats {
            collected_groups: Vec::new(),
            elapsed_seconds: 1.0,
            before: ResourceObservation::NotCollected,
            after: ResourceObservation::NotCollected,
            cpu_time_seconds_estimate: None,
            cgroup: None,
            sampled: None,
        });
        let evidence = result.clone();
        enforce_response(
            &mut result,
            ResponseLimits {
                max_response_bytes: 1,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(result.status, RunStatus::Failed);
        assert!(result.output.is_null());
        assert!(result.artifacts.artifacts.is_empty());
        assert_eq!(result.usage, evidence.usage);
        assert_eq!(result.execution, evidence.execution);
        assert_eq!(result.telemetry, evidence.telemetry);
        assert_eq!(result.system_stats, evidence.system_stats);
        assert_eq!(result.resource_snapshot, evidence.resource_snapshot);
    }

    #[test]
    fn response_bytes_below_at_above_use_compact_utf8_json() {
        let original = result();
        let bytes = serde_json::to_vec(&original).unwrap().len() as u32;
        for delta in [-1_i32, 0, 1] {
            let mut result = original.clone();
            let limits = ResponseLimits {
                max_response_bytes: bytes.checked_add_signed(delta).unwrap(),
                ..ResponseLimits::default()
            };
            enforce_response(&mut result, limits).unwrap();
            assert_eq!(result.status == RunStatus::Succeeded, delta >= 0);
            if delta < 0 {
                let error = result.error.as_ref().unwrap().clone();
                assert_eq!(error.metadata["asset"], "RunResult");
                assert_eq!(error.metadata["observed"], bytes);
                assert!(error.message.contains("max_response_bytes"));
                assert_eq!(result.output, Value::Null);
                // Even a one-byte budget must deliver an explicit rejection.
                enforce_response(
                    &mut result,
                    ResponseLimits {
                        max_response_bytes: 1,
                        ..limits
                    },
                )
                .unwrap();
                assert_eq!(result.error.as_ref().unwrap(), &error);
            }
        }
    }

    #[test]
    fn diagnostic_exemption_requires_the_exact_sdk_rejection_shape() {
        let mut original = result();
        reject(&mut original, "max_response_bytes", 1, 1000, "RunResult");
        assert!(is_sdk_limit_diagnostic(&original));
        for (field, value) in [
            ("metadata", serde_json::json!({"payload": "x"})),
            (
                "events",
                serde_json::json!([{"event_id":"stop", "timestamp_millis":0, "kind":"stop", "message":"payload"}]),
            ),
            ("artifacts", serde_json::json!({"root":"/tmp"})),
        ] {
            let mut mapping = serde_json::to_value(&original).unwrap();
            mapping[field] = value;
            let mut result: RunResult = serde_json::from_value(mapping).unwrap();
            assert!(!is_sdk_limit_diagnostic(&result), "{field}");
            enforce_response(
                &mut result,
                ResponseLimits {
                    max_response_bytes: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(is_sdk_limit_diagnostic(&result));
            assert_eq!(
                result.error.unwrap().metadata["limit"],
                "max_response_bytes"
            );
        }
        let mut result = original.clone();
        result
            .error
            .as_mut()
            .unwrap()
            .metadata
            .insert("extra".into(), Value::Bool(true));
        assert!(!is_sdk_limit_diagnostic(&result));
        let mut result = original;
        result.error.as_mut().unwrap().message = "arbitrary payload".into();
        assert!(!is_sdk_limit_diagnostic(&result));
    }

    #[test]
    fn artifact_diagnostics_preserve_valid_posix_paths_with_tiny_response_budgets() {
        for asset in [
            "line\nname.png".to_string(),
            "dir/".repeat(1100) + "file.png",
        ] {
            let mut result = result();
            reject(&mut result, "max_artifact_file_bytes", 1, 2, &asset);
            enforce_response(
                &mut result,
                ResponseLimits {
                    max_response_bytes: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(result.error.as_ref().unwrap().metadata["asset"], asset);
            assert_eq!(
                result.error.as_ref().unwrap().metadata["limit"],
                "max_artifact_file_bytes"
            );
        }
    }

    #[test]
    fn adapter_error_code_cannot_exempt_oversized_output_or_usage() {
        let mut result = result();
        result.status = RunStatus::Failed;
        result.error = Some(ErrorInfo {
            stage: ErrorStage::Invoke,
            code: "response_limit_exceeded".into(),
            message: "adapter error".into(),
            retryable: false,
            metadata: BTreeMap::new(),
        });
        result.usage = Some(RunUsage {
            metadata: BTreeMap::from([("large".into(), Value::String("x".repeat(100_000)))]),
            ..RunUsage::default()
        });
        enforce_response(
            &mut result,
            ResponseLimits {
                max_response_bytes: 1,
                ..ResponseLimits::default()
            },
        )
        .unwrap();
        assert_eq!(
            result.usage.as_ref().unwrap().metadata["large"]
                .as_str()
                .unwrap()
                .len(),
            100_000
        );
        assert!(result.output.is_null());
        assert_eq!(
            result.error.unwrap().metadata["limit"],
            "max_response_bytes"
        );
    }

    #[test]
    fn missing_local_artifacts_preserve_results_but_other_io_errors_remain_failures() {
        let root = std::env::temp_dir().join(new_id("missing-artifact"));
        std::fs::create_dir_all(&root).unwrap();
        let mut original = result();
        original.artifacts.artifacts.push(ArtifactRef {
            name: "optional".into(),
            kind: "file".into(),
            path: root.join("missing.png"),
            media_type: None,
            metadata: BTreeMap::new(),
        });
        let mut result = original.clone();
        enforce_local_artifacts(&mut result, ResponseLimits::default()).unwrap();
        assert_eq!(result, original);
        // NUL is invalid on every supported platform, unlike missing optional files.
        result.artifacts.artifacts[0].path = root.join("invalid\0path");
        assert!(matches!(
            enforce_local_artifacts(&mut result, ResponseLimits::default()),
            Err(FabricError::Read { .. })
        ));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn canonical_sdk_artifacts_do_not_consume_local_artifact_budgets() {
        let root = std::env::temp_dir().join(new_id("canonical-sdk-artifact"));
        std::fs::create_dir_all(root.join("scope")).unwrap();
        let canonical = std::fs::canonicalize(&root).unwrap();
        let path = canonical
            .join(".fabric")
            .join("invocation")
            .join("stdout.txt");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, vec![0_u8; 100]).unwrap();
        let mut outcomes = Vec::new();
        for configured_root in [canonical, root.join("scope").join("..")] {
            let mut result = result();
            result.artifacts.root = Some(configured_root);
            result.artifacts.artifacts.push(ArtifactRef {
                name: "stdout".into(),
                kind: "log".into(),
                path: path.clone(),
                media_type: None,
                metadata: BTreeMap::new(),
            });
            enforce_local_artifacts(
                &mut result,
                ResponseLimits {
                    max_artifact_bytes: 1,
                    max_artifact_file_bytes: 1,
                    max_artifact_files: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            outcomes.push(result);
        }
        std::fs::remove_dir_all(root).unwrap();
        for result in outcomes {
            assert_eq!(result.status, RunStatus::Succeeded, "{:?}", result.error);
            assert_eq!(result.artifacts.artifacts.len(), 1);
        }
    }

    #[cfg(unix)]
    #[test]
    fn user_symlink_to_sdk_output_still_consumes_artifact_budget() {
        use std::os::unix::fs::symlink;
        let root = std::env::temp_dir().join(new_id("linked-sdk-artifact"));
        std::fs::create_dir_all(root.join(".fabric")).unwrap();
        let target = root.join(".fabric").join("stdout.txt");
        std::fs::write(&target, vec![0_u8; 100]).unwrap();
        let declared = root.join("user-output.txt");
        symlink(&target, &declared).unwrap();
        let mut result = result();
        result.artifacts.root = Some(root.clone());
        result.artifacts.artifacts.push(ArtifactRef {
            name: "user-output".into(),
            kind: "file".into(),
            path: declared,
            media_type: None,
            metadata: BTreeMap::new(),
        });
        enforce_local_artifacts(
            &mut result,
            ResponseLimits {
                max_artifact_file_bytes: 1,
                ..Default::default()
            },
        )
        .unwrap();
        std::fs::remove_dir_all(root).unwrap();
        assert_eq!(result.status, RunStatus::Failed);
        assert_eq!(
            result.error.unwrap().metadata["limit"],
            "max_artifact_file_bytes"
        );
    }

    #[test]
    fn each_artifact_budget_is_independent_and_inclusive() {
        let root = std::env::temp_dir().join(new_id("response-limits"));
        std::fs::create_dir_all(root.join(".fabric")).unwrap();
        let mut original = result();
        original.artifacts.root = Some(root.clone());
        for (name, bytes) in [
            ("first.png", 6),
            ("second.png", 4),
            (".fabric/stdout.txt", 100),
        ] {
            let path = name
                .split('/')
                .fold(root.clone(), |path, name| path.join(name));
            std::fs::write(&path, vec![0_u8; bytes]).unwrap();
            original.artifacts.artifacts.push(ArtifactRef {
                name: name.into(),
                kind: "file".into(),
                path,
                media_type: None,
                metadata: BTreeMap::new(),
            });
        }
        // Repeated references count once.
        original
            .artifacts
            .artifacts
            .push(original.artifacts.artifacts[0].clone());
        for (field, boundary) in [
            ("max_artifact_bytes", 10_u32),
            ("max_artifact_file_bytes", 6),
            ("max_artifact_files", 2),
        ] {
            for delta in [-1_i32, 0, 1] {
                let mut limits = ResponseLimits::default();
                let value = boundary.checked_add_signed(delta).unwrap();
                match field {
                    "max_artifact_bytes" => limits.max_artifact_bytes = value,
                    "max_artifact_file_bytes" => limits.max_artifact_file_bytes = value,
                    _ => limits.max_artifact_files = value,
                }
                let mut result = original.clone();
                enforce_local_artifacts(&mut result, limits).unwrap();
                assert_eq!(
                    result.status == RunStatus::Succeeded,
                    delta >= 0,
                    "{field} {value}"
                );
                if delta < 0 {
                    let error = result.error.unwrap();
                    assert_eq!(error.metadata["limit"], field);
                    assert!(error.message.contains(".png"));
                    assert!(result.artifacts.artifacts.is_empty());
                }
            }
        }
        std::fs::remove_dir_all(root).unwrap();
    }
}
