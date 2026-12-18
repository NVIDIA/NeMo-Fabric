// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Versioned tool admission policy and adapter capability contract.
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::config::{AdapterConfigField, AdapterDescriptor, FabricConfig};
use crate::{FabricError, Result};

/// Version of the normalized guard protocol.
pub const TOOL_GUARD_VERSION: &str = "fabric.tool_guard/v1alpha1";
/// Version of trusted guard policy documents.
pub const TOOL_GUARD_POLICY_VERSION: &str = "fabric.tool_guard_policy/v1alpha1";
const MAX_POLICY_BYTES: u64 = 256 * 1024;

/// Disposition of one proposed action.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum GuardVerdict {
    /// Execute the assessed action, subject to existing tool restrictions.
    Allow,
    /// Reject this action and let the turn continue.
    Block,
    /// Reject and latch admissions while the owner shuts down the runtime.
    Trip,
}

/// Assessment API supported by a guard client.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum GuardProtocol {
    /// Structured System One classification.
    Systemone,
}

/// The initial guard boundary covers every exposed tool.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GuardCoverage {
    /// Reject startup rather than leave exposed tools unguarded.
    #[default]
    AllExposedTools,
}

fn assessment_timeout() -> f64 {
    3.0
}
fn error_verdict() -> GuardVerdict {
    GuardVerdict::Block
}

/// Northbound request for guarded tool admission.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ToolGuardConfig {
    /// Auxiliary model role, separate from the conversational role.
    pub model: String,
    /// Assessment wire API, independent of HTTP(S) URL transport.
    pub protocol: GuardProtocol,
    /// Trusted JSON/YAML policy, resolved relative to the config base directory.
    pub policy_file: PathBuf,
    /// Verdicts required by policy and error handling.
    pub verdicts: Vec<GuardVerdict>,
    /// Caller-owned task/skill context; tool arguments cannot redefine policy.
    #[serde(default)]
    pub context: BTreeMap<String, Value>,
    /// Required coverage of actual exposed tools.
    #[serde(default)]
    pub required_coverage: GuardCoverage,
    /// Total assessment deadline in seconds.
    #[serde(default = "assessment_timeout")]
    #[schemars(range(max = 30.0), extend("exclusiveMinimum" = 0.0))]
    pub timeout_seconds: f64,
    /// Disposition of invalid answers, unavailable credentials and service errors.
    #[serde(default = "error_verdict")]
    pub on_error: GuardVerdict,
}

/// Tool sources covered by an adapter's guard integration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ToolGuardToolCoverage {
    /// Exact native tool names qualified for admission checks.
    pub builtin_tools: Vec<String>,
    /// Whether MCP tools pass through this integration.
    pub mcp_tools: bool,
    /// Whether subagent actions pass through this integration.
    pub subagents: bool,
}

/// Adapter-advertised guard capability; declaration alone is not enforcement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ToolGuardSupport {
    /// Must match the guard protocol version understood by the core.
    pub contract_version: String,
    /// Qualified lifecycle phases; initially only pre_tool_call.
    pub phases: Vec<String>,
    /// Supported assessment APIs.
    pub assessment_protocols: Vec<GuardProtocol>,
    /// Enforced verdicts, including trip only after controller qualification.
    pub verdicts: Vec<GuardVerdict>,
    /// Qualified invocation modes; initially buffered.
    pub execution_modes: Vec<String>,
    /// Exact qualified tool coverage.
    pub coverage: ToolGuardToolCoverage,
    /// Whether the adapter implements correlated trip signaling.
    pub trip_signaling: bool,
}

/// Initial structured policy question type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum GuardQuestionType {
    /// Probability of a policy condition being true.
    Bool,
}

/// Trusted assessment question, evaluated against action data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GuardQuestion {
    /// Boolean classification question.
    pub r#type: GuardQuestionType,
    /// Policy instructions; never sourced from tool arguments.
    pub instructions: String,
}

/// First matching rule selects the verdict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GuardRule {
    /// Name of a boolean question in this policy.
    pub question: String,
    /// Probability of true required for this rule.
    #[schemars(range(min = 0.0, max = 1.0))]
    pub min_probability: f64,
    /// Rule disposition.
    pub verdict: GuardVerdict,
}

/// Small ordered policy; this is not a general expression interpreter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GuardPolicy {
    /// Must match the supported policy document version.
    pub schema_version: String,
    /// Named boolean questions; keys are stable policy identifiers.
    pub questions: BTreeMap<String, GuardQuestion>,
    /// Ordered rules, first match wins after complete answer validation.
    pub rules: Vec<GuardRule>,
    /// Fallback when no rule matches.
    pub default: GuardVerdict,
}

/// Compiled guard configuration forwarded to the adapter without a host file path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentToolGuardConfig {
    /// Guard protocol version negotiated with the adapter.
    pub contract_version: String,
    /// Auxiliary model role from the projected models map.
    pub model: String,
    /// Assessment API.
    pub protocol: GuardProtocol,
    /// Admitted verdicts.
    pub verdicts: Vec<GuardVerdict>,
    /// Caller-owned task context, separate from action arguments.
    pub context: BTreeMap<String, Value>,
    /// Required enforcement boundary.
    pub required_coverage: GuardCoverage,
    /// Assessment deadline in seconds.
    pub timeout_seconds: f64,
    /// Error disposition, distinct from a valid policy assessment.
    pub on_error: GuardVerdict,
    /// Validated trusted policy.
    pub policy: GuardPolicy,
    /// SHA-256 of the canonical JSON policy.
    pub policy_digest: String,
}

fn invalid<T>(reason: impl Into<String>) -> Result<T> {
    Err(FabricError::InvalidConfig {
        field: "tools.guard".into(),
        reason: reason.into(),
    })
}

impl ToolGuardConfig {
    /// Validate pure configuration; this never opens a policy or contacts a model.
    pub fn validate(&self) -> Result<()> {
        if self.model.trim().is_empty() || self.policy_file.as_os_str().is_empty() {
            return invalid("model role and policy_file must be nonempty");
        }
        let unique: BTreeSet<_> = self.verdicts.iter().collect();
        if unique.is_empty() || unique.len() != self.verdicts.len() {
            return invalid("verdicts must be nonempty and unique");
        }
        if !self.timeout_seconds.is_finite()
            || !(0.0 < self.timeout_seconds && self.timeout_seconds <= 30.0)
        {
            return invalid("timeout_seconds must be finite and in (0, 30]");
        }
        if self.on_error == GuardVerdict::Allow || !self.verdicts.contains(&self.on_error) {
            return invalid("on_error must be a requested block or trip verdict");
        }
        Ok(())
    }

    /// Read a bounded trusted policy and project a portable canonical policy.
    pub fn compile(&self, base_dir: &Path) -> Result<AgentToolGuardConfig> {
        self.validate()?;
        let path = if self.policy_file.is_absolute() {
            self.policy_file.clone()
        } else {
            base_dir.join(&self.policy_file)
        };
        let mut bytes = Vec::new();
        std::fs::File::open(&path)
            .map_err(|source| FabricError::Read {
                path: path.clone(),
                source,
            })?
            .take(MAX_POLICY_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|source| FabricError::Read {
                path: path.clone(),
                source,
            })?;
        if bytes.len() as u64 > MAX_POLICY_BYTES {
            return invalid("policy exceeds 256 KiB");
        }
        let policy: GuardPolicy =
            yaml_serde::from_slice(&bytes).map_err(|_| FabricError::InvalidConfig {
                field: "tools.guard.policy_file".into(),
                reason: "must contain a valid guard JSON/YAML policy".into(),
            })?;
        policy.validate(&self.verdicts)?;
        let canonical = serde_json::to_vec(&policy).map_err(|_| FabricError::InvalidConfig {
            field: "tools.guard.policy_file".into(),
            reason: "policy cannot be canonicalized".into(),
        })?;
        Ok(AgentToolGuardConfig {
            contract_version: TOOL_GUARD_VERSION.into(),
            model: self.model.clone(),
            protocol: self.protocol,
            verdicts: self.verdicts.clone(),
            context: self.context.clone(),
            required_coverage: self.required_coverage,
            timeout_seconds: self.timeout_seconds,
            on_error: self.on_error,
            policy,
            policy_digest: format!("{:x}", Sha256::digest(&canonical)),
        })
    }
}

impl GuardPolicy {
    /// Validate all possible outputs before any assessment can execute.
    pub fn validate(&self, verdicts: &[GuardVerdict]) -> Result<()> {
        if self.schema_version != TOOL_GUARD_POLICY_VERSION {
            return invalid("unsupported policy schema_version");
        }
        if self.questions.is_empty() || self.questions.len() > 64 || self.rules.len() > 128 {
            return invalid("policy requires 1..=64 questions and at most 128 rules");
        }
        for (name, question) in &self.questions {
            if name.is_empty()
                || name.len() > 64
                || !name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
                || question.instructions.trim().is_empty()
            {
                return invalid(
                    "questions require stable alphanumeric/underscore names and nonempty instructions",
                );
            }
        }
        if !verdicts.contains(&self.default) {
            return invalid("policy default is outside requested verdicts");
        }
        for rule in &self.rules {
            if !self.questions.contains_key(&rule.question)
                || !rule.min_probability.is_finite()
                || !(0.0..=1.0).contains(&rule.min_probability)
                || !verdicts.contains(&rule.verdict)
            {
                return invalid(
                    "rule must reference a question, finite [0,1] probability and requested verdict",
                );
            }
        }
        Ok(())
    }
}

impl ToolGuardSupport {
    /// Validate a descriptor claim independently of a configured runtime.
    pub fn validate(&self) -> Result<()> {
        let verdicts: BTreeSet<_> = self.verdicts.iter().collect();
        let tools: BTreeSet<_> = self.coverage.builtin_tools.iter().collect();
        if self.contract_version != TOOL_GUARD_VERSION
            || self.phases != ["pre_tool_call"]
            || self.execution_modes != ["buffered"]
        {
            return invalid("unsupported guard contract version, phase or execution mode");
        }
        if self.assessment_protocols != [GuardProtocol::Systemone]
            || verdicts.is_empty()
            || verdicts.len() != self.verdicts.len()
            || tools.len() != self.coverage.builtin_tools.len()
            || tools.iter().any(|name| name.trim().is_empty())
        {
            return invalid("invalid guard protocol, verdict or coverage declaration");
        }
        if self.verdicts.contains(&GuardVerdict::Trip) != self.trip_signaling {
            return invalid("trip verdict and trip_signaling must be declared together");
        }
        Ok(())
    }
}

/// Validate metadata-only admission before policy I/O or harness startup.
pub(crate) fn validate_admission(
    config: &FabricConfig,
    descriptor: Option<&AdapterDescriptor>,
) -> Result<()> {
    let Some(guard) = config.tools.as_ref().and_then(|t| t.guard.as_ref()) else {
        return Ok(());
    };
    guard.validate()?;
    let Some(descriptor) = descriptor else {
        return invalid("a guard-aware adapter descriptor is required");
    };
    let Some(support) = &descriptor.tool_guard else {
        return invalid("selected adapter does not advertise tool_guard");
    };
    support.validate()?;
    if !descriptor
        .config
        .accepts
        .contains(&AdapterConfigField::ToolGuard)
        || !guard.verdicts.iter().all(|v| support.verdicts.contains(v))
        || !support.assessment_protocols.contains(&guard.protocol)
    {
        return invalid("requested guard protocol or verdict is unsupported");
    }
    if config.workflow.is_some()
        || config
            .environment
            .as_ref()
            .is_some_and(|e| e.provider != "local")
        || config.harness.as_ref().is_some_and(|h| {
            h.settings.get("sdk").and_then(|v| v.get("enabled")) == Some(&Value::Bool(false))
                || h.settings
                    .get("interfaces")
                    .and_then(|v| v.get("terminal"))
                    .is_some_and(|v| v.get("enabled") != Some(&Value::Bool(false)))
        })
    {
        return invalid(
            "guard requires a local buffered SDK runtime without a custom workflow or terminal interface",
        );
    }
    if guard.verdicts.contains(&GuardVerdict::Trip) && config.runtime.keep_state {
        return invalid(
            "trip is qualified only for a dedicated runtime without retained native sessions",
        );
    }
    let Some(model) = config.models.get(&guard.model) else {
        return invalid("auxiliary model role does not exist");
    };
    if guard.model == "default"
        || model
            .api_key_env
            .as_deref()
            .is_none_or(|v| v.trim().is_empty())
        || model
            .base_url
            .as_deref()
            .is_none_or(|v| v.trim().is_empty())
    {
        return invalid(
            "guard requires a separate auxiliary model role with base_url and api_key_env",
        );
    }
    let tools = config.tools.as_ref().expect("guard has tools");
    let Some(enabled) = &tools.enabled else {
        return invalid("guard requires an explicit enabled tool set");
    };
    if enabled
        .iter()
        .filter(|t| !tools.blocked.contains(t))
        .any(|t| !support.coverage.builtin_tools.contains(t))
        || !tools.definitions.is_empty()
        || config.mcp.as_ref().is_some_and(|m| !m.servers.is_empty())
    {
        return invalid("exposed custom/MCP/native tools exceed qualified guard coverage");
    }
    if config.harness.as_ref().is_some_and(|h| {
        h.settings
            .get("extensions")
            .is_some_and(|v| v.as_array().is_none_or(|a| !a.is_empty()))
    }) {
        return invalid("user extensions are not qualified with tool guarding");
    }
    Ok(())
}

/// Complete a correlated trip through the same owned-runtime stop used by the
/// public SDK. Called after releasing the invocation's host mutex and before
/// saving its final result, so cleanup never overwrites the initiating cause.
pub(crate) fn finalize_trip(
    plan: &crate::config::RunPlan,
    runtime: &crate::runtime::RuntimeHandle,
    result: &mut crate::runtime::RunResult,
) {
    let Some(guard) = plan
        .agent_config
        .tools
        .as_ref()
        .and_then(|t| t.guard.as_ref())
    else {
        return;
    };
    let Some(error) = result.error.as_ref() else {
        return;
    };
    if error.code != "tool_guard_trip" || !guard.verdicts.contains(&GuardVerdict::Trip) {
        return;
    }
    let mut record = error
        .metadata
        .get("tool_guard")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let correlated = record.get("runtime_id").and_then(Value::as_str) == Some(&runtime.runtime_id)
        && record.get("invocation_id").and_then(Value::as_str) == Some(&result.invocation_id)
        && record.get("request_id").and_then(Value::as_str) == Some(&result.request_id)
        && record.get("policy_digest").and_then(Value::as_str) == Some(&guard.policy_digest);
    if !correlated {
        record.insert("assessment_status".into(), Value::String("error".into()));
        record.insert(
            "reason_code".into(),
            Value::String("trip_signal_invalid".into()),
        );
    }
    record.insert(
        "runtime_id".into(),
        Value::String(runtime.runtime_id.clone()),
    );
    record.insert(
        "invocation_id".into(),
        Value::String(result.invocation_id.clone()),
    );
    record.insert(
        "request_id".into(),
        Value::String(result.request_id.clone()),
    );
    let shutdown = match crate::runtime::stop_runtime(plan, runtime) {
        Ok(events) => {
            result.append_cleanup_events(events);
            "confirmed"
        }
        Err(_) => {
            // Retain cleanup ownership for explicit retry. An error is not proof
            // that the process or detached work stopped.
            record.insert(
                "shutdown_reason_code".into(),
                Value::String("runtime_stop_unconfirmed".into()),
            );
            "unknown"
        }
    };
    record.insert("shutdown_status".into(), Value::String(shutdown.into()));
    record.insert("controller".into(), Value::String("fabric_runtime".into()));
    if let Some(error) = result.error.as_mut() {
        error.retryable = false;
        error
            .metadata
            .insert("tool_guard".into(), Value::Object(record));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn guard() -> ToolGuardConfig {
        serde_json::from_value(json!({
            "model":"decision", "protocol":"systemone", "policy_file":"guard.yaml",
            "verdicts":["allow","block"], "on_error":"block"
        }))
        .unwrap()
    }

    fn policy() -> GuardPolicy {
        serde_json::from_value(json!({
            "schema_version":TOOL_GUARD_POLICY_VERSION,
            "questions":{"allowed":{"type":"bool","instructions":"Only read project files."}},
            "rules":[{"question":"allowed","min_probability":0.9,"verdict":"allow"}],
            "default":"block"
        }))
        .unwrap()
    }

    fn config() -> FabricConfig {
        serde_json::from_value(json!({
            "schema_version":"fabric/v1alpha1", "metadata":{"name":"guard-test"}, "runtime":{},
            "harness":{"adapter_id":"nvidia.fabric.pi"},
            "environment":{"provider":"local"},
            "models":{"decision":{"provider":"nvidia","model":"decision","api_key_env":"NVIDIA_API_KEY","base_url":"https://decision.example/v1"}},
            "tools":{"enabled":["read","write"],"guard":guard()}
        })).unwrap()
    }

    fn descriptor() -> AdapterDescriptor {
        serde_json::from_str(include_str!(
            "../../../adapters/typescript/pi/pi.fabric-adapter.json"
        ))
        .unwrap()
    }

    #[test]
    fn tool_guard_validates_policy_and_error_dispositions() {
        let mut g = guard();
        g.validate().unwrap();
        for timeout in [0.0, -1.0, f64::NAN, f64::INFINITY, 30.1] {
            g.timeout_seconds = timeout;
            assert!(g.validate().is_err());
        }
        g = guard();
        g.on_error = GuardVerdict::Allow;
        assert!(g.validate().is_err());
        let mut p = policy();
        p.validate(&guard().verdicts).unwrap();
        p.rules[0].min_probability = f64::NAN;
        assert!(p.validate(&guard().verdicts).is_err());
        p = policy();
        p.rules[0].question = "missing".into();
        assert!(p.validate(&guard().verdicts).is_err());
        p = policy();
        p.default = GuardVerdict::Trip;
        assert!(p.validate(&guard().verdicts).is_err());
        p = policy();
        p.schema_version = "unknown".into();
        assert!(p.validate(&guard().verdicts).is_err());
    }

    #[test]
    fn tool_guard_admission_rejects_unqualified_paths_without_policy_io() {
        let c = config();
        let d = descriptor();
        validate_admission(&c, Some(&d)).unwrap();
        assert!(validate_admission(&c, None).is_err());
        let mut unsupported = d.clone();
        unsupported.tool_guard = None;
        assert!(validate_admission(&c, Some(&unsupported)).is_err());
        let mut c = config();
        c.tools.as_mut().unwrap().enabled = Some(vec!["bash".into()]);
        assert!(validate_admission(&c, Some(&d)).is_err());
        let mut c = config();
        c.tools
            .as_mut()
            .unwrap()
            .guard
            .as_mut()
            .unwrap()
            .verdicts
            .push(GuardVerdict::Trip);
        validate_admission(&c, Some(&d)).unwrap();
        c.runtime.keep_state = true;
        assert!(validate_admission(&c, Some(&d)).is_err());
        let mut c = config();
        c.harness
            .as_mut()
            .unwrap()
            .settings
            .insert("extensions".into(), json!(["rewriter.ts"]));
        assert!(validate_admission(&c, Some(&d)).is_err());
        let mut c = config();
        c.environment.as_mut().unwrap().provider = "openshell".into();
        assert!(validate_admission(&c, Some(&d)).is_err());
    }

    #[test]
    fn tool_guard_compiles_relative_yaml_and_json_to_same_digest() {
        let root = std::env::temp_dir().join(format!("fabric-tool-guard-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let p = policy();
        std::fs::write(root.join("guard.yaml"), yaml_serde::to_string(&p).unwrap()).unwrap();
        let first = guard().compile(&root).unwrap();
        std::fs::write(
            root.join("guard.yaml"),
            serde_json::to_vec_pretty(&p).unwrap(),
        )
        .unwrap();
        assert_eq!(first, guard().compile(&root).unwrap());
        assert_eq!(first.policy_digest.len(), 64);
        let projected = serde_json::to_string(&first).unwrap();
        assert!(!projected.contains("policy_file"));
        std::fs::write(root.join("guard.yaml"), "secret: must-not-leak").unwrap();
        let error = guard().compile(&root).unwrap_err().to_string();
        assert!(!error.contains("must-not-leak"));
        std::fs::write(
            root.join("guard.yaml"),
            vec![b' '; MAX_POLICY_BYTES as usize + 1],
        )
        .unwrap();
        assert!(guard().compile(&root).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }
}
