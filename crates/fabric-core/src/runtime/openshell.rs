// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host-side runtime coordinator for agents running in OpenShell sandboxes.
//!
//! Implements Fabric's runtime start, invoke, and stop operations by projecting
//! the host configuration into a task-local configuration and sending commands
//! through the OpenShell environment provider. It validates task SDK responses,
//! tracks runtime bindings and uncertain operations, and collects declared
//! artifacts. The environment provider handles gateway and sandbox operations;
//! the task runtime server and harness adapter execute inside the sandbox.

use super::*;
use crate::config::{DiscoveryConfig, EnvironmentConfig, ResolutionStrategy};
use crate::environment::{collect_artifacts, command_runtime, command_runtime_with_limits};
use crate::task_command::{TaskCommand, TaskCommandResponse, TaskDiagnostic};

pub(super) struct OpenShellRuntimeAdapter;

#[derive(Debug, Clone, Copy, PartialEq)]
enum State {
    Starting,
    Active,
    Invoking,
    Stopping,
    Unknown,
    Stopped,
    Releasing,
}
#[derive(Clone)]
struct Binding {
    session_ref: Option<SessionRef>,
    host_execution: Option<crate::ExecutionEvidence>,
    sandbox_software: Option<crate::provenance::SandboxSoftwareReport>,
    state: State,
    runtime_id: Option<String>,
    agent: Option<String>,
}
const START_KEY: &str = "\0starting";
const UNKNOWN_START_KEY: &str = "\0unknown-start";
const RELEASE_KEY: &str = "\0releasing";
static BINDINGS: LazyLock<Mutex<BTreeMap<String, BTreeMap<String, Binding>>>> =
    LazyLock::new(|| Mutex::new(BTreeMap::new()));

fn resource_key(environment: &EnvironmentHandle) -> Result<String> {
    let text = |name: &str| {
        environment
            .connection
            .get(name)
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
    };
    let gateway = text("gateway").ok_or_else(|| invalid_environment("connection.gateway"))?;
    let id = text("sandbox_id").ok_or_else(|| invalid_environment("connection.sandbox_id"))?;
    Ok(serde_json::json!([
        gateway.trim_end_matches('/'),
        text("workspace").unwrap_or("default"),
        id
    ])
    .to_string())
}
fn invalid_environment(field: &str) -> FabricError {
    FabricError::InvalidConfig {
        field: format!("environment.{field}"),
        reason: "a verified OpenShell binding is required".to_string(),
    }
}

pub(super) fn check_agent(
    environment: &EnvironmentHandle,
    runtime_id: &str,
) -> Result<Option<String>> {
    let key = resource_key(environment)?;
    let bindings = BINDINGS.lock().unwrap_or_else(|error| error.into_inner());
    let Some(bindings) = bindings.get(&key) else {
        return Ok(None);
    };
    if bindings.contains_key(RELEASE_KEY) {
        return Ok(None);
    }
    Ok(bindings
        .get(runtime_id)
        .filter(|binding| matches!(binding.state, State::Active | State::Invoking))
        .and_then(|binding| binding.agent.clone()))
}
fn invoke_seconds(plan: &RunPlan) -> Result<Option<u64>> {
    plan.config
        .runtime
        .timeout_seconds
        .map(|seconds| {
            if !seconds.is_finite() || seconds <= 0.0 || seconds.ceil() >= u64::MAX as f64 {
                return Err(FabricError::InvalidConfig {
                    field: "runtime.timeout_seconds".to_string(),
                    reason: "must be a positive, finite, representable timeout".to_string(),
                });
            }
            Ok(seconds.ceil() as u64)
        })
        .transpose()
}

/// Wait for a passing server check within the readiness allowance.
/// Failed readiness clears only the provisional start binding; no start is sent.
fn wait_for_server(
    key: &str,
    deadline: Instant,
    mut check: impl FnMut(f64) -> Result<crate::CheckReport>,
) -> Result<()> {
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        // The allowance includes provider startup and the complete round trip.
        let passed = check(remaining.as_secs_f64())
            .is_ok_and(|report| report.outcome == crate::CheckOutcome::Passed);
        let remaining = deadline.saturating_duration_since(Instant::now());
        if passed {
            if !remaining.is_zero() {
                return Ok(());
            }
            break;
        }
        thread::sleep(remaining.min(Duration::from_millis(100)));
    }
    if let Some(bindings) = BINDINGS
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .get_mut(key)
    {
        bindings.remove(START_KEY);
    }
    Err(lifecycle_error(
        AdapterLifecycleOperation::Start,
        "unconfirmed",
        "host_unavailable",
        "Fabric runtime server did not become ready before the startup deadline",
        "",
    ))
}

fn task_root(path: Option<&Path>, field: &str, default: Option<&str>) -> Result<PathBuf> {
    let value = path
        .and_then(Path::to_str)
        .or(default)
        .ok_or_else(|| invalid_environment(field))?;
    if !value.starts_with('/')
        || value.contains('\\')
        || value.contains('\0')
        || value.split('/').any(|part| part == "..")
    {
        return Err(invalid_environment(field));
    }
    Ok(PathBuf::from(value))
}
fn task_environment_config(
    workspace: PathBuf,
    artifacts: PathBuf,
    env: &BTreeMap<String, String>,
    env_names: Option<Value>,
) -> Result<EnvironmentConfig> {
    // Build through serde so additive SDK fields survive without coupling the
    // host provider to a fixed EnvironmentConfig field list.
    let mut value = serde_json::json!({
        "provider": "local",
        "control_location": ControlLocation::ExternalControl,
        "ownership": EnvironmentOwnership::CallerOwned,
        "workspace": workspace,
        "artifacts": artifacts,
        "env": env,
        "connection": {},
        "settings": {},
        "metadata": {},
    });
    if let Some(env_names) = env_names {
        value["env_names"] = env_names;
    }
    serde_json::from_value(value).map_err(|_| invalid_environment("task_config"))
}
fn task_config(plan: &RunPlan, environment: &EnvironmentHandle) -> Result<crate::FabricConfig> {
    let mut config = plan.config.clone();
    // The controlling runtime reports lifecycle events for this task.
    if let Some(telemetry) = &mut config.telemetry {
        telemetry.usage_enabled = false;
    }
    config.provenance.reports = crate::provenance::core_snapshot(&plan.config.provenance);
    if let Some(report) = &mut config.provenance.reports {
        for env in &mut report.software_environments {
            for participant in &mut env.participants {
                if participant == "core" {
                    *participant = "caller_core".into();
                }
            }
        }
    }
    let workspace = task_root(environment.workspace.as_deref(), "workspace", None)?;
    let artifacts = task_root(
        environment.artifacts.as_deref(),
        "artifacts",
        Some("/sandbox/artifacts"),
    )?;
    invoke_seconds(plan)?;
    let env_names = plan
        .config
        .environment
        .as_ref()
        .map(serde_json::to_value)
        .transpose()
        .map_err(|_| invalid_environment("config.environment"))?
        .and_then(|environment| environment.get("env_names").cloned());
    config.environment = Some(task_environment_config(
        workspace,
        artifacts.clone(),
        &environment.env,
        env_names,
    )?);
    config.runtime.artifacts = Some(artifacts.clone());
    if let Some(harness) = &mut config.harness {
        harness.resolution = Some(ResolutionStrategy::Preinstalled);
    }
    // Host discovery paths and gateway settings never become task paths.
    config.discovery = None;
    if let Some(paths) = plan
        .environment_plan
        .as_ref()
        .and_then(|plan| plan.settings.get("task_discovery_paths"))
    {
        let paths: Vec<String> = serde_json::from_value(paths.clone())
            .map_err(|_| invalid_environment("settings.task_discovery_paths"))?;
        let paths = paths
            .iter()
            .map(|path| task_root(Some(Path::new(path)), "settings.task_discovery_paths", None))
            .collect::<Result<Vec<_>>>()?;
        config.discovery = Some(DiscoveryConfig {
            local_paths: paths,
            extensions: BTreeMap::new(),
        });
    }
    if let Some(relay) = &mut config.relay {
        relay.output_dir = Some(artifacts.join("relay"));
    }
    Ok(config)
}
#[cfg(test)]
fn set_state(key: &str, runtime_id: &str, state: State) {
    let mut bindings = BINDINGS.lock().unwrap_or_else(|error| error.into_inner());
    let binding = bindings
        .entry(key.to_string())
        .or_default()
        .entry(runtime_id.to_string())
        .or_insert_with(|| Binding {
            session_ref: None,
            host_execution: None,
            sandbox_software: None,
            state,
            runtime_id: Some(runtime_id.to_string()),
            agent: None,
        });
    binding.state = state;
}
fn set_start_state(key: &str, state: State) {
    let mut bindings = BINDINGS.lock().unwrap_or_else(|error| error.into_inner());
    let environment_bindings = bindings.entry(key.to_string()).or_default();
    environment_bindings.remove(START_KEY);
    environment_bindings.insert(
        UNKNOWN_START_KEY.to_string(),
        Binding {
            session_ref: None,
            host_execution: None,
            sandbox_software: None,
            state,
            runtime_id: None,
            agent: None,
        },
    );
}
/// Return whether a start rejection names an adapter cause, which the
/// runtime server reports only after Fabric confirmed the start's cleanup.
fn cleaned_up_start_failure(error: &TaskDiagnostic) -> bool {
    error.code == "start_failed"
        && error
            .details
            .get("cause_code")
            .and_then(Value::as_str)
            .is_some_and(valid_cause_code)
}
/// Release the start reservation after a start whose cleanup Fabric
/// confirmed, and report the adapter's cause.
fn release_cleaned_up_start(key: &str, error: TaskDiagnostic) -> FabricError {
    BINDINGS
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .entry(key.to_string())
        .or_default()
        .remove(START_KEY);
    rejection(error, AdapterLifecycleOperation::Start, "unconfirmed")
}
fn command_value(
    response: TaskCommandResponse,
    operation: AdapterLifecycleOperation,
    runtime_id: &str,
) -> Result<Value> {
    match response {
        TaskCommandResponse::Returned { value } => Ok(value),
        TaskCommandResponse::Rejected { error } => Err(rejection(error, operation, runtime_id)),
    }
}
fn rejection(
    error: TaskDiagnostic,
    operation: AdapterLifecycleOperation,
    runtime_id: &str,
) -> FabricError {
    // A cleaned-up start names the adapter's own code and retryability.
    let cause = cleaned_up_start_failure(&error)
        .then(|| error.details.get("cause_code").and_then(Value::as_str))
        .flatten()
        .map(str::to_string);
    let retryable =
        cause.is_some() && error.details.get("retryable").and_then(Value::as_bool) == Some(true);
    FabricError::AdapterLifecycleOperation {
        operation: operation.as_str(),
        runtime_id: runtime_id.to_string(),
        code: cause.unwrap_or(error.code),
        retryable,
        message: format!(
            "task command rejected during {} ({} effects)",
            error.stage, error.effects
        ),
        diagnostics: String::new(),
        metadata: error.details,
    }
}

/// Accept a lowercase snake-case code of at most 64 characters.
fn valid_cause_code(code: &str) -> bool {
    code.len() <= 64
        && code.starts_with(|first: char| first.is_ascii_lowercase())
        && code.chars().all(|character| {
            character.is_ascii_lowercase() || character.is_ascii_digit() || character == '_'
        })
}
fn claim(runtime: &RuntimeHandle, stopping: bool) -> Result<Option<(String, State)>> {
    let key = resource_key(&runtime.environment)?;
    let mut bindings = BINDINGS.lock().unwrap_or_else(|error| error.into_inner());
    let environment_bindings = bindings.get_mut(&key).ok_or_else(|| {
        lifecycle_error(
            AdapterLifecycleOperation::Invoke,
            &runtime.runtime_id,
            "runtime_unavailable",
            "remote runtime binding is unavailable",
            "",
        )
    })?;
    if environment_bindings.contains_key(RELEASE_KEY) {
        return Err(lifecycle_error(
            AdapterLifecycleOperation::Invoke,
            &runtime.runtime_id,
            "runtime_unavailable",
            "remote environment is being released",
            "",
        ));
    }
    let binding = environment_bindings
        .get_mut(&runtime.runtime_id)
        .ok_or_else(|| {
            lifecycle_error(
                AdapterLifecycleOperation::Invoke,
                &runtime.runtime_id,
                "runtime_unavailable",
                "remote runtime binding is unavailable",
                "",
            )
        })?;
    if binding.runtime_id.as_deref() != Some(&runtime.runtime_id) {
        return Err(lifecycle_error(
            AdapterLifecycleOperation::Invoke,
            &runtime.runtime_id,
            "runtime_unavailable",
            "runtime identity does not match the resource binding",
            "",
        ));
    }
    if !stopping && binding.session_ref != runtime.session_ref {
        return Err(session_error(
            "session_identity_changed",
            "runtime handle does not match the bound native session",
        ));
    }
    if stopping && binding.state == State::Stopped {
        return Ok(None);
    }
    if stopping && binding.state == State::Invoking {
        return Err(lifecycle_error(
            AdapterLifecycleOperation::Stop,
            &runtime.runtime_id,
            "runtime_busy",
            "Runtime has an invocation in flight",
            "",
        ));
    }
    if binding.state != State::Active && !(stopping && binding.state == State::Unknown) {
        return Err(lifecycle_error(
            AdapterLifecycleOperation::Invoke,
            &runtime.runtime_id,
            "runtime_unavailable",
            "remote runtime is not in a confirmed active state",
            "",
        ));
    }
    let previous = binding.state;
    binding.state = if stopping {
        State::Stopping
    } else {
        State::Invoking
    };
    Ok(Some((key, previous)))
}

impl RuntimeAdapter for OpenShellRuntimeAdapter {
    fn start(&self, plan: &RunPlan, environment: EnvironmentHandle) -> Result<RuntimeHandle> {
        let task_config = task_config(plan, &environment)?;
        let host_execution = task_config.provenance.reports.clone();
        let sandbox_software = if plan.config.provenance.enabled {
            sandbox_software(&environment)
        } else {
            None
        };
        let config = serde_json::to_value(task_config).map_err(FabricError::SerializeJson)?;
        let key = resource_key(&environment)?;
        {
            let mut bindings = BINDINGS.lock().unwrap_or_else(|error| error.into_inner());
            let environment_bindings = bindings.entry(key.clone()).or_default();
            if let Some(binding) = environment_bindings
                .get(START_KEY)
                .or_else(|| environment_bindings.get(UNKNOWN_START_KEY))
                .or_else(|| environment_bindings.get(RELEASE_KEY))
            {
                return Err(FabricError::EnvironmentInUse {
                    environment_id: environment.environment_id.clone(),
                    runtime_id: binding
                        .runtime_id
                        .clone()
                        .unwrap_or_else(|| "unconfirmed".to_string()),
                });
            }
            environment_bindings.insert(
                START_KEY.to_string(),
                Binding {
                    session_ref: None,
                    host_execution: None,
                    sandbox_software: None,
                    state: State::Starting,
                    runtime_id: None,
                    agent: None,
                },
            );
        }
        // Sandbox readiness can precede the Fabric server socket. Give readiness
        // its own allowance so a slow server cannot consume the Start budget.
        let deadline = Instant::now() + Duration::from_secs(105);
        wait_for_server(&key, deadline, |timeout_seconds| {
            crate::check::check_environment(
                &environment,
                &crate::CheckRequest::Server {
                    schema_version: Default::default(),
                    timeout_seconds,
                },
            )
        })?;
        let command = TaskCommand::Start {
            session_ref: plan.session_ref.clone(),
            agent: plan.agent_name.clone(),
            config,
        };
        let response = command_runtime(
            &environment,
            &command,
            Some(host_start_timeout(plan).as_secs() + 15),
        );
        // The runtime server names the adapter's cause only after Fabric
        // confirmed that the failed start's host and children exited. Its
        // effects stay unknown, since the harness may already have served a
        // native turn, but nothing runs, so the sandbox can start again.
        let response = match response {
            Ok(TaskCommandResponse::Rejected { error }) if cleaned_up_start_failure(&error) => {
                return Err(release_cleaned_up_start(&key, error));
            }
            response => response,
        };
        if let Ok(TaskCommandResponse::Rejected { error }) = &response
            && error.effects == "none"
            && !matches!(
                error.code.as_str(),
                "runtime_exists" | "cleanup_unconfirmed"
            )
        {
            BINDINGS
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .entry(key.clone())
                .or_default()
                .remove(START_KEY);
            return Err(lifecycle_error(
                AdapterLifecycleOperation::Start,
                "unconfirmed",
                error.code.clone(),
                "task rejected configuration before runtime startup",
                "",
            ));
        }
        set_start_state(&key, State::Unknown);
        let value = command_value(response?, AdapterLifecycleOperation::Start, "unconfirmed")?;
        let task: RuntimeHandle = serde_json::from_value(value).map_err(|_| {
            lifecycle_error(
                AdapterLifecycleOperation::Start,
                "unconfirmed",
                "invalid_response",
                "task returned an invalid SDK runtime handle",
                "",
            )
        })?;
        if task.runtime_id.trim().is_empty()
            || task.runtime_id.starts_with('\0')
            || task.agent_name != plan.agent_name
            || task.harness != harness(plan)
            || task.adapter_kind != adapter_kind(plan)
            || task.environment.provider != "local"
        {
            return Err(lifecycle_error(
                AdapterLifecycleOperation::Start,
                "unconfirmed",
                "invalid_response",
                "task runtime identity does not match the SDK configuration",
                "",
            ));
        }
        let confirmed = match (crate::session::selection(plan)?, task.session_ref.as_ref()) {
            (Some(expected), Some(reference)) => reference == &expected,
            (None, Some(reference)) => {
                crate::session::durable(plan)
                    && reference.validate().is_ok()
                    && Some(reference.adapter_id.clone()) == adapter_id(plan)
            }
            (None, None) => true,
            _ => false,
        };
        if !confirmed {
            return Err(session_error(
                "session_resume_unconfirmed",
                "task did not confirm the selected native session",
            ));
        }
        let runtime = RuntimeHandle {
            session_ref: task.session_ref,
            recovery_warnings: task.recovery_warnings,
            runtime_binding: runtime_binding(&task.runtime_id, None, plan, &environment)?,
            runtime_id: task.runtime_id,
            agent_name: task.agent_name,
            harness: task.harness,
            adapter_kind: task.adapter_kind,
            adapter_id: task.adapter_id,
            service_id: None,
            environment,
        };
        {
            let mut bindings = BINDINGS.lock().unwrap_or_else(|error| error.into_inner());
            let environment_bindings = bindings.entry(key).or_default();
            if environment_bindings.contains_key(&runtime.runtime_id) {
                return Err(lifecycle_error(
                    AdapterLifecycleOperation::Start,
                    "unconfirmed",
                    "invalid_response",
                    "task runtime ID is already bound in this environment",
                    "",
                ));
            }
            environment_bindings.remove(UNKNOWN_START_KEY);
            environment_bindings.remove(START_KEY);
            environment_bindings.insert(
                runtime.runtime_id.clone(),
                Binding {
                    session_ref: runtime.session_ref.clone(),
                    state: State::Active,
                    runtime_id: Some(runtime.runtime_id.clone()),
                    agent: Some(runtime.agent_name.clone()),
                    host_execution,
                    sandbox_software,
                },
            );
        }
        Ok(runtime)
    }
    fn invoke(
        &self,
        plan: &RunPlan,
        runtime: &RuntimeHandle,
        mut request: RunRequest,
        deadline: Option<Instant>,
    ) -> Result<RunResult> {
        let wall_now = SystemTime::now();
        let timeout = match deadline {
            Some(deadline) => LocalInvokeTiming::Deadline(deadline)
                .remaining(AdapterLifecycleOperation::Invoke, &runtime.runtime_id)?,
            None => None,
        };
        let deadline_millis = timeout
            .and_then(|budget| wall_now.checked_add(budget))
            .and_then(|deadline| deadline.duration_since(UNIX_EPOCH).ok())
            .and_then(|deadline| u64::try_from(deadline.as_millis()).ok());
        let transport_timeout = timeout
            .map(|budget| budget.as_secs_f64().ceil() as u64)
            .or(invoke_seconds(plan)?);
        if request.request_id.is_empty() {
            request.request_id = new_id("request");
        }
        let command = TaskCommand::Invoke {
            agent: runtime.agent_name.clone(),
            runtime_id: runtime.runtime_id.clone(),
            request: serde_json::to_value(&request).map_err(FabricError::SerializeJson)?,
            deadline_millis,
        };
        let (key, _) = claim(runtime, false)?.expect("active invocation binding");
        let mut confirmed = false;
        let result = (|| {
            // Leave room for command completion and the provider response envelope.
            let response = command_runtime_with_limits(
                &runtime.environment,
                &command,
                transport_timeout.map(|seconds| seconds.saturating_add(15)),
                plan.config.runtime.response_limits.unwrap_or_default(),
            )?;
            if let TaskCommandResponse::Rejected { error } = &response {
                confirmed = error.effects == "none";
            }
            let value = command_value(
                response,
                AdapterLifecycleOperation::Invoke,
                &runtime.runtime_id,
            )?;
            let mut result: RunResult = serde_json::from_value(value).map_err(|_| {
                lifecycle_error(
                    AdapterLifecycleOperation::Invoke,
                    &runtime.runtime_id,
                    "invalid_response",
                    "task returned an invalid SDK run result",
                    "",
                )
            })?;
            if result.runtime_id != runtime.runtime_id
                || result.request_id != request.request_id
                || result.agent_name != runtime.agent_name
                || result.harness != runtime.harness
                || result.adapter_kind != runtime.adapter_kind
                || result.session_ref != runtime.session_ref
                || result.invocation_id.is_empty()
            {
                return Err(lifecycle_error(
                    AdapterLifecycleOperation::Invoke,
                    &runtime.runtime_id,
                    "invalid_response",
                    "SDK run result identities do not match the invocation",
                    "",
                ));
            }
            for telemetry in &mut result.telemetry {
                telemetry.relay_enabled = telemetry
                    .metadata
                    .get("relay_enabled")
                    .and_then(Value::as_bool)
                    .unwrap_or(telemetry.provider.as_deref() == Some("relay"));
            }
            if !plan.config.provenance.enabled {
                result.execution = None;
            } else {
                let binding = BINDINGS
                    .lock()
                    .unwrap_or_else(|error| error.into_inner())
                    .get(&key)
                    .and_then(|bindings| bindings.get(&runtime.runtime_id))
                    .cloned();
                if let Some(binding) = binding {
                    result.execution = Some(dispatch_execution(
                        binding.host_execution,
                        result.execution.take(),
                        binding.sandbox_software,
                    ));
                }
            }
            confirmed = true;
            collect_result_artifacts(plan, runtime, &mut result)?;
            Ok(result)
        })();
        if let Some(binding) = BINDINGS
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get_mut(&key)
            .and_then(|bindings| bindings.get_mut(&runtime.runtime_id))
            && binding.state == State::Invoking
        {
            binding.state = if confirmed {
                State::Active
            } else {
                State::Unknown
            };
        }
        result
    }
    fn invoke_openai_stream(
        &self,
        plan: &RunPlan,
        _runtime: &RuntimeHandle,
        _request: RunRequest,
        _transport: OpenAiStreamTransport,
    ) -> Result<RunResult> {
        Err(FabricError::UnsupportedRuntimeCapability {
            adapter_id: adapter_id(plan).unwrap_or_else(|| harness(plan)),
            capability: "streaming in an OpenShell sandbox",
        })
    }
    fn stop(&self, runtime: &RuntimeHandle) -> Result<Vec<FabricEvent>> {
        stop_with_command(runtime, |command| {
            command_runtime(&runtime.environment, command, Some(30))
        })
    }
}

/// Stop through the selected transport while preserving confirmed runtime state.
fn stop_with_command(
    runtime: &RuntimeHandle,
    send: impl FnOnce(&TaskCommand) -> Result<TaskCommandResponse>,
) -> Result<Vec<FabricEvent>> {
    if let Some((key, previous)) = claim(runtime, true)? {
        let command = TaskCommand::Stop {
            agent: runtime.agent_name.clone(),
            runtime_id: runtime.runtime_id.clone(),
        };
        let mut no_effect_busy = false;
        let result = (|| {
            let response = send(&command)?;
            no_effect_busy = matches!(&response, TaskCommandResponse::Rejected {error} if error.code == "runtime_busy" && error.effects == "none");
            let value = command_value(
                response,
                AdapterLifecycleOperation::Stop,
                &runtime.runtime_id,
            )?;
            if !value.is_null() {
                return Err(lifecycle_error(
                    AdapterLifecycleOperation::Stop,
                    &runtime.runtime_id,
                    "invalid_response",
                    "SDK stop must return null",
                    "",
                ));
            }
            Ok(())
        })();
        if let Some(binding) = BINDINGS
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get_mut(&key)
            .and_then(|bindings| bindings.get_mut(&runtime.runtime_id))
            && binding.state == State::Stopping
        {
            binding.state = if no_effect_busy {
                previous
            } else if result.is_ok() {
                State::Stopped
            } else {
                State::Unknown
            };
        }
        result?;
    }
    Ok(vec![event_with_metadata(
        "runtime.stopped",
        "task SDK runtime stopped",
        BTreeMap::from([(
            "runtime_id".to_string(),
            Value::String(runtime.runtime_id.clone()),
        )]),
    )])
}

pub(super) fn release(environment: &EnvironmentHandle) -> Result<()> {
    let key = resource_key(environment)?;
    let previous = {
        let mut bindings = BINDINGS.lock().unwrap_or_else(|error| error.into_inner());
        let previous = bindings.get(&key).cloned();
        if let Some(environment_bindings) = &previous {
            if environment_bindings.contains_key(RELEASE_KEY) {
                return Err(FabricError::EnvironmentReleaseInProgress {
                    environment_id: environment.environment_id.clone(),
                });
            }
            if let Some(binding) = environment_bindings.values().find(|binding| {
                matches!(
                    binding.state,
                    State::Starting | State::Active | State::Invoking | State::Stopping
                )
            }) {
                return Err(FabricError::EnvironmentInUse {
                    environment_id: environment.environment_id.clone(),
                    runtime_id: binding
                        .runtime_id
                        .clone()
                        .unwrap_or_else(|| "unconfirmed".to_string()),
                });
            }
        }
        bindings.entry(key.clone()).or_default().insert(
            RELEASE_KEY.to_string(),
            Binding {
                session_ref: None,
                host_execution: None,
                sandbox_software: None,
                state: State::Releasing,
                runtime_id: None,
                agent: None,
            },
        );
        previous
    };
    let result = crate::environment::release_environment(environment);
    let mut bindings = BINDINGS.lock().unwrap_or_else(|error| error.into_inner());
    if result.is_ok() && environment.ownership == EnvironmentOwnership::FabricOwned {
        bindings.remove(&key);
    } else if let Some(previous) = previous {
        bindings.insert(key, previous);
    } else if result.is_err() {
        bindings.insert(
            key,
            BTreeMap::from([(
                UNKNOWN_START_KEY.to_string(),
                Binding {
                    session_ref: None,
                    host_execution: None,
                    sandbox_software: None,
                    state: State::Unknown,
                    runtime_id: None,
                    agent: None,
                },
            )]),
        );
    } else {
        bindings.remove(&key);
    }
    result.map(|_| ())
}

fn collect_result_artifacts(
    plan: &RunPlan,
    runtime: &RuntimeHandle,
    result: &mut RunResult,
) -> Result<()> {
    if result.artifacts.artifacts.is_empty() {
        return Ok(());
    }
    let task_root = task_root(
        runtime.environment.artifacts.as_deref(),
        "artifacts",
        Some("/sandbox/artifacts"),
    )?
    .to_string_lossy()
    .into_owned();
    let manifest_root = result
        .artifacts
        .root
        .as_deref()
        .and_then(Path::to_str)
        .unwrap_or(&task_root)
        .to_string();
    let relative = |path: &Path| -> Result<String> {
        let value = path
            .to_str()
            .ok_or_else(|| invalid_environment("artifact.path"))?;
        let absolute = if value.starts_with('/') {
            value.to_string()
        } else {
            format!("{}/{value}", manifest_root.trim_end_matches('/'))
        };
        let value = absolute
            .strip_prefix(&(task_root.trim_end_matches('/').to_string() + "/"))
            .ok_or_else(|| invalid_environment("artifact.path"))?;
        if value.is_empty()
            || value.contains('\\')
            || value.contains('\0')
            || value
                .split('/')
                .any(|part| part.is_empty() || part == "." || part == "..")
        {
            return Err(invalid_environment("artifact.path"));
        }
        Ok(value.to_string())
    };
    let mut declared = Vec::with_capacity(result.artifacts.artifacts.len());
    let mut paths = Vec::with_capacity(result.artifacts.artifacts.len());
    for artifact in std::mem::take(&mut result.artifacts.artifacts) {
        let path = relative(&artifact.path)?;
        if is_internal_sdk_artifact(&path) {
            continue;
        }
        paths.push(path);
        declared.push(artifact);
    }
    result.artifacts.artifacts = declared;
    if paths.is_empty() {
        result.artifacts.root = None;
        return Ok(());
    }
    let root = plan
        .config
        .runtime
        .artifacts
        .as_ref()
        .ok_or_else(|| invalid_environment("host_artifact_destination"))?;
    // Each invocation has its own destination, so earlier results remain readable.
    if result.runtime_id.contains(['/', '\\', '\0'])
        || result.invocation_id.contains(['/', '\\', '\0'])
        || matches!(result.runtime_id.as_str(), "." | "..")
        || matches!(result.invocation_id.as_str(), "." | "..")
    {
        return Err(invalid_environment("artifact.identity"));
    }
    let base = resolve_path(&plan.base_dir, root);
    let mut seen = BTreeSet::new();
    let unique: Vec<String> = paths
        .iter()
        .filter(|path| seen.insert((*path).clone()))
        .cloned()
        .collect();
    let limits = plan.config.runtime.response_limits.unwrap_or_default();
    let files = match collect_artifacts(&runtime.environment, &unique, limits)? {
        crate::environment::CollectedArtifacts::Files(files) => files,
        crate::environment::CollectedArtifacts::Limited(error) => {
            let configured = match error.limit.as_str() {
                "max_artifact_bytes" => limits.max_artifact_bytes,
                "max_artifact_file_bytes" => limits.max_artifact_file_bytes,
                "max_artifact_files" => limits.max_artifact_files,
                _ => return Err(invalid_environment("artifact.limit")),
            } as u64;
            if error.configured != configured
                || error.observed <= configured
                || !unique.contains(&error.asset)
                || error.asset.contains('\0')
            {
                return Err(invalid_environment("artifact.limit"));
            }
            response_limits::reject(
                result,
                &error.limit,
                configured,
                error.observed,
                &error.asset,
            );
            return Ok(());
        }
    };
    if files.len() != unique.len() {
        return Err(invalid_environment("artifact.correlation"));
    }
    let root = destination_root(&base, &result.runtime_id, &result.invocation_id)?;
    for (path, file) in unique.iter().zip(files) {
        if &file.path != path {
            return Err(invalid_environment("artifact.correlation"));
        }
        write_artifact(&root, path, &file.content)?;
    }
    for (artifact, path) in result.artifacts.artifacts.iter_mut().zip(paths) {
        artifact.metadata.insert(
            "openshell.task_path".to_string(),
            Value::String(artifact.path.to_string_lossy().into_owned()),
        );
        artifact.path = root.join(path);
    }
    for telemetry in &mut result.telemetry {
        if telemetry.provider.as_deref() == Some("relay")
            && telemetry
                .uri
                .as_ref()
                .is_some_and(|uri| uri.starts_with('/') || uri.starts_with("file://"))
        {
            let directories: Vec<&Path> = result
                .artifacts
                .artifacts
                .iter()
                .filter(|artifact| matches!(artifact.kind.as_str(), "atif" | "atof"))
                .filter_map(|artifact| artifact.path.parent())
                .collect();
            if let Some(first) = directories.first() {
                let mut common = first.to_path_buf();
                while !directories
                    .iter()
                    .all(|directory| directory.starts_with(&common))
                {
                    if !common.pop() {
                        break;
                    }
                }
                if common.starts_with(&root)
                    && let Some(uri) = telemetry.uri.replace(common.to_string_lossy().into_owned())
                {
                    telemetry
                        .metadata
                        .insert("openshell.task_uri".to_string(), Value::String(uri));
                }
            }
        }
    }
    result.artifacts.root = Some(root);
    Ok(())
}

pub(super) fn is_internal_sdk_artifact(path: &str) -> bool {
    path == ".fabric"
        || path.starts_with(".fabric/")
        || matches!(path, "workspace.patch" | "workspace-status.txt")
}

#[cfg(unix)]
fn child_directory(parent: &File, name: &str) -> std::io::Result<File> {
    use std::os::fd::{AsRawFd, FromRawFd};
    let name = std::ffi::CString::new(name).map_err(|_| std::io::ErrorKind::InvalidInput)?;
    // The parent is an owned directory descriptor and the C string is valid.
    let created = unsafe { libc::mkdirat(parent.as_raw_fd(), name.as_ptr(), 0o700) };
    if created < 0 && std::io::Error::last_os_error().kind() != std::io::ErrorKind::AlreadyExists {
        return Err(std::io::Error::last_os_error());
    }
    let descriptor = unsafe {
        libc::openat(
            parent.as_raw_fd(),
            name.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if descriptor < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // openat returned a new descriptor; this File assumes sole ownership.
    Ok(unsafe { File::from_raw_fd(descriptor) })
}

#[cfg(unix)]
fn open_root(root: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(root)
}

#[cfg(unix)]
fn destination_root(base: &Path, runtime_id: &str, invocation_id: &str) -> Result<PathBuf> {
    std::fs::create_dir_all(base).map_err(|source| FabricError::Write {
        path: base.to_path_buf(),
        source,
    })?;
    let base = base.canonicalize().map_err(|source| FabricError::Read {
        path: base.to_path_buf(),
        source,
    })?;
    let root = open_root(&base).map_err(|source| FabricError::Read {
        path: base.clone(),
        source,
    })?;
    let runtime = child_directory(&root, runtime_id).map_err(|source| FabricError::Write {
        path: base.join(runtime_id),
        source,
    })?;
    child_directory(&runtime, invocation_id).map_err(|source| FabricError::Write {
        path: base.join(runtime_id).join(invocation_id),
        source,
    })?;
    Ok(base.join(runtime_id).join(invocation_id))
}

#[cfg(unix)]
fn write_artifact(root: &Path, path: &str, bytes: &[u8]) -> Result<()> {
    use std::os::fd::{AsRawFd, FromRawFd};
    let mut parent = open_root(root).map_err(|source| FabricError::Read {
        path: root.to_path_buf(),
        source,
    })?;
    let parts: Vec<&str> = path.split('/').collect();
    for part in &parts[..parts.len() - 1] {
        parent = child_directory(&parent, part).map_err(|source| FabricError::Write {
            path: root.join(path),
            source,
        })?;
    }
    let name = std::ffi::CString::new(parts[parts.len() - 1])
        .map_err(|_| invalid_environment("artifact.destination"))?;
    // Resolve and create relative to the held parent; never follow a final symlink.
    let descriptor = unsafe {
        libc::openat(
            parent.as_raw_fd(),
            name.as_ptr(),
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            0o600,
        )
    };
    if descriptor < 0 {
        return Err(FabricError::Write {
            path: root.join(path),
            source: std::io::Error::last_os_error(),
        });
    }
    let mut output = unsafe { File::from_raw_fd(descriptor) };
    output
        .write_all(bytes)
        .map_err(|source| FabricError::Write {
            path: root.join(path),
            source,
        })
}

#[cfg(not(unix))]
fn destination_root(_base: &Path, _runtime_id: &str, _invocation_id: &str) -> Result<PathBuf> {
    Err(invalid_environment("platform"))
}
#[cfg(not(unix))]
fn write_artifact(_root: &Path, _path: &str, _bytes: &[u8]) -> Result<()> {
    Err(invalid_environment("platform"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guest_timeout_preserves_ownership_and_native_cause() {
        for owner in ["adapter", "fabric_runtime"] {
            let details = serde_json::json!({
                "owner": owner, "timeout_seconds": 0.25,
                "cause_code": "kiro_prompt_timeout", "native_code": "acp_prompt_timeout"
            });
            let response = serde_json::from_value(serde_json::json!({
                "status": "rejected", "error": {
                    "code": "timeout", "stage": "invoke", "effects": "unknown",
                    "details": details
                }
            }))
            .unwrap();
            let error =
                command_value(response, AdapterLifecycleOperation::Invoke, "guest").unwrap_err();
            let FabricError::AdapterLifecycleOperation { code, metadata, .. } = error else {
                panic!("expected lifecycle timeout");
            };
            assert_eq!(code, "timeout");
            assert_eq!(serde_json::to_value(metadata).unwrap(), details);
        }
    }

    #[test]
    fn cleaned_up_start_failure_reports_the_adapter_code_and_retryability() {
        for (details, code, retryable) in [
            (
                serde_json::json!({"cause_code": "openclaw_channel_start_timeout", "retryable": true}),
                "openclaw_channel_start_timeout",
                true,
            ),
            (
                serde_json::json!({"cause_code": "openclaw_invalid_configuration", "retryable": false}),
                "openclaw_invalid_configuration",
                false,
            ),
            (
                serde_json::json!({"cause_code": "Not A Code", "retryable": true}),
                "start_failed",
                false,
            ),
        ] {
            let response = serde_json::from_value(serde_json::json!({
                "status": "rejected", "error": {
                    "code": "start_failed", "stage": "start", "effects": "unknown",
                    "details": details
                }
            }))
            .unwrap();
            let error =
                command_value(response, AdapterLifecycleOperation::Start, "guest").unwrap_err();
            let FabricError::AdapterLifecycleOperation {
                code: actual,
                retryable: actual_retryable,
                ..
            } = error
            else {
                panic!("expected lifecycle start failure");
            };
            assert_eq!(actual, code);
            assert_eq!(actual_retryable, retryable);
        }
    }

    #[test]
    fn cleaned_up_start_failure_releases_the_start_reservation() {
        let key = resource_key(&environment()).unwrap();
        set_state(&key, START_KEY, State::Starting);
        let diagnostic: TaskDiagnostic = serde_json::from_value(serde_json::json!({
            "code": "start_failed", "stage": "start", "effects": "unknown",
            "details": {"cause_code": "openclaw_channel_start_timeout", "retryable": true}
        }))
        .unwrap();
        assert!(cleaned_up_start_failure(&diagnostic));
        let error = release_cleaned_up_start(&key, diagnostic);
        assert!(matches!(
            error,
            FabricError::AdapterLifecycleOperation { ref code, retryable: true, .. }
                if code == "openclaw_channel_start_timeout"
        ));
        let bindings = BINDINGS.lock().unwrap();
        assert!(!bindings[&key].contains_key(START_KEY));
        assert!(!bindings[&key].contains_key(UNKNOWN_START_KEY));
        drop(bindings);
        BINDINGS.lock().unwrap().remove(&key);
        let uncaused: TaskDiagnostic = serde_json::from_value(serde_json::json!({
            "code": "start_failed", "stage": "start", "effects": "unknown"
        }))
        .unwrap();
        assert!(!cleaned_up_start_failure(&uncaused));
    }

    fn environment() -> EnvironmentHandle {
        EnvironmentHandle {
            environment_id: new_id("host-environment"),
            provider: "openshell".to_string(),
            control_location: ControlLocation::InEnvControl,
            ownership: EnvironmentOwnership::CallerOwned,
            workspace: Some(PathBuf::from("/sandbox/workspace")),
            artifacts: Some(PathBuf::from("/sandbox/artifacts")),
            env: BTreeMap::new(),
            metadata: BTreeMap::new(),
            connection: BTreeMap::from([
                (
                    "gateway".to_string(),
                    Value::String("https://fixture.invalid".to_string()),
                ),
                ("sandbox_id".to_string(), Value::String(new_id("sandbox"))),
            ]),
        }
    }

    fn server_check(outcome: crate::CheckOutcome) -> crate::CheckReport {
        serde_json::from_value(serde_json::json!({
            "schema_version": "fabric.check/v1alpha1", "scope": "server",
            "runtime_id": null, "requested_level": null, "outcome": outcome,
            "reason_code": null, "completed_at": "2026-11-03T00:00:00Z",
            "elapsed_ms": 0, "server": {"state": "responding"},
            "runtime": null, "checks": []
        }))
        .expect("server report")
    }

    #[test]
    fn startup_wait_uses_the_remaining_allowance() {
        let key = resource_key(&environment()).unwrap();
        let mut calls = 0;
        wait_for_server(&key, Instant::now() + Duration::from_secs(3), |seconds| {
            assert!(seconds > 0.0 && seconds <= 3.0);
            calls += 1;
            Ok(server_check(if calls == 1 {
                crate::CheckOutcome::Unknown
            } else {
                crate::CheckOutcome::Passed
            }))
        })
        .expect("eventually responding server");
        assert_eq!(calls, 2);
    }

    #[test]
    fn startup_wait_allows_slow_provider_round_trips() {
        let key = resource_key(&environment()).unwrap();
        let mut calls = 0;
        wait_for_server(&key, Instant::now() + Duration::from_secs(5), |seconds| {
            calls += 1;
            // A healthy provider needs four seconds for the complete round trip.
            Ok(server_check(if seconds >= 4.0 {
                crate::CheckOutcome::Passed
            } else {
                crate::CheckOutcome::Unknown
            }))
        })
        .expect("allow a healthy provider more than three seconds");
        assert_eq!(calls, 1);
    }

    #[test]
    fn readiness_can_pass_with_less_than_one_second_remaining() {
        let key = resource_key(&environment()).unwrap();
        wait_for_server(&key, Instant::now() + Duration::from_millis(500), |_| {
            Ok(server_check(crate::CheckOutcome::Passed))
        })
        .expect("Start has its own full allowance");
    }

    #[test]
    fn startup_wait_timeout_clears_only_the_provisional_start() {
        for outcome in [
            crate::CheckOutcome::Failed,
            crate::CheckOutcome::Unknown,
            crate::CheckOutcome::Unsupported,
        ] {
            let environment = environment();
            let key = resource_key(&environment).unwrap();
            set_state(&key, START_KEY, State::Starting);
            set_state(&key, "other-runtime", State::Active);
            let started = Instant::now();
            let error = wait_for_server(&key, started + Duration::from_millis(30), |seconds| {
                assert!(seconds > 0.0 && seconds <= 0.03);
                Ok(server_check(outcome))
            })
            .unwrap_err();
            assert!(started.elapsed() < Duration::from_millis(500));
            assert!(
                matches!(error, FabricError::AdapterLifecycleOperation { code, .. } if code == "host_unavailable")
            );
            let bindings = BINDINGS.lock().unwrap();
            let binding = &bindings[&key];
            assert!(!binding.contains_key(START_KEY));
            assert!(!binding.contains_key(UNKNOWN_START_KEY));
            assert_eq!(binding.len(), 1);
            assert!(binding.contains_key("other-runtime"));
            drop(bindings);
            BINDINGS.lock().unwrap().remove(&key);
        }
    }

    #[test]
    fn a_late_passing_server_check_does_not_authorize_start() {
        let key = resource_key(&environment()).unwrap();
        set_state(&key, START_KEY, State::Starting);
        let result = wait_for_server(&key, Instant::now() + Duration::from_millis(20), |_| {
            thread::sleep(Duration::from_millis(30));
            Ok(server_check(crate::CheckOutcome::Passed))
        });
        assert!(result.is_err());
        assert!(!BINDINGS.lock().unwrap()[&key].contains_key(START_KEY));
        BINDINGS.lock().unwrap().remove(&key);
    }

    #[test]
    fn unknown_binding_survives_a_new_host_environment_handle() {
        let original = environment();
        let key = resource_key(&original).expect("resource key");
        let mut rebound = original.clone();
        rebound.environment_id = new_id("reattachment");
        assert_eq!(resource_key(&rebound).expect("rebound resource"), key);
        set_state(&key, "runtime-task", State::Unknown);
        let runtime = RuntimeHandle {
            session_ref: None,
            recovery_warnings: Vec::new(),
            runtime_id: "runtime-task".to_string(),
            runtime_binding: "unused".to_string(),
            agent_name: "echo".to_string(),
            harness: "echo".to_string(),
            adapter_kind: AdapterKind::Python,
            adapter_id: None,
            service_id: None,
            environment: rebound,
        };
        assert!(claim(&runtime, false).is_err());
        assert_eq!(
            claim(&runtime, true)
                .expect("explicit stop of unknown runtime")
                .map(|(key, _)| key),
            Some(key.clone())
        );
        assert!(claim(&runtime, false).is_err());
        BINDINGS.lock().expect("bindings").remove(&key);
    }

    #[test]
    fn runtime_bindings_are_independent_within_one_sandbox() {
        let environment = environment();
        let key = resource_key(&environment).expect("resource key");
        set_state(&key, "runtime-one", State::Active);
        set_state(&key, "runtime-two", State::Active);

        let runtime = |runtime_id: &str| RuntimeHandle {
            session_ref: None,
            recovery_warnings: Vec::new(),
            runtime_id: runtime_id.to_string(),
            runtime_binding: "unused".to_string(),
            agent_name: "echo".to_string(),
            harness: "echo".to_string(),
            adapter_kind: AdapterKind::Python,
            adapter_id: None,
            service_id: None,
            environment: environment.clone(),
        };

        assert_eq!(
            claim(&runtime("runtime-one"), false)
                .expect("first runtime claim")
                .map(|(key, _)| key),
            Some(key.clone())
        );
        assert_eq!(
            claim(&runtime("runtime-two"), false)
                .expect("second runtime claim")
                .map(|(key, _)| key),
            Some(key.clone())
        );
        set_state(&key, "runtime-one", State::Active);
        set_state(&key, "runtime-two", State::Active);
        BINDINGS.lock().expect("bindings").remove(&key);
    }

    #[test]
    fn busy_stop_preserves_an_in_flight_invocation() {
        let environment = environment();
        let key = resource_key(&environment).unwrap();
        let runtime: RuntimeHandle = serde_json::from_value(serde_json::json!({
            "runtime_id": "busy-runtime", "runtime_binding": "unused",
            "agent_name": "echo", "harness": "echo", "adapter_kind": "python",
            "environment": environment
        }))
        .unwrap();
        set_state(&key, &runtime.runtime_id, State::Invoking);
        let error = claim(&runtime, true).expect_err("an in-flight invocation cannot be stopped");
        assert!(
            matches!(error, FabricError::AdapterLifecycleOperation {code, ..} if code == "runtime_busy")
        );
        assert!(BINDINGS.lock().unwrap()[&key][&runtime.runtime_id].state == State::Invoking);
        set_state(&key, &runtime.runtime_id, State::Active);
        assert!(claim(&runtime, false).is_ok());
        BINDINGS.lock().unwrap().remove(&key);
    }

    #[test]
    fn guest_busy_stop_preserves_only_confirmed_no_effect_state() {
        for effects in ["none", "unknown"] {
            for previous in [State::Active, State::Unknown] {
                let environment = environment();
                let key = resource_key(&environment).unwrap();
                let runtime: RuntimeHandle = serde_json::from_value(serde_json::json!({
                    "runtime_id": "busy-runtime", "runtime_binding": "unused",
                    "agent_name": "echo", "harness": "echo", "adapter_kind": "python",
                    "environment": environment
                }))
                .unwrap();
                set_state(&key, &runtime.runtime_id, previous);
                let response: TaskCommandResponse = serde_json::from_value(serde_json::json!({
                    "status": "rejected", "error": {"code": "runtime_busy", "stage": "stop", "effects": effects}
                })).unwrap();
                assert!(stop_with_command(&runtime, |_| Ok(response)).is_err());
                let expected = if effects == "none" {
                    previous
                } else {
                    State::Unknown
                };
                assert!(BINDINGS.lock().unwrap()[&key][&runtime.runtime_id].state == expected);
                BINDINGS.lock().unwrap().remove(&key);
            }
        }
    }

    #[test]
    fn internal_sdk_artifacts_are_not_exported_as_declared_files() {
        assert!(is_internal_sdk_artifact(".fabric/stdout.txt"));
        assert!(is_internal_sdk_artifact(".fabric/relay-config.json"));
        assert!(is_internal_sdk_artifact("workspace.patch"));
        assert!(is_internal_sdk_artifact("workspace-status.txt"));
        assert!(!is_internal_sdk_artifact("echo.json"));
        assert!(!is_internal_sdk_artifact("reports/review.json"));
    }

    #[test]
    fn task_environment_projection_preserves_named_environment_variables() {
        let projected = task_environment_config(
            PathBuf::from("/sandbox/workspace"),
            PathBuf::from("/sandbox/artifacts"),
            &BTreeMap::new(),
            Some(serde_json::json!(["MODEL_API_KEY"])),
        )
        .expect("task environment config");
        let value = serde_json::to_value(projected).expect("serialized task environment");
        assert_eq!(value["env_names"], serde_json::json!(["MODEL_API_KEY"]));
        assert!(value.get("connection").is_none());
    }

    #[test]
    fn sdk_telemetry_reference_keeps_public_fields_and_metadata() {
        let value = serde_json::json!({"provider": "relay", "kind": "trace", "uri": "/sandbox/relay", "trace_id": "trace-1", "metadata": {"relay_enabled": true}});
        let reference: TelemetryRef = serde_json::from_value(value).expect("public SDK telemetry");
        assert_eq!(reference.provider.as_deref(), Some("relay"));
        assert_eq!(reference.uri.as_deref(), Some("/sandbox/relay"));
        assert_eq!(reference.trace_id.as_deref(), Some("trace-1"));
        assert_eq!(reference.metadata["relay_enabled"], Value::Bool(true));
    }

    #[cfg(unix)]
    #[test]
    fn collection_never_creates_directories_through_a_host_symlink() {
        use std::os::unix::fs::symlink;
        let temporary = std::env::temp_dir().join(new_id("artifact-destination-test"));
        let base = temporary.join("host");
        let outside = temporary.join("outside");
        std::fs::create_dir_all(&outside).expect("outside directory");
        let root =
            destination_root(&base, "runtime-task", "invocation-1").expect("destination root");
        symlink(&outside, root.join("escape")).expect("parent symlink");
        assert!(write_artifact(&root, "escape/new/file", b"PRIVATE").is_err());
        assert!(!outside.join("new").exists());
        symlink(&outside, base.join("another-runtime")).expect("runtime symlink");
        assert!(destination_root(&base, "another-runtime", "invocation-2").is_err());
        assert!(!outside.join("invocation-2").exists());
        std::fs::remove_dir_all(temporary).expect("remove fixture");
    }

    #[cfg(unix)]
    #[test]
    fn collected_files_are_exclusive_and_preserve_earlier_results() {
        let temporary = std::env::temp_dir().join(new_id("artifact-exclusive-test"));
        let root =
            destination_root(&temporary, "runtime-task", "invocation-1").expect("destination root");
        write_artifact(&root, "nested/receipt", b"FIRST").expect("write artifact");
        assert!(write_artifact(&root, "nested/receipt", b"SECOND").is_err());
        assert_eq!(
            std::fs::read(root.join("nested/receipt")).expect("read preserved artifact"),
            b"FIRST"
        );
        std::fs::remove_dir_all(temporary).expect("remove fixture");
    }
}

fn sandbox_software(
    environment: &EnvironmentHandle,
) -> Option<crate::provenance::SandboxSoftwareReport> {
    use crate::provenance::*;
    let version = environment
        .metadata
        .get("openshell.gateway_version")?
        .as_str()?
        .to_string();
    let stamp = environment
        .metadata
        .get("openshell.gateway_version_observed_at_millis");
    let original = stamp
        .and_then(Value::as_u64)
        .filter(|millis| *millis <= 253_402_300_799_999);
    let invalid = stamp.is_some() && original.is_none();
    let observed_at = crate::time::rfc3339_millis(
        original
            .and_then(|millis| UNIX_EPOCH.checked_add(Duration::from_millis(millis)))
            .unwrap_or_else(SystemTime::now),
    );
    let source = if original.is_some() {
        "provider:gateway_health"
    } else {
        "host:provider_report_at_runtime_start"
    };
    let observation = |value: String| VersionObservation {
        status: EvidenceStatus::Available,
        value: Some(value),
        source: source.into(),
        origin: EvidenceOrigin::Reported,
        observed_at: observed_at.clone(),
        reason: None,
    };
    let service_version = if invalid {
        VersionObservation {
            status: EvidenceStatus::Unavailable,
            value: None,
            reason: Some("original_capture_time_invalid".into()),
            source: "host:provider_report_at_runtime_start".into(),
            origin: EvidenceOrigin::Reported,
            observed_at: observed_at.clone(),
        }
    } else {
        observation(version)
    };
    Some(SandboxSoftwareReport {
        context_refs: vec![],
        provider: observation("openshell".into()),
        service_version,
    })
}

fn dispatch_execution(
    host: Option<crate::ExecutionEvidence>,
    guest: Option<crate::ExecutionEvidence>,
    sandbox: Option<crate::provenance::SandboxSoftwareReport>,
) -> crate::ExecutionEvidence {
    use crate::provenance::*;
    let mut guest = ExecutionEvidence::receive(
        guest.and_then(|g| serde_json::to_value(g).ok()),
        "guest_sdk",
    );
    if !guest
        .software_environments
        .iter()
        .any(|env| env.participants.iter().any(|p| p == "guest_sdk"))
    {
        guest.append(ExecutionEvidence::gap(
            "guest_sdk",
            "expected_guest_sdk_report_missing",
        ));
    }
    let host = host.unwrap_or_default();
    // This is an exact copy of the request's own forwarded prefix, including
    // capture times and local refs, not an installation merge by equal versions.
    let retained = !host.software_environments.is_empty()
        && guest
            .software_environments
            .starts_with(&host.software_environments)
        && host
            .infrastructure
            .as_ref()
            .is_none_or(|i| guest.infrastructure.as_ref() == Some(i));
    let start = host.software_environments.len();
    let mut result = if retained {
        guest
    } else {
        let mut result = host;
        result.append(guest);
        result
    };
    for env in result.software_environments.iter_mut().skip(start) {
        for participant in &mut env.participants {
            if participant == "core" {
                *participant = "guest_core".into();
            }
        }
    }
    if let Some(mut sandbox) = sandbox {
        sandbox.context_refs = result
            .software_environments
            .iter()
            .skip(start)
            .map(|env| env.context_ref.clone())
            .collect();
        if !sandbox.context_refs.is_empty() {
            let infrastructure = result.infrastructure.get_or_insert_with(Default::default);
            if infrastructure.sandbox.is_some() {
                result.append(ExecutionEvidence::gap(
                    "infrastructure",
                    "conflicting_sandbox_reports",
                ));
            } else {
                infrastructure.sandbox = Some(sandbox);
            }
        }
    }
    ExecutionEvidence::receive(serde_json::to_value(result).ok(), "guest_sdk")
}
