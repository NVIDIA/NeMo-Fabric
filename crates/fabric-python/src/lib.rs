// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python native bindings for NeMo Fabric.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use nemo_fabric_core::{
    AdapterDescriptor, AdapterTargetDescriptor, EnvironmentHandle, EnvironmentReference,
    FabricConfig, FabricError, OpenAiStreamTransport, ResolveContext, RunPlan, RunRequest,
    RuntimeHandle, ServiceHandle, ServiceReference, doctor_plan, inspect_adapter_config,
    resolve_diagnostic_plan_from_config_with_adapter_directories,
    resolve_run_plan_from_config_with_adapter_directories, run_plan,
};
use pyo3::exceptions::{PyException, PyRuntimeError, PyTimeoutError, PyValueError};
use pyo3::prelude::*;

pyo3::create_exception!(
    _native,
    ServiceInUseError,
    PyRuntimeError,
    "Raised when a service release is rejected because runtimes are still active."
);
pyo3::create_exception!(
    _native,
    ResourceObservationUnavailableError,
    PyRuntimeError,
    "Raised when a runtime stopped, is stopping, its adapter host exited, a live process in its tree or the process table cannot be read, or the process tree kept changing during the read."
);
pyo3::create_exception!(
    _native,
    ResourceObservationUnsupportedError,
    PyRuntimeError,
    "Raised when a runtime's adapter kind, environment provider, or operating system has no resource reader."
);

const ADAPTER_PYTHON_ENV: &str = "ADAPTER_PYTHON";
const PYTHON_DATA_PATH_QUERY_TIMEOUT: Duration = Duration::from_secs(5);
const PYTHON_DATA_PATH_QUERY_POLL_INTERVAL: Duration = Duration::from_millis(10);
const PYTHON_DATA_PATH_SCRIPT: &str =
    "import json, sysconfig; print(json.dumps(sysconfig.get_path('data')))";

/// Return the NeMo Fabric core version.
#[pyfunction]
fn version() -> PyResult<String> {
    Ok(nemo_fabric_core::version().to_string())
}

/// Resolve typed config JSON into a runnable plan and return JSON.
#[pyfunction]
#[pyo3(signature = (config_json, base_dir=None))]
fn plan_config(py: Python<'_>, config_json: String, base_dir: Option<String>) -> PyResult<String> {
    let config = parse_config(config_json)?;
    let (context, adapter_directories) = resolve_context(py, base_dir)?;
    let plan = py
        .detach(|| {
            resolve_run_plan_from_config_with_adapter_directories(
                config,
                context,
                &adapter_directories,
            )
        })
        .map_err(to_py_error)?;
    to_json(&plan)
}

/// Inspect supplied host metadata without probing executable adapter locations.
#[pyfunction]
#[pyo3(signature = (config_json, descriptor_json=None, target_descriptor_json=None, diagnostics=true))]
fn inspect_adapter_metadata(
    py: Python<'_>,
    config_json: String,
    descriptor_json: Option<String>,
    target_descriptor_json: Option<String>,
    diagnostics: bool,
) -> PyResult<String> {
    // Only config parse errors are masked: config JSON values can contain credentials.
    let config = parse_config(config_json)
        .map_err(|_| PyRuntimeError::new_err("invalid Fabric configuration"))?;
    let Some(descriptor_json) = descriptor_json else {
        if target_descriptor_json.is_some() {
            return Err(PyRuntimeError::new_err(
                "target metadata requires adapter metadata",
            ));
        }
        py.detach(|| nemo_fabric_core::config::validate_inspection_config(&config))
            .map_err(to_py_error)?;
        return to_json(&());
    };
    let descriptor: AdapterDescriptor = serde_json::from_str(&descriptor_json)
        .map_err(|error| PyRuntimeError::new_err(format!("invalid adapter descriptor: {error}")))?;
    let target: Option<AdapterTargetDescriptor> = target_descriptor_json
        .map(|json| serde_json::from_str(&json))
        .transpose()
        .map_err(|error| PyRuntimeError::new_err(format!("invalid target descriptor: {error}")))?;
    let inspection = py
        .detach(|| inspect_adapter_config(config, &descriptor, target.as_ref(), diagnostics))
        .map_err(to_py_error)?;
    to_json(&inspection)
}

/// Diagnose typed config JSON without installing or running it.
#[pyfunction]
#[pyo3(signature = (config_json, base_dir=None))]
fn doctor_config(
    py: Python<'_>,
    config_json: String,
    base_dir: Option<String>,
) -> PyResult<String> {
    let config = parse_config(config_json)?;
    let (context, adapter_directories) = resolve_context(py, base_dir)?;
    let plan = py
        .detach(|| {
            resolve_diagnostic_plan_from_config_with_adapter_directories(
                config,
                context,
                &adapter_directories,
            )
        })
        .map_err(to_py_error)?;
    to_json(&doctor_plan(&plan))
}

/// Run typed config JSON through its NeMo Fabric adapter and return JSON.
#[pyfunction]
#[pyo3(signature = (config_json, base_dir=None, input_text=None, input_file=None, request_json=None, request_file=None))]
fn run_config(
    py: Python<'_>,
    config_json: String,
    base_dir: Option<String>,
    input_text: Option<String>,
    input_file: Option<String>,
    request_json: Option<String>,
    request_file: Option<String>,
) -> PyResult<String> {
    let config = parse_config(config_json)?;
    let (context, adapter_directories) = resolve_context(py, base_dir)?;
    let plan = py
        .detach(|| {
            resolve_run_plan_from_config_with_adapter_directories(
                config,
                context,
                &adapter_directories,
            )
        })
        .map_err(to_py_error)?;
    let request = match (request_file, request_json, input_file, input_text) {
        (Some(path), None, None, None) => std::fs::read_to_string(PathBuf::from(&path))
            .map_err(|error| PyRuntimeError::new_err(format!("failed to read {path}: {error}")))
            .and_then(parse_run_request)?,
        (None, Some(json), None, None) => parse_run_request(json)?,
        (None, None, Some(path), None) => {
            let input = std::fs::read_to_string(PathBuf::from(&path)).map_err(|error| {
                PyRuntimeError::new_err(format!("failed to read {path}: {error}"))
            })?;
            RunRequest::text(input)
        }
        (None, None, None, Some(text)) => RunRequest::text(text),
        (None, None, None, None) => RunRequest::text(""),
        _ => {
            return Err(PyRuntimeError::new_err(
                "input_text, input_file, request_json, and request_file are mutually exclusive",
            ));
        }
    };
    let result = py
        .detach(|| run_plan(&plan, request))
        .map_err(to_py_error)?;
    to_json(&result)
}

/// Start a runtime for a resolved run plan and return its RuntimeHandle JSON.
#[pyfunction]
fn start_runtime(py: Python<'_>, plan_json: String) -> PyResult<String> {
    let plan = parse_run_plan(plan_json)?;
    let runtime = py
        .detach(|| nemo_fabric_core::start_runtime(&plan))
        .map_err(to_py_error)?;
    to_json(&runtime)
}

/// Prepare a Fabric-owned service and return its ServiceHandle JSON.
#[pyfunction]
fn prepare_service(py: Python<'_>, plan_json: String) -> PyResult<String> {
    let plan = parse_run_plan(plan_json)?;
    let service = py
        .detach(|| nemo_fabric_core::prepare_service(&plan))
        .map_err(to_py_error)?;
    to_json(&service)
}

/// Attach to a caller-owned service and return its ServiceHandle JSON.
#[pyfunction]
fn attach_service(py: Python<'_>, plan_json: String, reference_json: String) -> PyResult<String> {
    let plan = parse_run_plan(plan_json)?;
    let reference = parse_service_reference(reference_json)?;
    let service = py
        .detach(|| nemo_fabric_core::attach_service(&plan, reference))
        .map_err(to_py_error)?;
    to_json(&service)
}

/// Start a runtime connected to a prepared or attached service.
#[pyfunction]
fn start_runtime_with_service(
    py: Python<'_>,
    plan_json: String,
    service_json: String,
) -> PyResult<String> {
    let plan = parse_run_plan(plan_json)?;
    let service = parse_service_handle(service_json)?;
    let runtime = py
        .detach(|| nemo_fabric_core::start_runtime_with_service(&plan, &service))
        .map_err(to_py_error)?;
    to_json(&runtime)
}

/// Release a prepared service or detach from a caller-owned service.
#[pyfunction]
fn release_service(py: Python<'_>, plan_json: String, service_json: String) -> PyResult<String> {
    let plan = parse_run_plan(plan_json)?;
    let service = parse_service_handle(service_json)?;
    let events = py
        .detach(|| nemo_fabric_core::release_service(&plan, &service))
        .map_err(|error| match error {
            FabricError::ServiceInUse { .. } => ServiceInUseError::new_err(error.to_string()),
            error => to_py_error(error),
        })?;
    to_json(&events)
}

/// Resolve or prepare an environment for a run plan and return its EnvironmentHandle JSON.
#[pyfunction]
fn prepare_environment(py: Python<'_>, plan_json: String) -> PyResult<String> {
    let plan = parse_run_plan(plan_json)?;
    let environment = py
        .detach(|| nemo_fabric_core::prepare_environment(&plan))
        .map_err(to_py_error)?;
    to_json(&environment)
}

/// Verify and attach to a caller-owned execution environment.
#[pyfunction]
fn attach_environment(
    py: Python<'_>,
    plan_json: String,
    reference_json: String,
) -> PyResult<String> {
    let plan = parse_run_plan(plan_json)?;
    let reference = parse_environment_reference(reference_json)?;
    let environment = py
        .detach(|| nemo_fabric_core::attach_environment(&plan, &reference))
        .map_err(to_py_error)?;
    to_json(&environment)
}

/// Start a runtime in an explicitly prepared environment.
#[pyfunction]
fn start_runtime_in(
    py: Python<'_>,
    plan_json: String,
    environment_json: String,
) -> PyResult<String> {
    let plan = parse_run_plan(plan_json)?;
    let environment = parse_environment_handle(environment_json)?;
    let runtime = py
        .detach(|| nemo_fabric_core::start_runtime_in(&plan, &environment))
        .map_err(to_py_error)?;
    to_json(&runtime)
}

/// Release or detach an explicitly prepared environment.
#[pyfunction]
fn release_environment(py: Python<'_>, environment_json: String) -> PyResult<()> {
    let environment = parse_environment_handle(environment_json)?;
    py.detach(|| nemo_fabric_core::release_environment(&environment))
        .map_err(to_py_error)
}

/// Control one selected invocation.
#[pyfunction]
#[pyo3(signature = (plan_json, runtime_json, request_json, deadline_millis=None))]
fn cancel_runtime(
    py: Python<'_>,
    plan_json: String,
    runtime_json: String,
    request_json: String,
    deadline_millis: Option<u64>,
) -> PyResult<String> {
    let plan: nemo_fabric_core::RunPlan = serde_json::from_str(&plan_json)
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("Invalid plan"))?;
    let runtime: nemo_fabric_core::RuntimeHandle = serde_json::from_str(&runtime_json)
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("Invalid runtime"))?;
    let request: nemo_fabric_core::CancelRequest = serde_json::from_str(&request_json)
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("Invalid control request"))?;
    to_json(
        &py.detach(|| {
            nemo_fabric_core::runtime::cancel::cancel_runtime_with_deadline(
                &plan,
                &runtime,
                &request,
                deadline_millis,
            )
        })
        .map_err(to_py_error)?,
    )
}

/// Control one invocation over the adapter side channel.
#[pyfunction]
#[pyo3(signature = (plan_json, runtime_json, request_json, deadline_millis=None))]
fn steer_runtime(
    py: Python<'_>,
    plan_json: String,
    runtime_json: String,
    request_json: String,
    deadline_millis: Option<u64>,
) -> PyResult<String> {
    let plan: nemo_fabric_core::RunPlan = serde_json::from_str(&plan_json)
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("Invalid plan"))?;
    let runtime: nemo_fabric_core::RuntimeHandle = serde_json::from_str(&runtime_json)
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("Invalid runtime"))?;
    let request: nemo_fabric_core::SteerRequest = serde_json::from_str(&request_json)
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("Invalid control request"))?;
    to_json(
        &py.detach(|| {
            nemo_fabric_core::runtime::steer::steer_runtime_with_deadline(
                &plan,
                &runtime,
                &request,
                deadline_millis,
            )
        })
        .map_err(to_py_error)?,
    )
}

/// Check health in the selected environment.
#[pyfunction]
fn check_environment(
    py: Python<'_>,
    environment_json: String,
    request_json: String,
) -> PyResult<String> {
    let environment = parse_environment_handle(environment_json)?;
    let request: nemo_fabric_core::CheckRequest = serde_json::from_str(&request_json)
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("The check request is invalid."))?;
    let report = py
        .detach(|| nemo_fabric_core::check_environment(&environment, &request))
        .map_err(to_py_error)?;
    to_json(&report)
}

/// Read a saved result from the configured artifact root.
#[pyfunction]
fn invocation_result(
    py: Python<'_>,
    artifacts: Option<String>,
    agent: String,
    runtime_id: String,
    request_id: String,
) -> PyResult<String> {
    let root = artifacts
        .map(PathBuf::from)
        .map_or_else(nemo_fabric_core::runtime::default_artifact_root, Ok)
        .map_err(to_py_error)?;
    let result = py
        .detach(|| {
            nemo_fabric_core::runtime::invocation_result(&root, &agent, &runtime_id, &request_id)
        })
        .map_err(|_| {
            PyRuntimeError::new_err(
                "The invocation result is unavailable; do not replay uncertain work.",
            )
        })?;
    to_json(&result)
}

/// Mark a local one-shot result as awaiting lifecycle finalization.
#[pyfunction]
fn _begin_run_result(
    py: Python<'_>,
    plan_json: String,
    runtime_json: String,
    request_json: String,
) -> PyResult<()> {
    let plan = parse_run_plan(plan_json)?;
    let runtime = parse_runtime_handle(runtime_json)?;
    let request: RunRequest = serde_json::from_str(&request_json).map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("The invocation request is invalid.")
    })?;
    py.detach(|| nemo_fabric_core::runtime::begin_run_result(&plan, &runtime, &request))
        .map_err(to_py_error)
}

/// Finalize a saved one-shot protocol failure after cleanup.
#[pyfunction]
fn _finish_failed_run_result(
    py: Python<'_>,
    plan_json: String,
    runtime_json: String,
    request_json: String,
    events_json: String,
) -> PyResult<()> {
    let plan = parse_run_plan(plan_json)?;
    let runtime = parse_runtime_handle(runtime_json)?;
    let request: RunRequest = serde_json::from_str(&request_json).map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("The invocation request is invalid.")
    })?;
    let events: Vec<nemo_fabric_core::FabricEvent> = serde_json::from_str(&events_json)
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("The cleanup events are invalid."))?;
    py.detach(|| {
        nemo_fabric_core::runtime::finish_failed_run_result(&plan, &runtime, &request, events)
    })
    .map_err(to_py_error)
}

/// Persist a result after the Python one-shot lifecycle finishes cleanup.
#[pyfunction]
fn _save_run_result(
    py: Python<'_>,
    plan_json: String,
    runtime_json: String,
    result_json: String,
) -> PyResult<()> {
    let plan = parse_run_plan(plan_json)?;
    let runtime = parse_runtime_handle(runtime_json)?;
    let result: nemo_fabric_core::RunResult = serde_json::from_str(&result_json)
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("The completed result is invalid."))?;
    py.detach(|| nemo_fabric_core::runtime::save_run_result(&plan, &runtime, &result))
        .map_err(|_| PyRuntimeError::new_err("The final invocation result could not be saved."))
}

/// Read a saved result through an OpenShell environment.
#[pyfunction]
fn invocation_result_environment(
    py: Python<'_>,
    environment_json: String,
    agent: String,
    runtime_id: String,
    request_id: String,
) -> PyResult<String> {
    let environment = parse_environment_handle(environment_json)?;
    let result = py
        .detach(|| {
            nemo_fabric_core::runtime::invocation_result_environment(
                &environment,
                &agent,
                &runtime_id,
                &request_id,
            )
        })
        .map_err(|error| {
            let failure = PyRuntimeError::new_err(
                "The invocation result is unavailable; do not replay uncertain work.",
            );
            if let FabricError::EnvironmentProviderOperation { code, .. } = error {
                match Python::attach(|py| failure.value(py).setattr("code", code)) {
                    Ok(()) => failure,
                    Err(error) => error,
                }
            } else {
                failure
            }
        })?;
    to_json(&result)
}

/// Read recorded runtime status through an OpenShell environment.
#[pyfunction]
fn runtime_status_environment(
    py: Python<'_>,
    environment_json: String,
    agent: String,
    runtime_id: String,
) -> PyResult<String> {
    let environment = parse_environment_handle(environment_json)?;
    let report = py
        .detach(|| {
            nemo_fabric_core::runtime::runtime_status_environment(&environment, &agent, &runtime_id)
        })
        .map_err(|error| {
            let code = match &error {
                FabricError::EnvironmentProviderOperation { code, .. }
                    if matches!(code.as_str(), "wrong_agent" | "runtime_unavailable") =>
                {
                    code.as_str()
                }
                _ => "status_failed",
            };
            let exception = PyRuntimeError::new_err("The runtime status lookup failed.");
            let _ = exception.value(py).setattr("code", code);
            exception
        })?;
    to_json(&report)
}

/// Check health for a registered service.
#[pyfunction]
fn check_service(py: Python<'_>, service_json: String, request_json: String) -> PyResult<String> {
    let service = parse_service_handle(service_json)?;
    let request: nemo_fabric_core::CheckRequest = serde_json::from_str(&request_json)
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("The check request is invalid."))?;
    let report = py
        .detach(|| nemo_fabric_core::check_service(&service, &request))
        .map_err(to_py_error)?;
    to_json(&report)
}

/// Invoke a previously started runtime and return RunResult JSON.
#[pyfunction]
#[pyo3(signature = (plan_json, runtime_json, request_json, *, timeout_seconds = None, deadline_millis = None))]
fn invoke_runtime(
    py: Python<'_>,
    plan_json: String,
    runtime_json: String,
    request_json: String,
    timeout_seconds: Option<f64>,
    deadline_millis: Option<u64>,
) -> PyResult<String> {
    let started_at = Instant::now();
    let wall_started_at = deadline_millis.map(|_| {
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
    });
    let plan = parse_run_plan(plan_json)?;
    let runtime = parse_runtime_handle(runtime_json)?;
    let request = parse_run_request(request_json)?;
    let result = py
        .detach(|| {
            let timeout_seconds =
                if let Some((deadline, wall_started_at)) = deadline_millis.zip(wall_started_at) {
                    let remaining = Duration::from_millis(deadline)
                        .checked_sub(wall_started_at)
                        .filter(|duration| !duration.is_zero())
                        .ok_or_else(|| FabricError::AdapterLifecycleOperation {
                            operation: "invoke",
                            runtime_id: runtime.runtime_id.clone(),
                            code: "invocation_deadline_elapsed".into(),
                            retryable: false,
                            message: "The deadline expired before the invocation was dispatched."
                                .into(),
                            diagnostics: String::new(),
                            metadata: Default::default(),
                        })?
                        .as_secs_f64();
                    Some(timeout_seconds.map_or(remaining, |timeout| {
                        if remaining < timeout {
                            remaining
                        } else {
                            timeout
                        }
                    }))
                } else {
                    timeout_seconds
                };
            nemo_fabric_core::runtime::invoke_runtime_with_timeout_from(
                &plan,
                &runtime,
                request,
                timeout_seconds,
                started_at,
            )
        })
        .map_err(to_py_error)?;
    to_json(&result)
}

/// Invoke a previously started runtime with native OpenAI streaming.
#[pyfunction]
fn invoke_openai_stream(
    py: Python<'_>,
    plan_json: String,
    runtime_json: String,
    request_json: String,
    transport_json: String,
) -> PyResult<String> {
    let plan = parse_run_plan(plan_json)?;
    let runtime = parse_runtime_handle(runtime_json)?;
    let request = parse_run_request(request_json)?;
    let transport = parse_openai_stream_transport(transport_json)?;
    let result = py
        .detach(|| nemo_fabric_core::invoke_openai_stream(&plan, &runtime, request, transport))
        .map_err(to_py_error)?;
    to_json(&result)
}

/// Stop a previously started runtime and return FabricEvent list JSON.
#[pyfunction]
fn stop_runtime(py: Python<'_>, plan_json: String, runtime_json: String) -> PyResult<String> {
    let plan = parse_run_plan(plan_json)?;
    let runtime = parse_runtime_handle(runtime_json)?;
    let events = py
        .detach(|| nemo_fabric_core::stop_runtime(&plan, &runtime))
        .map_err(to_py_error)?;
    to_json(&events)
}

/// Read a resource snapshot of a started runtime and return RuntimeResourceSnapshot JSON.
#[pyfunction]
fn runtime_resource_snapshot(
    py: Python<'_>,
    plan_json: String,
    runtime_json: String,
) -> PyResult<String> {
    let plan = parse_run_plan(plan_json)?;
    let runtime = parse_runtime_handle(runtime_json)?;
    let snapshot = py
        .detach(|| nemo_fabric_core::runtime_resource_snapshot(&plan, &runtime))
        .map_err(to_py_error)?;
    to_json(&snapshot)
}

/// Recheck the completed result after Python-owned lifecycle cleanup.
#[pyfunction]
#[pyo3(signature = (result_json, max_response_bytes, stop_events_json=None))]
fn finalize_run_result(
    result_json: String,
    max_response_bytes: Option<u32>,
    stop_events_json: Option<String>,
) -> PyResult<String> {
    let mut result: nemo_fabric_core::RunResult = serde_json::from_str(&result_json)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    if let Some(events) = stop_events_json {
        let events = serde_json::from_str(&events)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        result.append_cleanup_events(events);
    }
    if let Some(max_response_bytes) = max_response_bytes {
        result
            .enforce_response_limit(nemo_fabric_core::ResponseLimits {
                max_response_bytes,
                ..Default::default()
            })
            .map_err(to_py_error)?;
    }
    to_json(&result)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(check_environment, m)?)?;
    m.add_function(wrap_pyfunction!(runtime_status_environment, m)?)?;
    m.add_function(wrap_pyfunction!(invocation_result, m)?)?;
    m.add_function(wrap_pyfunction!(_save_run_result, m)?)?;
    m.add_function(wrap_pyfunction!(_finish_failed_run_result, m)?)?;
    m.add_function(wrap_pyfunction!(_begin_run_result, m)?)?;
    m.add_function(wrap_pyfunction!(invocation_result_environment, m)?)?;
    m.add_function(wrap_pyfunction!(check_service, m)?)?;
    m.add("ServiceInUseError", m.py().get_type::<ServiceInUseError>())?;
    m.add(
        "ResourceObservationUnavailableError",
        m.py().get_type::<ResourceObservationUnavailableError>(),
    )?;
    m.add(
        "ResourceObservationUnsupportedError",
        m.py().get_type::<ResourceObservationUnsupportedError>(),
    )?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(finalize_run_result, m)?)?;
    m.add_function(wrap_pyfunction!(plan_config, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_adapter_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(doctor_config, m)?)?;
    m.add_function(wrap_pyfunction!(run_config, m)?)?;
    m.add_function(wrap_pyfunction!(start_runtime, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_environment, m)?)?;
    m.add_function(wrap_pyfunction!(attach_environment, m)?)?;
    m.add_function(wrap_pyfunction!(start_runtime_in, m)?)?;
    m.add_function(wrap_pyfunction!(release_environment, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_service, m)?)?;
    m.add_function(wrap_pyfunction!(attach_service, m)?)?;
    m.add_function(wrap_pyfunction!(start_runtime_with_service, m)?)?;
    m.add_function(wrap_pyfunction!(release_service, m)?)?;
    m.add_function(wrap_pyfunction!(cancel_runtime, m)?)?;
    m.add_function(wrap_pyfunction!(steer_runtime, m)?)?;
    m.add_function(wrap_pyfunction!(invoke_runtime, m)?)?;
    m.add_function(wrap_pyfunction!(invoke_openai_stream, m)?)?;
    m.add_function(wrap_pyfunction!(stop_runtime, m)?)?;
    m.add_function(wrap_pyfunction!(runtime_resource_snapshot, m)?)?;
    Ok(())
}

fn to_json<T>(value: &T) -> PyResult<String>
where
    T: serde::Serialize,
{
    serde_json::to_string_pretty(value).map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

/// Convert JSON-serializable metadata into a Python value.
fn json_value<'py, T: serde::Serialize>(py: Python<'py>, value: &T) -> PyResult<Bound<'py, PyAny>> {
    let encoded =
        serde_json::to_string(value).map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    py.import("json")?.call_method1("loads", (encoded,))
}

fn to_py_error(error: nemo_fabric_core::FabricError) -> PyErr {
    let session_code = match &error {
        FabricError::Session { code, .. } => Some((code.as_str(), false)),
        FabricError::StateInUse { .. } => Some(("state_in_use", true)),
        // Name the cause so callers that keep only codes, such as the runtime
        // server's diagnostics, can tell why local storage was refused.
        FabricError::InvalidConfig { field, .. } if field == "local_storage" => {
            Some(("local_storage_unavailable", false))
        }
        FabricError::AdapterLifecycleOperation { code, .. } if code.starts_with("session_") => {
            Some((code.as_str(), code == "session_busy"))
        }
        _ => None,
    };
    if let Some((code, retryable)) = session_code {
        return Python::attach(|py| {
            let exception = PyRuntimeError::new_err(error.to_string());
            let _ = exception.value(py).setattr("code", code);
            // An adapter's session error keeps the adapter's retryability
            // and metadata.
            if let FabricError::AdapterLifecycleOperation {
                retryable: adapter_retryable,
                metadata,
                ..
            } = &error
            {
                let _ = exception
                    .value(py)
                    .setattr("retryable", retryable || *adapter_retryable);
                if !metadata.is_empty()
                    && let Ok(details) = json_value(py, metadata)
                {
                    let _ = exception.value(py).setattr("details", details);
                }
            } else {
                let _ = exception.value(py).setattr("retryable", retryable);
            }
            exception
        });
    }
    match &error {
        FabricError::AdapterLifecycleOperation {
            code,
            retryable,
            metadata,
            ..
        } if code == "host_timeout" || code == "timeout" => {
            let timeout = PyTimeoutError::new_err(error.to_string());
            Python::attach(|py| {
                let attachment = (|| -> PyResult<()> {
                    timeout.value(py).setattr("retryable", *retryable)?;
                    timeout
                        .value(py)
                        .setattr("details", json_value(py, metadata)?)
                })();
                // Metadata enrichment must not change the timeout classification.
                match attachment {
                    Err(error) if !error.is_instance_of::<PyException>(py) => error,
                    _ => timeout,
                }
            })
        }
        FabricError::ResourceObservationUnavailable { .. } => {
            ResourceObservationUnavailableError::new_err(error.to_string())
        }
        FabricError::ResourceObservationUnsupported { .. } => {
            ResourceObservationUnsupportedError::new_err(error.to_string())
        }
        FabricError::AdapterLifecycleOperation {
            code,
            retryable,
            metadata,
            ..
        } => {
            // Keep the adapter's code, retryability, and metadata for the SDK.
            let py_error = PyRuntimeError::new_err(error.to_string());
            match Python::attach(|py| -> PyResult<()> {
                let value = py_error.value(py);
                value.setattr("code", code)?;
                value.setattr("retryable", *retryable)?;
                if !metadata.is_empty() {
                    value.setattr("details", json_value(py, metadata)?)?;
                }
                Ok(())
            }) {
                Ok(()) => py_error,
                Err(setattr_error) => setattr_error,
            }
        }
        FabricError::RuntimeCleanupPending(context) => {
            let failure = PyRuntimeError::new_err(
                "Runtime cleanup is unconfirmed; retry cleanup_runtime.stop().",
            );
            let encoded = match serde_json::to_string(context.runtime()) {
                Ok(encoded) => encoded,
                Err(_) => {
                    return PyRuntimeError::new_err("Runtime cleanup context is unavailable.");
                }
            };
            match Python::attach(|py| -> PyResult<()> {
                failure.value(py).setattr("code", "cleanup_unconfirmed")?;
                let handle = py.import("json")?.call_method1("loads", (encoded,))?;
                failure
                    .value(py)
                    .setattr("_fabric_cleanup_runtime_handle", handle)
            }) {
                Ok(()) => failure,
                Err(error) => error,
            }
        }
        _ => PyRuntimeError::new_err(error.to_string()),
    }
}

fn resolve_context(
    py: Python<'_>,
    base_dir: Option<String>,
) -> PyResult<(ResolveContext, Vec<PathBuf>)> {
    let base_dir = PathBuf::from(base_dir.unwrap_or_else(|| ".".to_string()));
    let data_path = match discovery_python(&base_dir) {
        Some((python, origin)) => py
            .detach(|| query_python_data_path(&python, &origin))
            .map_err(PyRuntimeError::new_err)?,
        _ => py
            .import("sysconfig")?
            .call_method1("get_path", ("data",))?
            .extract()?,
    };
    // Adapter and target packages publish declarative metadata under the
    // selected interpreter's shared NeMo Fabric data root.
    let installed_descriptors = PathBuf::from(data_path).join("share").join("nemo-fabric");
    Ok((ResolveContext::new(base_dir), vec![installed_descriptors]))
}

fn discovery_python(base_dir: &Path) -> Option<(PathBuf, String)> {
    std::env::var_os(ADAPTER_PYTHON_ENV)
        .filter(|python| !python.is_empty())
        .map(|python| {
            (
                resolve_adapter_python(base_dir, python),
                ADAPTER_PYTHON_ENV.to_string(),
            )
        })
}

fn resolve_adapter_python(base_dir: &Path, adapter_python: OsString) -> PathBuf {
    let adapter_python = PathBuf::from(adapter_python);
    if adapter_python.is_absolute() || adapter_python.components().count() == 1 {
        adapter_python
    } else {
        base_dir.join(adapter_python)
    }
}

fn query_python_data_path(python: &Path, origin: &str) -> Result<String, String> {
    query_python_data_path_with_timeout(python, origin, PYTHON_DATA_PATH_QUERY_TIMEOUT)
}

fn query_python_data_path_with_timeout(
    python: &Path,
    origin: &str,
    timeout: Duration,
) -> Result<String, String> {
    let mut child = Command::new(python)
        .arg("-I")
        .arg("-c")
        .arg(PYTHON_DATA_PATH_SCRIPT)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| {
            format!(
                "failed to query {origin} interpreter `{}` for its data path: {error}",
                python.display()
            )
        })?;
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if Instant::now() < deadline => {
                thread::sleep(PYTHON_DATA_PATH_QUERY_POLL_INTERVAL);
            }
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!(
                    "{origin} interpreter `{}` timed out after {} seconds while reporting its data path",
                    python.display(),
                    timeout.as_secs_f64()
                ));
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!(
                    "failed to wait for {origin} interpreter `{}` while querying its data path: {error}",
                    python.display()
                ));
            }
        }
    }
    let output = child.wait_with_output().map_err(|error| {
        format!(
            "failed to collect {origin} interpreter `{}` data path output: {error}",
            python.display()
        )
    })?;
    if !output.status.success() {
        return Err(format!(
            "{origin} interpreter `{}` could not report its data path: {}",
            python.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let data_path: String = serde_json::from_slice(&output.stdout).map_err(|error| {
        format!(
            "{origin} interpreter `{}` returned an invalid data path: {error}",
            python.display()
        )
    })?;
    if data_path.is_empty() {
        return Err(format!(
            "{origin} interpreter `{}` returned an empty data path",
            python.display()
        ));
    }
    Ok(data_path)
}

#[cfg(all(test, unix))]
mod tests {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::sync::{Mutex, MutexGuard};
    use std::time::{Duration, Instant, SystemTime};

    use super::query_python_data_path_with_timeout;

    // Each test writes a script and then executes it. A child forked by one test
    // inherits the other test's still-open write descriptor, and executing a file
    // that is open for writing fails with ETXTBSY. Serialize the write-then-exec
    // tests so no fork happens while another fixture is being written.
    static EXECUTABLE_FIXTURE_LOCK: Mutex<()> = Mutex::new(());

    fn lock_executable_fixtures() -> MutexGuard<'static, ()> {
        EXECUTABLE_FIXTURE_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[test]
    fn python_data_path_query_uses_isolated_startup() {
        let _fixture_guard = lock_executable_fixtures();
        let test_dir = std::env::temp_dir().join(format!(
            "fabric-python-startup-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&test_dir).unwrap();
        let python = test_dir.join("python");
        fs::write(
            &python,
            "#!/bin/sh\n[ \"$1\" = \"-I\" ] || exit 1\nprintf '\"/fixture/data\"\\n'\n",
        )
        .unwrap();
        fs::set_permissions(&python, fs::Permissions::from_mode(0o700)).unwrap();
        let result = query_python_data_path_with_timeout(
            &python,
            "test interpreter",
            Duration::from_secs(1),
        );
        fs::remove_dir_all(test_dir).unwrap();
        assert_eq!(result.unwrap(), "/fixture/data");
    }

    #[test]
    fn python_data_path_query_times_out() {
        let _fixture_guard = lock_executable_fixtures();
        let unique = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .expect("system clock should be after the Unix epoch")
            .as_nanos();
        let test_dir = std::env::temp_dir().join(format!(
            "nemo-fabric-python-data-path-timeout-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir(&test_dir).expect("temporary test directory should be created");
        let slow_python = test_dir.join("slow-python");
        fs::write(&slow_python, "#!/bin/sh\nwhile :; do :; done\n")
            .expect("slow test executable should be written");
        let mut permissions = fs::metadata(&slow_python)
            .expect("slow test executable metadata should be readable")
            .permissions();
        permissions.set_mode(0o700);
        fs::set_permissions(&slow_python, permissions)
            .expect("slow test executable should be executable");

        let started = Instant::now();
        let error = query_python_data_path_with_timeout(
            &slow_python,
            "ADAPTER_PYTHON",
            Duration::from_millis(50),
        )
        .expect_err("slow data path query should time out");

        assert!(error.contains("timed out after 0.05 seconds"), "{error}");
        assert!(started.elapsed() < Duration::from_secs(1));
        fs::remove_dir_all(test_dir).expect("temporary test directory should be removed");
    }
}

fn parse_config(contents: String) -> PyResult<FabricConfig> {
    serde_json::from_str(&contents).map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

fn parse_run_request(contents: String) -> PyResult<RunRequest> {
    serde_json::from_str(&contents).map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

fn parse_run_plan(contents: String) -> PyResult<RunPlan> {
    serde_json::from_str(&contents).map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

fn parse_environment_handle(contents: String) -> PyResult<EnvironmentHandle> {
    serde_json::from_str(&contents).map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

fn parse_environment_reference(contents: String) -> PyResult<EnvironmentReference> {
    serde_json::from_str(&contents).map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

fn parse_runtime_handle(contents: String) -> PyResult<RuntimeHandle> {
    serde_json::from_str(&contents).map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

fn parse_service_reference(contents: String) -> PyResult<ServiceReference> {
    serde_json::from_str(&contents).map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

fn parse_service_handle(contents: String) -> PyResult<ServiceHandle> {
    serde_json::from_str(&contents).map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

fn parse_openai_stream_transport(contents: String) -> PyResult<OpenAiStreamTransport> {
    serde_json::from_str(&contents).map_err(|error| PyRuntimeError::new_err(error.to_string()))
}
