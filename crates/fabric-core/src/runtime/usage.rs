// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opt-in Fabric usage metrics. Never serialize plans, requests, results or diagnostics.

use std::sync::{LazyLock, mpsc};
use std::time::{Duration, Instant, SystemTime};

use reqwest::blocking::Client;
use serde_json::{Value, json};

use super::{RunPlan, RunResult, RunStatus, adapter_id, planned_environment_provider};
use crate::time::rfc3339_millis;
use crate::{FabricError, Result};

const PRODUCTION: &str = "https://events.telemetry.data.nvidia.com/v1.1/events/json";
const UAT: &str = "https://events.telemetry.data-uat.nvidia.com/v1.1/events/json";

// A test destination never grants consent. Reject invalid overrides instead of
// silently sending test data to production.
fn endpoint() -> Option<String> {
    match std::env::var("NEMO_FABRIC_USAGE_ENDPOINT") {
        Err(std::env::VarError::NotPresent) => Some(PRODUCTION.to_owned()),
        Ok(value) if value == "uat" => Some(UAT.to_owned()),
        Ok(value) => {
            let port = value
                .strip_prefix("http://127.0.0.1:")?
                .parse::<u16>()
                .ok()?;
            Some(format!("http://127.0.0.1:{port}/v1.1/events/json"))
        }
        _ => None,
    }
}

pub(super) fn success<T>(_: &T) -> (RunStatus, &'static str) {
    (RunStatus::Succeeded, "none")
}

fn failure_category(code: &str) -> &'static str {
    match code {
        "timeout" | "host_timeout" | "invocation_deadline_elapsed" => "timeout",
        _ => "adapter",
    }
}

pub(super) fn invocation(result: &RunResult) -> (RunStatus, &'static str) {
    let category = match result.status {
        RunStatus::Failed => result
            .error
            .as_ref()
            .map_or("other", |e| failure_category(&e.code)),
        _ => "none",
    };
    (result.status, category)
}

pub(super) fn measure<T>(
    plan: &RunPlan,
    operation: &'static str,
    run: impl FnOnce() -> Result<T>,
    classify: fn(&T) -> (RunStatus, &'static str),
) -> Result<T> {
    if !plan
        .config
        .telemetry
        .as_ref()
        .is_some_and(|t| t.usage_enabled)
    {
        return run();
    }
    let Some(destination) = endpoint() else {
        return run();
    };
    let start = Instant::now();
    let result = run();
    let duration = start.elapsed();
    let (status, category) = match &result {
        Ok(value) => classify(value),
        Err(FabricError::AdapterLifecycleOperation { code, .. }) => {
            (RunStatus::Failed, failure_category(code))
        }
        Err(_) => (RunStatus::Failed, "other"),
    };
    let event = json!({
        "name": "fabric_lifecycle_event",
        "ts": rfc3339_millis(SystemTime::now()),
        "parameters": {
            "nemoSource": "fabric",
            "operation": operation,
            "taskStatus": match status {
                RunStatus::Succeeded => "success",
                RunStatus::Failed => "failure",
                RunStatus::Cancelled => "canceled",
            },
            "durationMs": duration.as_millis().min(i64::MAX as u128) as i64,
            "fabricVersion": crate::version(),
            "adapter": known_adapter(adapter_id(plan).as_deref()),
            "environment": match planned_environment_provider(plan) {
                "local" => "local",
                "openshell" => "openshell",
                _ => "other",
            },
            "errorCategory": category,
        },
    });
    enqueue(
        destination,
        event,
        operation == "stop" || (operation == "start" && result.is_err()),
    );
    result
}

// Only exact first-party IDs are eligible. Never pass through custom IDs.
fn known_adapter(id: Option<&str>) -> &str {
    match id.and_then(|s| s.strip_prefix("nvidia.fabric.")) {
        Some(
            name @ ("claude"
            | "cline"
            | "codex"
            | "droid"
            | "freehand"
            | "hermes"
            | "kilo"
            | "kiro"
            | "langchain.deepagents"
            | "mini-swe-agent"
            | "nooa"
            | "nooa.bench-agent"
            | "openclaw"
            | "opencode"
            | "openhands"
            | "pi"
            | "qwen"
            | "remote-agent"
            | "strands"),
        ) => name,
        _ => "other",
    }
}

fn payload(event: Value) -> Value {
    json!({
        "clientId": "184482118588404",
        "clientType": "Native", "clientVariant": "Release", "clientVer": crate::version(),
        "eventProtocol": "1.6", "eventSchemaVer": "1.14", "eventSysVer": "nemo-telemetry/1.0",
        "cpuArchitecture": std::env::consts::ARCH,
        "browserType": "undefined", "deviceId": "undefined", "deviceMake": "undefined",
        "deviceModel": "undefined", "deviceOS": "undefined", "deviceOSVersion": "undefined",
        "deviceType": "undefined", "externalUserId": "undefined", "idpId": "undefined",
        "integrationId": "undefined", "productName": "undefined", "productVersion": "undefined",
        "sessionId": "undefined", "userId": "undefined",
        "deviceGdprBehOptIn": "None", "deviceGdprFuncOptIn": "None", "deviceGdprTechOptIn": "None",
        "gdprBehOptIn": "None", "gdprFuncOptIn": "None", "gdprTechOptIn": "None",
        "sentTs": rfc3339_millis(SystemTime::now()),
        "events": [event],
    })
}

struct Pending {
    destination: String,
    event: Value,
    done: Option<mpsc::Sender<()>>,
}

// Bound both memory and latency even if the endpoint is unavailable. A single
// worker preserves ordering. No retry, disk persistence or redirects.
static WORKER: LazyLock<mpsc::SyncSender<Pending>> = LazyLock::new(|| {
    let (tx, rx) = mpsc::sync_channel::<Pending>(128);
    let _ = std::thread::Builder::new()
        .name("fabric-usage".into())
        .spawn(move || {
            let Ok(client) = Client::builder()
                .timeout(Duration::from_secs(2))
                .redirect(reqwest::redirect::Policy::none())
                .no_proxy()
                .build()
            else {
                return;
            };
            for item in rx {
                let _ = client
                    .post(item.destination)
                    .header("Content-Type", "application/json")
                    .body(payload(item.event).to_string())
                    .send();
                if let Some(done) = item.done {
                    let _ = done.send(());
                }
            }
        });
    tx
});

fn enqueue(destination: String, event: Value, terminal: bool) {
    let (done, wait) = if terminal {
        let (tx, rx) = mpsc::channel();
        (Some(tx), Some(rx))
    } else {
        (None, None)
    };
    if WORKER
        .try_send(Pending {
            destination,
            event,
            done,
        })
        .is_ok()
        && let Some(wait) = wait
    {
        // Give a short-lived process a bounded opportunity to flush on exit.
        let _ = wait.recv_timeout(Duration::from_millis(250));
    }
}
