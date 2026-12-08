// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Private, per-runtime request reservations and completed invocation results.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::AdapterLifecycleOperation;
use super::{InvocationHandle, RunRequest, RunResult, RuntimeHandle, lifecycle_error};
use crate::Result;

const MAX_RESULT_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Reservation {
    agent_name: String,
    runtime_id: String,
    request_id: String,
    invocation_id: String,
    fingerprint: String,
    #[serde(default)]
    streaming: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_result_bytes: Option<u32>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Finalization {
    agent_name: String,
    runtime_id: String,
    request_id: String,
}

pub(super) enum RequestReservation {
    Cached(Box<RunResult>),
    Pending(PendingReservation),
}

pub(super) struct PendingReservation {
    path: PathBuf,
    dispatched: bool,
}

impl PendingReservation {
    pub(super) fn dispatched(&self) -> bool {
        self.dispatched
    }

    pub(super) fn mark_dispatched(&mut self) {
        self.dispatched = true;
    }
}

impl Drop for PendingReservation {
    fn drop(&mut self) {
        if !self.dispatched {
            // Remove only this undispatched reservation. Other attempts must
            // observe the existing record until its owner removes the record.
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn failure(runtime_id: &str, code: &str) -> crate::FabricError {
    lifecycle_error(
        AdapterLifecycleOperation::Invoke,
        runtime_id,
        code,
        "The invocation record is unavailable or conflicts with this request; do not replay uncertain work.",
        "",
    )
}

fn leaf(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
}

pub(super) fn trusted_ancestry(root: &Path, runtime_id: &str) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        // SAFETY: geteuid has no preconditions or side effects.
        let uid = unsafe { libc::geteuid() };
        for ancestor in root.ancestors() {
            let metadata = fs::symlink_metadata(ancestor)
                .map_err(|_| failure(runtime_id, "result_storage_failed"))?;
            if !metadata.is_dir()
                || !matches!(metadata.uid(), owner if owner == uid || owner == 0)
                || (metadata.mode() & 0o022 != 0 && metadata.mode() & 0o1000 == 0)
            {
                return Err(failure(runtime_id, "result_storage_failed"));
            }
        }
    }
    #[cfg(not(unix))]
    let _ = (root, runtime_id);
    Ok(())
}

fn owned_metadata(metadata: &fs::Metadata, file: bool) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        // SAFETY: geteuid has no preconditions or side effects.
        let forbidden = if file { 0o077 } else { 0o022 };
        metadata.uid() == unsafe { libc::geteuid() } && metadata.mode() & forbidden == 0
    }
    #[cfg(not(unix))]
    {
        let _ = (metadata, file);
        true
    }
}

pub(super) fn create_artifact_root(root: &Path) -> std::io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(root)
}

fn directory(parent: &Path, name: &str, create: bool, runtime_id: &str) -> Result<PathBuf> {
    let path = parent.join(name);
    if create {
        let builder = fs::DirBuilder::new();
        #[cfg(unix)]
        let builder = {
            use std::os::unix::fs::DirBuilderExt;
            let mut builder = builder;
            builder.mode(0o700);
            builder
        };
        if let Err(error) = builder.create(&path)
            && error.kind() != std::io::ErrorKind::AlreadyExists
        {
            return Err(failure(runtime_id, "result_storage_failed"));
        }
    }
    let metadata =
        fs::symlink_metadata(&path).map_err(|_| failure(runtime_id, "result_storage_failed"))?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() || !owned_metadata(&metadata, false)
    {
        return Err(failure(runtime_id, "result_storage_failed"));
    }
    Ok(path)
}

fn runtime_directory(root: &Path, runtime_id: &str, create: bool) -> Result<PathBuf> {
    if !leaf(runtime_id) {
        return Err(failure(runtime_id, "invalid_result_target"));
    }
    if create {
        create_artifact_root(root).map_err(|_| failure(runtime_id, "result_storage_failed"))?;
    }
    let root = fs::canonicalize(root).map_err(|_| failure(runtime_id, "result_storage_failed"))?;
    let fabric = directory(&root, ".fabric", create, runtime_id)?;
    directory(&fabric, runtime_id, create, runtime_id)
}

pub(super) fn host_directory(root: &Path, runtime_id: &str) -> Result<PathBuf> {
    if !leaf(runtime_id) {
        return Err(failure(runtime_id, "invalid_result_target"));
    }
    create_artifact_root(root).map_err(|_| failure(runtime_id, "result_storage_failed"))?;
    let root = fs::canonicalize(root).map_err(|_| failure(runtime_id, "result_storage_failed"))?;
    trusted_ancestry(&root, runtime_id)?;
    let hosts = directory(&root, "hosts", true, runtime_id)?;
    directory(&hosts, runtime_id, true, runtime_id)
}

/// Host records under a root the caller configured. As for results there, the
/// private `.fabric` namespace protects them, not the root's ancestry: the
/// caller chose the root.
pub(super) fn configured_host_directory(root: &Path, runtime_id: &str) -> Result<PathBuf> {
    if !leaf(runtime_id) {
        return Err(failure(runtime_id, "invalid_result_target"));
    }
    create_artifact_root(root).map_err(|_| failure(runtime_id, "result_storage_failed"))?;
    let root = fs::canonicalize(root).map_err(|_| failure(runtime_id, "result_storage_failed"))?;
    let fabric = directory(&root, ".fabric", true, runtime_id)?;
    let hosts = directory(&fabric, "hosts", true, runtime_id)?;
    directory(&hosts, runtime_id, true, runtime_id)
}

pub(super) fn invocation_directory(
    root: &Path,
    runtime_id: &str,
    invocation_id: &str,
) -> Result<PathBuf> {
    if !leaf(invocation_id) {
        return Err(failure(runtime_id, "invalid_result_target"));
    }
    let runtime = runtime_directory(root, runtime_id, true)?;
    directory(&runtime, invocation_id, true, runtime_id)
}

fn options() -> OpenOptions {
    let options = OpenOptions::new();
    #[cfg(unix)]
    let options = {
        use std::os::unix::fs::OpenOptionsExt;
        let mut options = options;
        options
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        options
    };
    options
}

// Preserve the existing allowance for bounded SDK diagnostics. Only an
// explicit larger response budget expands result storage.
fn result_limit(configured: Option<u32>) -> u64 {
    configured
        .map_or(MAX_RESULT_BYTES, u64::from)
        .max(MAX_RESULT_BYTES)
}

fn read<T: serde::de::DeserializeOwned>(path: &Path, runtime_id: &str) -> Result<Option<T>> {
    read_with_limit(path, runtime_id, MAX_RESULT_BYTES)
}

fn read_with_limit<T: serde::de::DeserializeOwned>(
    path: &Path,
    runtime_id: &str,
    limit: u64,
) -> Result<Option<T>> {
    let file = match options().read(true).open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err(failure(runtime_id, "result_storage_failed")),
    };
    let metadata = file
        .metadata()
        .map_err(|_| failure(runtime_id, "result_storage_failed"))?;
    if !metadata.is_file() || metadata.len() > limit || !owned_metadata(&metadata, true) {
        return Err(failure(runtime_id, "result_storage_failed"));
    }
    let mut bytes = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| failure(runtime_id, "result_storage_failed"))?;
    if bytes.len() as u64 > limit {
        return Err(failure(runtime_id, "result_storage_failed"));
    }
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|_| failure(runtime_id, "result_storage_failed"))
}

fn index_name(request_id: &str) -> String {
    format!("{:x}.json", Sha256::digest(request_id.as_bytes()))
}

fn finalization_path(requests: &Path, request_id: &str) -> PathBuf {
    requests.join(format!("{}.finalizing", index_name(request_id)))
}

pub(super) fn begin_finalization(
    root: &Path,
    agent: &str,
    runtime_id: &str,
    request_id: &str,
) -> Result<()> {
    let runtime = runtime_directory(root, runtime_id, true)?;
    let requests = directory(&runtime, "requests", true, runtime_id)?;
    let path = finalization_path(&requests, request_id);
    let marker = Finalization {
        agent_name: agent.into(),
        runtime_id: runtime_id.into(),
        request_id: request_id.into(),
    };
    let bytes = serde_json::to_vec(&marker).map_err(crate::FabricError::SerializeJson)?;
    if bytes.len() as u64 > MAX_RESULT_BYTES {
        return Err(failure(runtime_id, "result_storage_failed"));
    }
    match options().write(true).create_new(true).open(&path) {
        Ok(mut file) => {
            if file
                .write_all(&bytes)
                .and_then(|_| file.sync_all())
                .is_err()
            {
                let _ = fs::remove_file(path);
                return Err(failure(runtime_id, "result_storage_failed"));
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            let existing: Finalization = read(&path, runtime_id)?
                .ok_or_else(|| failure(runtime_id, "result_storage_failed"))?;
            if existing.agent_name != agent
                || existing.runtime_id != runtime_id
                || existing.request_id != request_id
            {
                return Err(failure(runtime_id, "invalid_result_target"));
            }
        }
        Err(_) => return Err(failure(runtime_id, "result_storage_failed")),
    }
    Ok(())
}

fn completed(runtime: &Path, record: &Reservation) -> Result<Option<RunResult>> {
    if let Some(marker) = read::<Finalization>(
        &finalization_path(&runtime.join("requests"), &record.request_id),
        &record.runtime_id,
    )? {
        if marker.agent_name != record.agent_name
            || marker.runtime_id != record.runtime_id
            || marker.request_id != record.request_id
        {
            return Err(failure(&record.runtime_id, "invalid_result_target"));
        }
        // Invocation output alone does not establish one-shot cleanup finality.
        return Ok(None);
    }
    completed_result(runtime, record)
}

fn completed_result(runtime: &Path, record: &Reservation) -> Result<Option<RunResult>> {
    if !leaf(&record.invocation_id) {
        return Err(failure(&record.runtime_id, "invalid_result_target"));
    }
    let invocation = runtime.join(&record.invocation_id);
    if !invocation.exists() {
        return Ok(None);
    }
    let invocation = directory(runtime, &record.invocation_id, false, &record.runtime_id)?;
    let result: Option<RunResult> = read_with_limit(
        &invocation.join("run-result.json"),
        &record.runtime_id,
        result_limit(record.max_result_bytes),
    )?;
    if let Some(result) = &result
        && (result.agent_name != record.agent_name
            || result.runtime_id != record.runtime_id
            || result.request_id != record.request_id
            || result.invocation_id != record.invocation_id)
    {
        return Err(failure(&record.runtime_id, "invalid_result_target"));
    }
    Ok(result)
}

// Runtime startup verifies the same atomic publication needed by reservations.
pub(super) fn check_storage(root: &Path, runtime_id: &str) -> Result<()> {
    let probe = || {
        let runtime = runtime_directory(root, runtime_id, true)?;
        let requests = directory(&runtime, "requests", true, runtime_id)?;
        check_publication(&requests, runtime_id, |source, destination| {
            fs::rename(source, destination)
        })
    };
    probe().map_err(|_| {
        lifecycle_error(
            AdapterLifecycleOperation::Start,
            runtime_id,
            "invocation_storage_unavailable",
            "Invocation storage must allow private files to be written and renamed.",
            "",
        )
    })
}

fn check_publication(
    directory: &Path,
    runtime_id: &str,
    link: impl FnOnce(&Path, &Path) -> std::io::Result<()>,
) -> Result<()> {
    let source = directory.join(super::new_id("storage-probe"));
    let destination = source.with_extension("link");
    let mut file = options()
        .write(true)
        .create_new(true)
        .open(&source)
        .map_err(|_| failure(runtime_id, "result_storage_failed"))?;
    let request = RunRequest::text("storage probe");
    let record = Reservation {
        agent_name: "storage-probe".into(),
        runtime_id: runtime_id.into(),
        request_id: request.request_id.clone(),
        invocation_id: super::new_id("invocation"),
        fingerprint: format!(
            "{:x}",
            Sha256::digest(
                serde_json::to_vec(&request).map_err(crate::FabricError::SerializeJson)?
            )
        ),
        streaming: Some(false),
        max_result_bytes: None,
    };
    let bytes = serde_json::to_vec(&record).map_err(crate::FabricError::SerializeJson)?;
    let result = file.write_all(&bytes).and_then(|()| file.sync_all());
    drop(file);
    let result = result.and_then(|()| link(&source, &destination));
    // Remove only our own probe files. A failed link cannot own the destination.
    if result.is_ok() {
        let _ = fs::remove_file(&destination);
    }
    let _ = fs::remove_file(&source);
    result.map_err(|_| {
        lifecycle_error(
            AdapterLifecycleOperation::Start,
            runtime_id,
            "result_storage_failed",
            "Invocation storage must allow private files to be written and renamed.",
            "",
        )
    })
}

// The caller holds the owning runtime host's invocation lock.
pub(super) fn reserve(
    root: &Path,
    runtime: &RuntimeHandle,
    request: &RunRequest,
    invocation: &InvocationHandle,
    streaming: bool,
    max_result_bytes: Option<u32>,
) -> Result<RequestReservation> {
    let runtime_dir = runtime_directory(root, &runtime.runtime_id, true)?;
    let requests = directory(&runtime_dir, "requests", true, &runtime.runtime_id)?;
    let path = requests.join(index_name(&request.request_id));
    let record = Reservation {
        agent_name: runtime.agent_name.clone(),
        runtime_id: runtime.runtime_id.clone(),
        request_id: request.request_id.clone(),
        invocation_id: invocation.invocation_id.clone(),
        fingerprint: format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(request).map_err(crate::FabricError::SerializeJson)?)
        ),
        streaming: Some(streaming),
        max_result_bytes: max_result_bytes.filter(|limit| u64::from(*limit) > MAX_RESULT_BYTES),
    };
    let bytes = serde_json::to_vec(&record).map_err(crate::FabricError::SerializeJson)?;
    if bytes.len() as u64 > MAX_RESULT_BYTES {
        return Err(failure(&runtime.runtime_id, "result_storage_failed"));
    }
    if let Some(previous) = read::<Reservation>(&path, &runtime.runtime_id)? {
        return cached_reservation(
            &runtime_dir,
            &previous,
            runtime,
            request,
            streaming,
            max_result_bytes,
        )
        .map(|result| RequestReservation::Cached(Box::new(result)));
    }
    let temporary = path.with_extension(format!("{}.tmp", super::new_id("reservation")));
    let mut file = options()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|_| failure(&runtime.runtime_id, "result_storage_failed"))?;
    // The host lock excludes other writers; rename exposes complete JSON to readers.
    let written = file.write_all(&bytes).and_then(|_| file.sync_all());
    drop(file);
    let published = written.and_then(|_| fs::rename(&temporary, &path));
    if published.is_err() {
        let _ = fs::remove_file(&temporary);
        return Err(failure(&runtime.runtime_id, "result_storage_failed"));
    }
    Ok(RequestReservation::Pending(PendingReservation {
        path,
        dispatched: false,
    }))
}

pub(super) fn existing_request(
    root: &Path,
    runtime: &RuntimeHandle,
    request: &RunRequest,
    streaming: bool,
    max_result_bytes: Option<u32>,
) -> Result<Option<RunResult>> {
    let Some((runtime_dir, previous)) = read_reservation(
        root,
        &runtime.agent_name,
        &runtime.runtime_id,
        &request.request_id,
    )?
    else {
        return Ok(None);
    };
    cached_reservation(
        &runtime_dir,
        &previous,
        runtime,
        request,
        streaming,
        max_result_bytes,
    )
    .map(Some)
}

fn cached_reservation(
    runtime_dir: &Path,
    previous: &Reservation,
    runtime: &RuntimeHandle,
    request: &RunRequest,
    streaming: bool,
    max_result_bytes: Option<u32>,
) -> Result<RunResult> {
    let fingerprint = format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(request).map_err(crate::FabricError::SerializeJson)?)
    );
    if previous.agent_name != runtime.agent_name
        || previous.runtime_id != runtime.runtime_id
        || previous.request_id != request.request_id
        || previous.fingerprint != fingerprint
        || previous.streaming != Some(streaming)
        || previous.max_result_bytes
            != max_result_bytes.filter(|limit| u64::from(*limit) > MAX_RESULT_BYTES)
    {
        return Err(failure(&runtime.runtime_id, "request_conflict"));
    }
    let result = completed(runtime_dir, previous)?
        .ok_or_else(|| failure(&runtime.runtime_id, "invocation_pending"))?;
    if streaming {
        return Err(failure(&runtime.runtime_id, "stream_replay_unsupported"));
    }
    Ok(result)
}

pub(super) fn save(root: &Path, result: &RunResult, max_result_bytes: Option<u32>) -> Result<()> {
    let bytes = serde_json::to_vec(result).map_err(crate::FabricError::SerializeJson)?;
    if bytes.len() as u64 > result_limit(max_result_bytes) {
        return Err(failure(&result.runtime_id, "result_storage_failed"));
    }
    let invocation = invocation_directory(root, &result.runtime_id, &result.invocation_id)?;
    let temporary = invocation.join(format!("{}.tmp", super::new_id("result")));
    let mut file: File = options()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|_| failure(&result.runtime_id, "result_storage_failed"))?;
    file.write_all(&bytes)
        .and_then(|_| file.sync_all())
        .and_then(|_| fs::rename(&temporary, invocation.join("run-result.json")))
        .map_err(|_| failure(&result.runtime_id, "result_storage_failed"))?;
    Ok(())
}

pub(super) fn finalize(root: &Path, result: &RunResult) -> Result<()> {
    let runtime = runtime_directory(root, &result.runtime_id, false)?;
    let requests = directory(&runtime, "requests", false, &result.runtime_id)?;
    let record: Reservation = read(
        &requests.join(index_name(&result.request_id)),
        &result.runtime_id,
    )?
    .ok_or_else(|| failure(&result.runtime_id, "invalid_result_target"))?;
    if record.agent_name != result.agent_name
        || record.runtime_id != result.runtime_id
        || record.request_id != result.request_id
        || record.invocation_id != result.invocation_id
    {
        return Err(failure(&result.runtime_id, "invalid_result_target"));
    }
    completed_result(&runtime, &record)?
        .ok_or_else(|| failure(&result.runtime_id, "invalid_result_target"))?;
    begin_finalization(
        root,
        &result.agent_name,
        &result.runtime_id,
        &result.request_id,
    )?;
    save(root, result, record.max_result_bytes)?;
    // Publish cleanup finality only after the replacement result is saved.
    fs::remove_file(finalization_path(&requests, &result.request_id))
        .map_err(|_| failure(&result.runtime_id, "result_storage_failed"))
}

/// Read a saved result. Absence does not establish whether the request ran.
#[doc(hidden)]
pub fn invocation_result(
    root: &Path,
    agent: &str,
    runtime_id: &str,
    request_id: &str,
) -> Result<Option<RunResult>> {
    lookup(root, agent, runtime_id, request_id, true)
}

pub(super) fn unfinalized_result(
    root: &Path,
    agent: &str,
    runtime_id: &str,
    request_id: &str,
) -> Result<Option<RunResult>> {
    lookup(root, agent, runtime_id, request_id, false)
}

fn lookup(
    root: &Path,
    agent: &str,
    runtime_id: &str,
    request_id: &str,
    finalized: bool,
) -> Result<Option<RunResult>> {
    let Some((runtime, record)) = read_reservation(root, agent, runtime_id, request_id)? else {
        return Ok(None);
    };
    if finalized {
        completed(&runtime, &record)
    } else {
        completed_result(&runtime, &record)
    }
}

fn read_reservation(
    root: &Path,
    agent: &str,
    runtime_id: &str,
    request_id: &str,
) -> Result<Option<(PathBuf, Reservation)>> {
    if [request_id, agent]
        .iter()
        .any(|value| value.trim().is_empty() || value.contains('\0'))
    {
        return Err(failure(runtime_id, "invalid_result_target"));
    }
    if !leaf(runtime_id) {
        return Err(failure(runtime_id, "invalid_result_target"));
    }
    let root = match fs::canonicalize(root) {
        Ok(root) => root,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err(failure(runtime_id, "result_storage_failed")),
    };
    let fabric = root.join(".fabric");
    let runtime = fabric.join(runtime_id);
    let requests = runtime.join("requests");
    for path in [&fabric, &runtime, &requests] {
        match fs::symlink_metadata(path) {
            Ok(metadata)
                if metadata.is_dir()
                    && !metadata.file_type().is_symlink()
                    && owned_metadata(&metadata, false) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            _ => return Err(failure(runtime_id, "result_storage_failed")),
        }
    }
    let record: Option<Reservation> = read(&requests.join(index_name(request_id)), runtime_id)?;
    let Some(record) = record else {
        return Ok(None);
    };
    if record.agent_name != agent
        || record.runtime_id != runtime_id
        || record.request_id != request_id
    {
        return Err(failure(runtime_id, "invalid_result_target"));
    }
    Ok(Some((runtime, record)))
}

pub(super) struct InvocationTarget {
    pub(super) handle: InvocationHandle,
    pub(super) result: Option<RunResult>,
}

pub(super) fn invocation_target(
    root: &Path,
    agent: &str,
    runtime_id: &str,
    request_id: &str,
) -> Result<Option<InvocationTarget>> {
    let Some((runtime, record)) = read_reservation(root, agent, runtime_id, request_id)? else {
        return Ok(None);
    };

    let result = completed_result(&runtime, &record)?;
    Ok(Some(InvocationTarget {
        result,
        handle: InvocationHandle {
            invocation_id: record.invocation_id,
            runtime_id: record.runtime_id,
            request_id: record.request_id,
        },
    }))
}

#[cfg(test)]
mod storage_tests {
    use super::*;

    #[test]
    fn storage_probe_checks_publication_and_cleans_up() {
        let root = std::env::temp_dir().join(super::super::new_id("storage-test"));
        fs::create_dir(&root).unwrap();
        check_publication(&root, "r", |source, destination| {
            let record: Reservation = serde_json::from_slice(&fs::read(source)?).unwrap();
            assert_eq!(record.runtime_id, "r");
            assert_eq!(record.fingerprint.len(), 64);
            assert!(record.streaming.is_some());
            fs::rename(source, destination)
        })
        .unwrap();
        assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
        let error = check_publication(&root, "r", |_, _| {
            Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "test filesystem",
            ))
        });
        assert!(error.is_err());
        assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
        fs::remove_dir(root).unwrap();
    }
}

pub(super) fn invocation_handle(
    root: &Path,
    agent: &str,
    runtime_id: &str,
    request_id: &str,
) -> Result<Option<InvocationHandle>> {
    if [request_id, agent]
        .iter()
        .any(|value| value.trim().is_empty() || value.contains('\0'))
    {
        return Err(failure(runtime_id, "invalid_result_target"));
    }
    if !leaf(runtime_id) {
        return Err(failure(runtime_id, "invalid_result_target"));
    }
    let root = match fs::canonicalize(root) {
        Ok(root) => root,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err(failure(runtime_id, "result_storage_failed")),
    };
    let fabric = root.join(".fabric");
    let runtime = fabric.join(runtime_id);
    let requests = runtime.join("requests");
    for path in [&fabric, &runtime, &requests] {
        match fs::symlink_metadata(path) {
            Ok(metadata)
                if metadata.is_dir()
                    && !metadata.file_type().is_symlink()
                    && owned_metadata(&metadata, false) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            _ => return Err(failure(runtime_id, "result_storage_failed")),
        }
    }
    let record: Option<Reservation> = read(&requests.join(index_name(request_id)), runtime_id)?;
    let Some(record) = record else {
        return Ok(None);
    };
    if record.agent_name != agent
        || record.runtime_id != runtime_id
        || record.request_id != request_id
    {
        return Err(failure(runtime_id, "invalid_result_target"));
    }

    Ok(Some(InvocationHandle {
        invocation_id: record.invocation_id,
        runtime_id: record.runtime_id,
        request_id: record.request_id,
    }))
}
