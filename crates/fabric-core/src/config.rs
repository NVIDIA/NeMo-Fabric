// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! NeMo Fabric config models and loading helpers.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use schemars::{JsonSchema, Schema, SchemaGenerator};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

pub use crate::adapter_contract::{ADAPTER_CONTRACT_VERSION, AdapterExtensionPoint};
use crate::agent_config::project_agent_config;
pub use crate::agent_config::{
    AgentConfig, AgentHarnessConfig, AgentInstructionConfig, AgentInstructionsConfig,
    AgentMcpConfig, AgentMcpServerConfig, AgentModelConfig, AgentRuntimeConfig, AgentSkillConfig,
    AgentToolDefinition, AgentToolsConfig, AgentWorkflowConfig, AgentWorkflowEntrypointConfig,
};
use crate::agent_execution::{AgentRunRequest, AgentRunResult};
use crate::error::{FabricError, Result};

/// Versioned NVIDIA NeMo Fabric agent config.
///
/// NeMo Fabric-owned fields apply uniformly, while adapter-translated fields are
/// validated against the selected adapter descriptor. See the
/// [configuration compatibility matrix](https://github.com/NVIDIA/NeMo-Fabric/blob/main/docs/sdk/python.mdx#normalized-configuration-compatibility).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FabricConfig {
    /// Config schema version.
    pub schema_version: String,
    /// Human-readable metadata.
    pub metadata: MetadataConfig,
    /// Optional direct adapter selection and harness-specific settings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harness: Option<HarnessConfig>,
    /// Optional registered workflow target and construction settings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workflow: Option<WorkflowConfig>,
    /// Optional explicit descriptor discovery paths.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discovery: Option<DiscoveryConfig>,
    /// Named model roles.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub models: BTreeMap<String, ModelConfig>,
    /// Portable agent instructions for the selected harness.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<InstructionsConfig>,
    /// Invocation runtime contract.
    pub runtime: RuntimeConfig,
    /// Environment where the harness or its tools execute.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment: Option<EnvironmentConfig>,
    /// Tool capability configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<ToolsConfig>,
    /// Skill capability configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skills: Option<SkillConfig>,
    /// MCP capability configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mcp: Option<McpConfig>,
    /// Telemetry configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub telemetry: Option<TelemetryConfig>,
    /// Selected software evidence. Omitted defaults on; enabled=false skips all collectors.
    #[serde(default)]
    pub provenance: crate::provenance::ProvenanceConfig,
    /// Invocation stats: omitted means all endpoint groups, explicit null disables.
    #[serde(default = "crate::system_stats::default_system_stats")]
    pub system_stats: Option<crate::system_stats::SystemStatsConfig>,
    /// First-class NeMo Relay integration configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relay: Option<RelayConfig>,
    /// Additive fields not yet recognized by this core version.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// How an instruction value is applied to the selected harness.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InstructionMode {
    /// Replace the harness default instruction value.
    #[default]
    Replace,
    /// Preserve the harness default and append this instruction after it.
    Append,
}

impl InstructionMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Replace => "replace",
            Self::Append => "append",
        }
    }
}

/// One portable instruction value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InstructionConfig {
    /// Instruction text.
    #[schemars(length(min = 1), regex(pattern = r"\S"))]
    pub content: String,
    /// How the instruction is applied.
    #[serde(default)]
    pub mode: InstructionMode,
    /// Additive instruction fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// Harness-neutral agent instruction configuration.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InstructionsConfig {
    /// System instructions for the selected harness.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<InstructionConfig>,
    /// Additive instruction categories.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// Harness-neutral tool capability configuration.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ToolsConfig {
    /// Named tool and tool-group definitions resolved by the selected adapter.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub definitions: BTreeMap<String, ToolDefinitionConfig>,
    /// Adapter-native tool names to expose. `None` preserves the harness default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<Vec<String>>,
    /// Adapter-native tool names to block.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocked: Vec<String>,
    /// Optional normalized pre-tool admission guard.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guard: Option<crate::tool_guard::ToolGuardConfig>,
    /// Additive tool configuration fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// One named normalized tool or tool-group definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ToolDefinitionConfig {
    /// Portable definition category, such as `function` or `function_group`.
    #[schemars(length(min = 1), regex(pattern = r"\S"))]
    pub kind: String,
    /// Adapter-resolved component or factory reference.
    #[schemars(length(min = 1), regex(pattern = r"\S"))]
    pub r#ref: String,
    /// Definition-specific construction settings validated by the adapter descriptor.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub settings: serde_json::Map<String, Value>,
    /// Additive definition fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// Human-readable metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MetadataConfig {
    /// Agent/config name.
    pub name: String,
    /// Optional description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Additive metadata fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// Harness selection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HarnessConfig {
    /// Adapter implementation id.
    pub adapter_id: String,
    /// Selected install or availability strategy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution: Option<ResolutionStrategy>,
    /// Harness-specific settings.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub settings: serde_json::Map<String, Value>,
    /// Additive normalized harness fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// Registered workflow target and immutable construction settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WorkflowConfig {
    /// Registered Adapter Target Descriptor id.
    #[schemars(length(min = 1), regex(pattern = r"\S"))]
    pub target_id: String,
    /// Workflow-specific construction settings.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub settings: serde_json::Map<String, Value>,
    /// Additive workflow fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// Explicit descriptor discovery inputs.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DiscoveryConfig {
    /// Descriptor files or directories, resolved relative to the config base directory.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(schema_with = "discovery_local_paths_schema")]
    pub local_paths: Vec<PathBuf>,
    /// Additive discovery fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

fn discovery_local_paths_schema(generator: &mut SchemaGenerator) -> Schema {
    let mut schema = Vec::<PathBuf>::json_schema(generator);
    schema.insert(
        "items".into(),
        serde_json::json!({
            "type": "string",
            "minLength": 1,
            "pattern": "\\S",
        }),
    );
    schema
}

/// Adapter target categories understood by this Adapter Contract version.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum AdapterTargetType {
    /// A separately registered custom-agent or workflow target.
    Workflow,
}

impl AdapterTargetType {
    /// Stable wire name for this target category.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Workflow => "workflow",
        }
    }
}

/// Adapter-owned workflow entry point supplied by an Adapter Target Descriptor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WorkflowEntrypointConfig {
    /// Adapter-defined entry-point resolution semantics.
    #[schemars(length(min = 1), regex(pattern = r"\S"))]
    pub kind: String,
    /// Adapter-defined workflow reference.
    #[schemars(length(min = 1), regex(pattern = r"\S"))]
    pub r#ref: String,
    /// Additive workflow entry-point fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// Workflow-specific Adapter Target Descriptor fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WorkflowTargetSpec {
    /// Entry point projected southbound to the adapter.
    pub entrypoint: WorkflowEntrypointConfig,
    /// JSON Schema for `FabricConfig.workflow.settings`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings_schema: Option<serde_json::Map<String, Value>>,
    /// Additive workflow target fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// Type-specific Adapter Target Descriptor payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", content = "spec", rename_all = "snake_case")]
pub enum AdapterTarget {
    /// Registered workflow target.
    Workflow(WorkflowTargetSpec),
}

impl AdapterTarget {
    fn target_type(&self) -> AdapterTargetType {
        match self {
            Self::Workflow(_) => AdapterTargetType::Workflow,
        }
    }

    pub(crate) fn workflow(&self) -> &WorkflowTargetSpec {
        match self {
            Self::Workflow(workflow) => workflow,
        }
    }
}

/// Independently registered target implemented by an adapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AdapterTargetDescriptor {
    /// Adapter Contract version shared with Adapter Descriptor.
    #[schemars(schema_with = "adapter_contract_version_schema")]
    pub contract_version: String,
    /// Unique registered target id.
    #[schemars(length(min = 1), regex(pattern = r"\S"))]
    pub id: String,
    /// Adapter implementation selected by this target.
    #[schemars(length(min = 1), regex(pattern = r"\S"))]
    pub adapter_id: String,
    /// Type-specific target fields.
    #[serde(flatten)]
    pub target: AdapterTarget,
    /// Additive target descriptor fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

impl AdapterTargetDescriptor {
    /// Return this target's category.
    pub fn target_type(&self) -> AdapterTargetType {
        self.target.target_type()
    }
}

/// Language-neutral adapter descriptor for a harness integration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AdapterDescriptor {
    /// Adapter descriptor contract version.
    #[schemars(schema_with = "adapter_contract_version_schema")]
    pub contract_version: String,
    /// Unique id for this adapter implementation.
    #[schemars(length(min = 1), regex(pattern = r"\S"))]
    pub adapter_id: String,
    /// Adapter implementation kind.
    pub adapter_kind: AdapterKind,
    /// Registered target categories this adapter can execute.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_types: Vec<AdapterTargetType>,
    /// Generic runner defaults consumed by the selected runtime adapter.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub runner: serde_json::Map<String, Value>,
    /// JSON Schema for adapter-owned `harness.settings`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings_schema: Option<serde_json::Map<String, Value>>,
    /// JSON Schema for static cross-field constraints on the serialized `FabricConfig`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_schema: Option<serde_json::Map<String, Value>>,
    /// JSON Schema applied to every normalized `FabricConfig.models` entry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_schema: Option<serde_json::Map<String, Value>>,
    /// JSON Schema applied to every normalized `FabricConfig.tools.definitions` entry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_definition_schema: Option<serde_json::Map<String, Value>>,
    /// JSON Schemas for adapter-owned `extensions` at southbound block types.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    #[schemars(schema_with = "adapter_extension_schemas_schema")]
    pub extension_schemas: BTreeMap<AdapterExtensionPoint, serde_json::Map<String, Value>>,
    /// Runtime requirements.
    #[serde(default)]
    pub requirements: AdapterRequirements,
    /// NeMo Fabric config areas this adapter consumes or generates.
    #[serde(default)]
    pub config: AdapterConfigSupport,
    /// Qualified normalized tool-admission support.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_guard: Option<crate::tool_guard::ToolGuardSupport>,
    /// Structured skill capabilities. `None` means only `skills.paths` (when
    /// `config.accepts` includes `skills`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skills: Option<AdapterSkillsSupport>,
    /// Telemetry support declared by this adapter.
    #[serde(default)]
    pub telemetry: AdapterTelemetrySupport,
    /// Runtime lifecycle operations supported by this adapter.
    #[serde(default)]
    pub capabilities: RuntimeCapabilities,
    /// Additive adapter descriptor fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

fn adapter_contract_version_schema(generator: &mut SchemaGenerator) -> Schema {
    let mut schema = String::json_schema(generator);
    schema.insert("const".into(), ADAPTER_CONTRACT_VERSION.into());
    schema.insert("minLength".into(), 1.into());
    schema
}

fn adapter_extension_schemas_schema(generator: &mut SchemaGenerator) -> Schema {
    let mut schema =
        BTreeMap::<AdapterExtensionPoint, serde_json::Map<String, Value>>::json_schema(generator);
    schema.insert(
        "propertyNames".into(),
        serde_json::json!({
            "enum": AdapterExtensionPoint::ALL.map(AdapterExtensionPoint::as_str),
        }),
    );
    schema
}

/// Where NeMo Fabric discovered descriptor metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DescriptorSource {
    /// Descriptor bundled with this NeMo Fabric build.
    Bundled,
    /// Descriptor installed as package data in the selected environment.
    InstalledPackage,
    /// Descriptor supplied through `FabricConfig.discovery.local_paths`.
    ExplicitLocal,
}

impl DescriptorSource {
    /// Stable serialized name used in diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bundled => "bundled",
            Self::InstalledPackage => "installed_package",
            Self::ExplicitLocal => "explicit_local",
        }
    }
}

/// One physical source for a discovered descriptor record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DescriptorProvenance {
    /// Discovery provider that found this record.
    pub source: DescriptorSource,
    /// Canonical descriptor path.
    pub path: PathBuf,
    /// Directory used to resolve descriptor-local paths.
    pub root: PathBuf,
}

/// Adapter descriptor selected for a run plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResolvedAdapterDescriptor {
    /// Every semantically identical record discovered for this descriptor.
    #[serde(deserialize_with = "deserialize_non_empty_provenance")]
    #[schemars(length(min = 1))]
    pub provenance: Vec<DescriptorProvenance>,
    /// Adapter-owned compatibility and capability metadata.
    pub descriptor: AdapterDescriptor,
}

impl ResolvedAdapterDescriptor {
    pub(crate) fn primary(&self) -> &DescriptorProvenance {
        self.provenance
            .first()
            .expect("resolved descriptors always retain provenance")
    }
}

/// Adapter target descriptor selected for a run plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResolvedAdapterTargetDescriptor {
    /// Every semantically identical record discovered for this descriptor.
    #[serde(deserialize_with = "deserialize_non_empty_provenance")]
    #[schemars(length(min = 1))]
    pub provenance: Vec<DescriptorProvenance>,
    /// Target-specific resolution and validation metadata.
    pub descriptor: AdapterTargetDescriptor,
}

fn deserialize_non_empty_provenance<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<DescriptorProvenance>, D::Error>
where
    D: Deserializer<'de>,
{
    let provenance = Vec::<DescriptorProvenance>::deserialize(deserializer)?;
    if provenance.is_empty() {
        return Err(D::Error::custom("descriptor provenance must not be empty"));
    }
    Ok(provenance)
}

impl ResolvedAdapterTargetDescriptor {
    pub(crate) fn primary(&self) -> &DescriptorProvenance {
        self.provenance
            .first()
            .expect("resolved descriptors always retain provenance")
    }
}

#[derive(Debug, Clone)]
struct DescriptorRecord<T> {
    provenance: Vec<DescriptorProvenance>,
    descriptor: T,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DescriptorKind {
    Adapter,
    Target,
}

#[derive(Debug, Clone)]
struct DescriptorDiagnostic {
    kind: DescriptorKind,
    id: Option<String>,
    path: PathBuf,
    message: String,
}

#[derive(Debug, Clone, Default)]
struct DescriptorRegistry {
    adapters: BTreeMap<String, Vec<DescriptorRecord<AdapterDescriptor>>>,
    targets: BTreeMap<String, Vec<DescriptorRecord<AdapterTargetDescriptor>>>,
    diagnostics: Vec<DescriptorDiagnostic>,
}

impl DescriptorRegistry {
    fn from_config(
        config: &FabricConfig,
        base_dir: &Path,
        installed_roots: &[PathBuf],
    ) -> Result<Self> {
        let mut registry = Self::default();
        registry.register_path(&repository_adapter_dir(), DescriptorSource::Bundled, false)?;
        for root in installed_roots {
            registry.register_path(root, DescriptorSource::InstalledPackage, false)?;
        }
        for path in config
            .discovery
            .iter()
            .flat_map(|discovery| &discovery.local_paths)
        {
            registry.register_path(
                &resolve_path(base_dir, path),
                DescriptorSource::ExplicitLocal,
                true,
            )?;
        }
        Ok(registry)
    }

    fn register_path(
        &mut self,
        path: &Path,
        source: DescriptorSource,
        required: bool,
    ) -> Result<()> {
        if !path.exists() {
            if required {
                return Err(FabricError::PathNotFound(path.to_path_buf()));
            }
            return Ok(());
        }
        if path.is_dir() {
            return self.register_directory_tree(path, source);
        }
        let Some(kind) = descriptor_kind(path) else {
            return if required {
                invalid_config(
                    "discovery.local_paths",
                    format!(
                        "descriptor file `{}` must end in .fabric-adapter.json or .fabric-target.json",
                        path.display()
                    ),
                )
            } else {
                Ok(())
            };
        };
        self.register_file(path, source, kind);
        Ok(())
    }

    fn register_directory_tree(
        &mut self,
        directory: &Path,
        source: DescriptorSource,
    ) -> Result<()> {
        let entries = fs::read_dir(directory).map_err(|source| FabricError::Read {
            path: directory.to_path_buf(),
            source,
        })?;
        let mut paths = entries
            .map(|entry| {
                let entry = entry.map_err(|source| FabricError::Read {
                    path: directory.to_path_buf(),
                    source,
                })?;
                let file_type = entry.file_type().map_err(|source| FabricError::Read {
                    path: directory.to_path_buf(),
                    source,
                })?;
                Ok((entry.path(), file_type))
            })
            .collect::<Result<Vec<_>>>()?;
        paths.sort_by(|(left, _), (right, _)| left.cmp(right));
        for (path, file_type) in paths {
            if file_type.is_dir() {
                self.register_directory_tree(&path, source)?;
                continue;
            }
            if file_type.is_symlink() && path.is_dir() {
                continue;
            }
            if let Some(kind) = descriptor_kind(&path) {
                self.register_file(&path, source, kind);
            }
        }
        Ok(())
    }

    fn register_file(&mut self, path: &Path, source: DescriptorSource, kind: DescriptorKind) {
        let path = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        let root = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        let provenance = DescriptorProvenance {
            source,
            path: path.clone(),
            root,
        };
        match kind {
            DescriptorKind::Adapter => match load_adapter_descriptor(&path) {
                Ok(descriptor) => {
                    let id = descriptor.adapter_id.clone();
                    Self::insert_record(&mut self.adapters, id, descriptor, provenance);
                }
                Err(error) => self.diagnostics.push(DescriptorDiagnostic {
                    kind,
                    id: read_descriptor_id(&path, "adapter_id"),
                    path,
                    message: error.to_string(),
                }),
            },
            DescriptorKind::Target => match load_adapter_target_descriptor(&path) {
                Ok(descriptor) => {
                    let id = descriptor.id.clone();
                    Self::insert_record(&mut self.targets, id, descriptor, provenance);
                }
                Err(error) => self.diagnostics.push(DescriptorDiagnostic {
                    kind,
                    id: read_descriptor_id(&path, "id"),
                    path,
                    message: error.to_string(),
                }),
            },
        }
    }

    fn insert_record<T: PartialEq>(
        records: &mut BTreeMap<String, Vec<DescriptorRecord<T>>>,
        id: String,
        descriptor: T,
        provenance: DescriptorProvenance,
    ) {
        let candidates = records.entry(id).or_default();
        if let Some(candidate) = candidates
            .iter_mut()
            .find(|candidate| candidate.descriptor == descriptor)
        {
            candidate.provenance.push(provenance);
        } else {
            candidates.push(DescriptorRecord {
                provenance: vec![provenance],
                descriptor,
            });
        }
    }

    fn adapter(&self, adapter_id: &str) -> Result<&DescriptorRecord<AdapterDescriptor>> {
        if let Some(diagnostic) = self.diagnostic(DescriptorKind::Adapter, adapter_id) {
            return Err(FabricError::InvalidAdapterDescriptor {
                path: diagnostic.path.clone(),
                message: diagnostic.message.clone(),
            });
        }
        let Some(candidates) = self.adapters.get(adapter_id) else {
            return Err(FabricError::UnknownAdapter {
                adapter_id: adapter_id.to_string(),
                available: self.adapters.keys().cloned().collect(),
            });
        };
        if candidates.len() != 1 {
            return Err(FabricError::AmbiguousDescriptor {
                descriptor_kind: "adapter",
                id: adapter_id.to_string(),
                paths: descriptor_paths(candidates),
            });
        }
        Ok(&candidates[0])
    }

    fn target(&self, target_id: &str) -> Result<&DescriptorRecord<AdapterTargetDescriptor>> {
        if let Some(diagnostic) = self.diagnostic(DescriptorKind::Target, target_id) {
            return Err(FabricError::InvalidAdapterTargetDescriptor {
                path: diagnostic.path.clone(),
                message: diagnostic.message.clone(),
            });
        }
        let Some(candidates) = self.targets.get(target_id) else {
            return Err(FabricError::UnknownAdapterTarget {
                target_id: target_id.to_string(),
                available: self.targets.keys().cloned().collect(),
            });
        };
        if candidates.len() != 1 {
            return Err(FabricError::AmbiguousDescriptor {
                descriptor_kind: "adapter target",
                id: target_id.to_string(),
                paths: descriptor_paths(candidates),
            });
        }
        Ok(&candidates[0])
    }

    fn diagnostic(&self, kind: DescriptorKind, id: &str) -> Option<&DescriptorDiagnostic> {
        self.diagnostics
            .iter()
            .find(|diagnostic| diagnostic.kind == kind && diagnostic.id.as_deref() == Some(id))
    }
}

fn descriptor_paths<T>(candidates: &[DescriptorRecord<T>]) -> Vec<PathBuf> {
    candidates
        .iter()
        .flat_map(|candidate| candidate.provenance.iter())
        .map(|provenance| provenance.path.clone())
        .collect()
}

fn read_descriptor_id(path: &Path, field: &str) -> Option<String> {
    let raw = fs::read_to_string(path).ok()?;
    let value: Value = serde_json::from_str(&raw).ok()?;
    value.get(field)?.as_str().map(ToString::to_string)
}

fn descriptor_kind(path: &Path) -> Option<DescriptorKind> {
    let name = path.file_name()?.to_str()?;
    if name.ends_with(".fabric-adapter.json") {
        Some(DescriptorKind::Adapter)
    } else if name.ends_with(".fabric-target.json") {
        Some(DescriptorKind::Target)
    } else {
        None
    }
}

fn repository_adapter_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("adapters")
}

/// Adapter install or availability strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ResolutionStrategy {
    /// Harness is already available in the prepared environment.
    Preinstalled,
    /// Environment image already contains the harness and dependencies.
    ImageProvided,
    /// Adapter may install a Python package with pip or uv.
    PipUv,
    /// Adapter may install a Node package.
    Npm,
    /// Adapter may install from source.
    Source,
    /// Adapter connects to an already-running service.
    Service,
    /// Adapter is installed through a harness-native plugin manager.
    NativePlugin,
}

/// Where NeMo Fabric control code runs relative to the environment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ControlLocation {
    /// NeMo Fabric runs on the host/control plane and starts or connects to the harness in the environment.
    ExternalControl,
    /// NeMo Fabric runs inside the prepared environment with the harness.
    InEnvControl,
}

/// Whether NeMo Fabric owns the underlying environment resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EnvironmentOwnership {
    /// The caller or a surrounding system owns the environment resource.
    CallerOwned,
    /// NeMo Fabric created or leased the environment resource and may release it.
    FabricOwned,
}

/// Adapter runtime requirements.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AdapterRequirements {
    /// Required binaries.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub binaries: Vec<String>,
    /// Required environment variables.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub env: Vec<String>,
    /// Required files.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<PathBuf>,
    /// Required services.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub services: Vec<String>,
    /// Required harness plugin hooks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub plugin_hooks: Vec<String>,
    /// Additive requirement fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// Adapter config support.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AdapterConfigSupport {
    /// Normalized NVIDIA NeMo Fabric config areas or policy paths accepted by this adapter.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub accepts: Vec<AdapterConfigField>,
    /// Exact system-instruction modes supported by this adapter.
    ///
    /// An omitted value preserves compatibility with descriptors that predate
    /// mode discovery and means `replace` when `instructions.system` is accepted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1), extend("uniqueItems" = true))]
    pub system_instruction_modes: Option<Vec<InstructionMode>>,
    /// Harness-native files generated by this adapter.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub generates: Vec<PathBuf>,
    /// Additive adapter config-support fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

impl AdapterConfigSupport {
    fn supports_system_instruction_mode(&self, mode: InstructionMode) -> bool {
        if !self
            .accepts
            .contains(&AdapterConfigField::SystemInstructions)
        {
            return false;
        }
        self.system_instruction_modes
            .as_ref()
            .map_or(mode == InstructionMode::Replace, |modes| {
                modes.contains(&mode)
            })
    }

    fn supported_system_instruction_modes(&self) -> Vec<InstructionMode> {
        if !self
            .accepts
            .contains(&AdapterConfigField::SystemInstructions)
        {
            return Vec::new();
        }
        self.system_instruction_modes
            .clone()
            .unwrap_or_else(|| vec![InstructionMode::Replace])
    }
}

/// Structured skill capabilities implemented by an adapter.
///
/// Each sub-block is optional; an omitted block means the adapter does not
/// implement that capability; `null` reads as omitted. A non-null `duplicates`
/// requires a non-null `directory_loading`. The adapter must also accept the
/// `skills` config field in `config.accepts`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[schemars(extend("not" = {
    "required": ["duplicates"],
    "properties": {
        "duplicates": {"type": "object"},
        "directory_loading": {"type": "null"}
    }
}))]
pub struct AdapterSkillsSupport {
    /// Structured `skills.directories` loading.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub directory_loading: Option<SkillDirectoryLoadingSupport>,
    /// Bundled-skill selection through `skills.bundled`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundled: Option<BundledSkillsSupport>,
    /// Duplicate-name policies for `skills.duplicates`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duplicates: Option<SkillDuplicatesSupport>,
    /// Additive skill capability fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// How an adapter loads `skills.directories` entries. Every field is required.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SkillDirectoryLoadingSupport {
    /// Entry kinds the adapter implements. Non-empty and unique.
    #[serde(deserialize_with = "deserialize_supported_skill_entries")]
    #[schemars(length(min = 1), extend("uniqueItems" = true))]
    pub supported_entries: Vec<SkillDirectoryKind>,
    /// File that marks a skill folder. Must be `SKILL.md`.
    #[serde(deserialize_with = "deserialize_skill_file")]
    #[schemars(extend("const" = SKILL_FILE))]
    pub skill_file: String,
    /// How the adapter discovers skills inside a `folder` entry.
    pub discovery: SkillDiscoverySupport,
    /// How the adapter parses each candidate's `SKILL.md`.
    pub parsing: SkillParsingSupport,
    /// Additive directory-loading fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// File that marks a skill folder.
pub const SKILL_FILE: &str = "SKILL.md";

fn deserialize_supported_skill_entries<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<SkillDirectoryKind>, D::Error>
where
    D: Deserializer<'de>,
{
    let entries = Vec::<SkillDirectoryKind>::deserialize(deserializer)?;
    if entries.is_empty() {
        return Err(D::Error::custom(
            "skills.directory_loading.supported_entries must contain at least one entry kind",
        ));
    }
    if has_duplicates(&entries) {
        return Err(D::Error::custom(
            "skills.directory_loading.supported_entries must not contain duplicate entry kinds",
        ));
    }
    Ok(entries)
}

fn deserialize_skill_file<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let skill_file = String::deserialize(deserializer)?;
    if skill_file != SKILL_FILE {
        return Err(D::Error::custom(format!(
            "skills.directory_loading.skill_file must be `{SKILL_FILE}`, found `{skill_file}`"
        )));
    }
    Ok(skill_file)
}

fn has_duplicates<T: PartialEq>(items: &[T]) -> bool {
    items
        .iter()
        .enumerate()
        .any(|(index, item)| items[..index].contains(item))
}

/// How an adapter traverses a `folder` entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SkillDiscoverySupport {
    /// Whether only immediate children or the whole tree is searched.
    pub traversal: SkillTraversal,
    /// Whether discovery continues below a discovered skill folder.
    pub nested_skills: NestedSkills,
    /// Depth bound for discovery. Required: there is no implicit unlimited default.
    pub depth_limit: SkillDepthLimit,
    /// Additive discovery fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// Folder traversal used for skill discovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SkillTraversal {
    /// Search only the folder's immediate children.
    ImmediateChildren,
    /// Search the folder recursively.
    Recursive,
}

/// Discovery behavior below a discovered skill folder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NestedSkills {
    /// Further skills below a discovered skill folder are discovered too.
    Include,
    /// Discovery stops at a skill folder.
    StopAtSkill,
}

/// Depth bound for skill discovery. The supplied folder is depth zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SkillDepthLimit {
    /// One numeric bound; immediate children are depth one.
    Fixed {
        /// Maximum discovery depth, at least one.
        #[schemars(range(min = 1))]
        levels: u32,
    },
    /// No explicit depth cap; exclusions and other constraints still apply.
    NoFixedLimit,
    /// Context-dependent bounds documented and implemented by the adapter.
    AdapterDefined,
}

/// Wire form of [`SkillDepthLimit`]. The public impl first requires an object,
/// since serde would otherwise accept a bare `"no_fixed_limit"` string, and the
/// empty struct variants make serde reject extra keys such as `levels`.
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum SkillDepthLimitWire {
    Fixed {
        #[serde(deserialize_with = "deserialize_depth_levels")]
        levels: u32,
    },
    NoFixedLimit {},
    AdapterDefined {},
}

impl<'de> Deserialize<'de> for SkillDepthLimit {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        if !value.is_object() {
            return Err(D::Error::custom(
                "skills.directory_loading.discovery.depth_limit must be an object with a `kind`",
            ));
        }
        Ok(
            match serde_json::from_value(value).map_err(D::Error::custom)? {
                SkillDepthLimitWire::Fixed { levels } => Self::Fixed { levels },
                SkillDepthLimitWire::NoFixedLimit {} => Self::NoFixedLimit,
                SkillDepthLimitWire::AdapterDefined {} => Self::AdapterDefined,
            },
        )
    }
}

fn deserialize_depth_levels<'de, D>(deserializer: D) -> std::result::Result<u32, D::Error>
where
    D: Deserializer<'de>,
{
    let levels = u32::deserialize(deserializer)?;
    if levels == 0 {
        return Err(D::Error::custom(
            "skills.directory_loading.discovery.depth_limit.levels must be at least 1",
        ));
    }
    Ok(levels)
}

/// How an adapter parses each candidate skill's `SKILL.md`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SkillParsingSupport {
    /// Front-matter fields the loading path requires. May be empty; unique.
    #[serde(deserialize_with = "deserialize_required_frontmatter_fields")]
    #[schemars(inner(length(min = 1), regex(pattern = r"\S")), extend("uniqueItems" = true))]
    pub required_frontmatter_fields: Vec<String>,
    /// Whether a missing name falls back to the skill folder name.
    pub name_fallback: SkillNameFallback,
    /// How front-matter parse errors are handled.
    pub frontmatter_errors: SkillFrontmatterErrors,
    /// Additive parsing fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

fn deserialize_required_frontmatter_fields<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let fields = Vec::<String>::deserialize(deserializer)?;
    if fields.iter().any(|field| field.trim().is_empty()) {
        return Err(D::Error::custom(
            "skills.directory_loading.parsing.required_frontmatter_fields entries must be non-empty strings",
        ));
    }
    if has_duplicates(&fields) {
        return Err(D::Error::custom(
            "skills.directory_loading.parsing.required_frontmatter_fields must not contain duplicates",
        ));
    }
    Ok(fields)
}

/// Name used when a skill's front matter has no `name`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SkillNameFallback {
    /// The skill folder name.
    DirectoryName,
    /// No fallback.
    None,
}

/// Handling of front-matter parse errors in a candidate skill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SkillFrontmatterErrors {
    /// Recover simple `key: value` lines.
    RecoverKeyValue,
    /// A parser-reported failure rejects that candidate.
    Reject,
    /// Documented and implemented by the adapter.
    AdapterDefined,
}

/// Bundled-skill operations implemented by an adapter. Every field is required.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BundledSkillsSupport {
    /// What loads when `skills.bundled` is omitted.
    pub default: BundledSkillsDefault,
    /// Whether `BundledSkills()` (enabled, no lists) is implemented.
    pub supports_enable: bool,
    /// Whether `enabled: false` is implemented.
    pub supports_disable: bool,
    /// Whether `include` (including `[]`) is implemented.
    pub supports_include: bool,
    /// Whether `exclude` (including `[]`) is implemented.
    pub supports_exclude: bool,
    /// Additive bundled-skill fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// What loads when `skills.bundled` is omitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BundledSkillsDefault {
    /// Bundled skills load by default.
    Enabled,
    /// Bundled skills do not load by default.
    Disabled,
    /// The harness ships no bundled skills.
    None,
}

/// Duplicate-name policies implemented by an adapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SkillDuplicatesSupport {
    /// Policies accepted in `skills.duplicates`. Non-empty and unique.
    #[serde(deserialize_with = "deserialize_supported_duplicate_policies")]
    #[schemars(length(min = 1), extend("uniqueItems" = true))]
    pub supported_policies: Vec<SkillDuplicatePolicy>,
    /// Short description of the harness's own handling when `duplicates` is omitted.
    #[serde(
        default,
        deserialize_with = "deserialize_duplicates_native",
        skip_serializing_if = "Option::is_none"
    )]
    #[schemars(length(min = 1), regex(pattern = r"\S"))]
    pub native: Option<String>,
    /// Whether skill names are compared by front matter or by folder name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name_source: Option<SkillNameSource>,
    /// Additive duplicate-handling fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

fn deserialize_duplicates_native<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let native = Option::<String>::deserialize(deserializer)?;
    if native.as_deref().is_some_and(|text| text.trim().is_empty()) {
        return Err(D::Error::custom(
            "skills.duplicates.native must be a non-empty string",
        ));
    }
    Ok(native)
}

fn deserialize_supported_duplicate_policies<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<SkillDuplicatePolicy>, D::Error>
where
    D: Deserializer<'de>,
{
    let policies = Vec::<SkillDuplicatePolicy>::deserialize(deserializer)?;
    if policies.is_empty() {
        return Err(D::Error::custom(
            "skills.duplicates.supported_policies must contain at least one policy",
        ));
    }
    if has_duplicates(&policies) {
        return Err(D::Error::custom(
            "skills.duplicates.supported_policies must not contain duplicate policies",
        ));
    }
    Ok(policies)
}

/// Source of the name compared for duplicate detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SkillNameSource {
    /// The front-matter `name`.
    Frontmatter,
    /// The skill folder name.
    Directory,
}

/// Adapter-translated normalized NVIDIA NeMo Fabric configuration fields.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
pub enum AdapterConfigField {
    /// Normalized model selection and credentials.
    #[serde(rename = "models")]
    Models,
    /// Custom model endpoint.
    #[serde(rename = "models.base_url")]
    ModelBaseUrl,
    /// Model temperature.
    #[serde(rename = "models.temperature")]
    ModelTemperature,
    /// Model nucleus sampling probability.
    #[serde(rename = "models.top_p")]
    ModelTopP,
    /// Maximum model response tokens.
    #[serde(rename = "models.max_tokens")]
    ModelMaxTokens,
    /// Portable system instructions.
    #[serde(rename = "instructions.system")]
    SystemInstructions,
    /// Per-invocation harness turn limit.
    #[serde(rename = "runtime.max_turns")]
    MaxTurns,
    /// Agent-named state folder kept across runtimes.
    #[serde(rename = "runtime.keep_state")]
    KeepState,
    /// Adapter-native tool names to expose.
    #[serde(rename = "tools.enabled")]
    EnabledTools,
    /// Normalized pre-tool admission guard.
    #[serde(rename = "tools.guard")]
    ToolGuard,
    /// Named normalized tool and tool-group definitions.
    #[serde(rename = "tools.definitions")]
    ToolDefinitions,
    /// Adapter-native tool names to block.
    #[serde(rename = "tools.blocked")]
    BlockedTools,
    /// Harness-native MCP servers.
    #[serde(rename = "mcp")]
    Mcp,
    /// OAuth 2.0 authentication for MCP servers.
    #[serde(rename = "mcp.auth.oauth2")]
    McpAuthOauth2,
    /// OAuth 2.0 service-account authentication for MCP servers.
    #[serde(rename = "mcp.auth.service_account")]
    McpAuthServiceAccount,
    /// Per-server MCP tool allowlists and blocklists.
    #[serde(rename = "mcp.tool_filters")]
    McpToolFilters,
    /// Harness-native skills.
    #[serde(rename = "skills")]
    Skills,
}

/// Adapter telemetry support.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AdapterTelemetrySupport {
    /// Provider-specific telemetry capabilities supported by this adapter.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    #[schemars(schema_with = "adapter_telemetry_providers_schema")]
    pub providers: BTreeMap<TelemetryProvider, AdapterTelemetryProviderSupport>,
    /// Additive adapter telemetry fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

fn adapter_telemetry_providers_schema(generator: &mut SchemaGenerator) -> Schema {
    let mut schema =
        BTreeMap::<TelemetryProvider, AdapterTelemetryProviderSupport>::json_schema(generator);
    schema.insert(
        "propertyNames".into(),
        serde_json::json!({
            "enum": TelemetryProvider::ALL.map(TelemetryProvider::as_str),
        }),
    );
    schema
}

/// Telemetry capabilities for one adapter-supported provider.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AdapterTelemetryProviderSupport {
    /// Telemetry outputs the adapter can produce or forward for this provider.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<String>,
    /// Integration modes implemented by the adapter for this provider.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub integration_modes: Vec<String>,
    /// Additive provider capability fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// Source context used when resolving an in-memory NeMo Fabric config.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolveContext {
    /// Base directory used to resolve relative NeMo Fabric paths.
    pub base_dir: PathBuf,
}

impl ResolveContext {
    /// Build a context with an explicit base directory.
    pub fn new(base_dir: impl Into<PathBuf>) -> Self {
        Self {
            base_dir: base_dir.into(),
        }
    }
}

/// Adapter implementation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AdapterKind {
    /// Launch and supervise a persistent adapter process.
    Process,
    /// Connect to a service or HTTP-backed harness.
    Http,
    /// Launch and supervise a persistent Python adapter host.
    Python,
    /// Delegate to a harness-native plugin package.
    NativePlugin,
}

/// Model configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelConfig {
    /// Model provider name.
    pub provider: String,
    /// Provider model identifier.
    pub model: String,
    /// Optional temperature.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// Optional nucleus sampling probability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0))]
    pub top_p: Option<f64>,
    /// Optional maximum number of response tokens.
    #[serde(
        default,
        deserialize_with = "deserialize_optional_max_tokens",
        skip_serializing_if = "Option::is_none"
    )]
    #[schemars(range(min = 1, max = u64::MAX))]
    pub max_tokens: Option<u64>,
    /// Optional environment variable containing an API key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    /// Optional provider endpoint URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    /// Provider-specific settings.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub settings: serde_json::Map<String, Value>,
    /// Additive normalized model fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

fn deserialize_optional_max_tokens<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<u64>, D::Error>
where
    D: Deserializer<'de>,
{
    let Some(value) = Option::<Value>::deserialize(deserializer)? else {
        return Ok(None);
    };
    let Value::Number(number) = value else {
        return Err(D::Error::custom("max_tokens must be an integer"));
    };

    if let Some(value) = number.as_u64() {
        return Ok(Some(value));
    }
    if number.as_i64().is_some_and(|value| value < 0) {
        // Keep invalid negative values representable until validation so callers
        // receive the canonical `models.<role>.max_tokens` field path.
        return Ok(Some(0));
    }
    if let Some(value) = number.as_f64()
        && value.is_finite()
        && value.fract() == 0.0
    {
        if value < 0.0 {
            return Ok(Some(0));
        }
        // u64::MAX rounds to 2^64 as f64, so the strict comparison also rejects
        // floating-point values outside the u64 domain.
        if value < u64::MAX as f64 {
            return Ok(Some(value as u64));
        }
    }

    Err(D::Error::custom(
        "max_tokens must be an integer between 0 and 18446744073709551615",
    ))
}

/// Invocation runtime contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RuntimeConfig {
    /// Input schema label.
    #[serde(default = "default_input_schema")]
    pub input_schema: String,
    /// Output schema label.
    #[serde(default = "default_output_schema")]
    pub output_schema: String,
    /// Artifact directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifacts: Option<PathBuf>,
    /// Maximum duration of one invocation in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("exclusiveMinimum" = 0.0))]
    pub timeout_seconds: Option<f64>,
    /// Response and declared-artifact budgets enforced by the SDK.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_limits: Option<ResponseLimits>,
    /// Maximum number of harness turns within one invocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1, max = u32::MAX))]
    pub max_turns: Option<u32>,
    /// Keep the adapter's native state in a folder named after the agent, so
    /// every runtime of the agent uses the same folder. Requires an artifact
    /// directory and an adapter that accepts `runtime.keep_state`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub keep_state: bool,
    /// Additive normalized runtime fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// Inclusive budgets for a buffered invocation result and declared artifact files.
/// Omitted fields retain the default budget. These limits are owned by the SDK,
/// independently of the harness and execution environment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct ResponseLimits {
    /// Maximum compact UTF-8 JSON bytes in the normalized RunResult.
    #[schemars(range(min = 1))]
    pub max_response_bytes: u32,
    /// Maximum aggregate uncompressed bytes in unique declared artifact files.
    #[schemars(range(min = 1))]
    pub max_artifact_bytes: u32,
    /// Maximum number of unique declared artifact files.
    #[schemars(range(min = 1))]
    pub max_artifact_files: u32,
    /// Maximum uncompressed bytes in one declared artifact file.
    #[schemars(range(min = 1))]
    pub max_artifact_file_bytes: u32,
}

impl Default for ResponseLimits {
    fn default() -> Self {
        Self {
            max_response_bytes: 4 * 1024 * 1024,
            max_artifact_bytes: 2 * 1024 * 1024,
            max_artifact_files: 16,
            max_artifact_file_bytes: 1024 * 1024,
        }
    }
}

impl ResponseLimits {
    // Transport envelopes and compression are implementation details, not extra
    // user budgets. Allow JSON escaping/decimal byte arrays plus bounded metadata.
    pub(crate) fn response_transport_bytes(&self) -> usize {
        (self.max_response_bytes as usize)
            .saturating_mul(6)
            .saturating_add(1024 * 1024)
    }

    pub(crate) fn artifact_transport_bytes(&self) -> usize {
        (self.max_artifact_bytes as usize)
            .saturating_mul(8)
            .saturating_add(self.response_transport_bytes())
    }
}

fn default_input_schema() -> String {
    "text".to_string()
}

fn default_output_schema() -> String {
    "text".to_string()
}

/// Execution environment configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EnvironmentConfig {
    /// Environment provider, for example `local`, `docker`, `opensandbox`, or `k8s`.
    pub provider: String,
    /// Where NeMo Fabric control code runs relative to the environment.
    #[serde(default = "default_control_location")]
    pub control_location: ControlLocation,
    /// Whether NeMo Fabric owns the environment resource.
    #[serde(default = "default_environment_ownership")]
    pub ownership: EnvironmentOwnership,
    /// Workspace path inside or outside the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace: Option<PathBuf>,
    /// Artifact path inside or outside the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifacts: Option<PathBuf>,
    /// Environment variables visible to the harness and its tools.
    ///
    /// Values are serialized into the run plan and can appear wherever configs
    /// or plans are logged or persisted. Prefer `api_key_env`-style
    /// environment-variable-name indirection for credentials.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    #[schemars(schema_with = "environment_variables_schema")]
    pub env: BTreeMap<String, String>,
    /// Names of environment variables visible to the harness and its tools,
    /// with values read from the NeMo Fabric process environment.
    ///
    /// Only the names are serialized into the run plan. NeMo Fabric reads each
    /// value when it starts or invokes the adapter and fails if one is unset.
    /// Values must remain unchanged while a runtime or service is active;
    /// restart the runtime and any associated service to use changed values.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(inner(regex(pattern = r"^[A-Za-z_][A-Za-z0-9_]*$")))]
    pub env_names: Vec<String>,
    /// Provider connection metadata, such as server URL, credential reference, or namespace.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub connection: serde_json::Map<String, Value>,
    /// Consumer-provided environment metadata.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub metadata: serde_json::Map<String, Value>,
    /// Provider-specific settings.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub settings: serde_json::Map<String, Value>,
    /// Additive normalized environment fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

fn environment_variables_schema(generator: &mut SchemaGenerator) -> Schema {
    let mut schema = BTreeMap::<String, String>::json_schema(generator);
    schema.insert(
        "propertyNames".into(),
        serde_json::json!({"pattern": r"\S"}),
    );
    schema
}

fn default_control_location() -> ControlLocation {
    ControlLocation::InEnvControl
}

fn default_environment_ownership() -> EnvironmentOwnership {
    EnvironmentOwnership::CallerOwned
}

/// Skill capability configuration.
///
/// A non-null `directories` requires an empty `paths`, and a non-null
/// `duplicates` requires a non-null `directories`; `null` reads as omitted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema, Default)]
#[schemars(extend("not" = {"anyOf": [
    {
        "required": ["directories", "paths"],
        "properties": {"directories": {"type": "array"}, "paths": {"minItems": 1}}
    },
    {
        "required": ["duplicates"],
        "properties": {"duplicates": {"type": "string"}, "directories": {"type": "null"}}
    }
]}))]
pub struct SkillConfig {
    /// Skill paths resolved relative to the config base directory.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paths: Vec<PathBuf>,
    /// Structured external-skill entries, resolved relative to the config base
    /// directory. Each entry names one skill folder (`skill`) or a folder of
    /// skills (`folder`). Supply only when `paths` is empty; an empty list loads
    /// no external skills. `None` means not set.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_config_skill_directories"
    )]
    pub directories: Option<Vec<SkillDirectory>>,
    /// Bundled-skill selection. `None` preserves the harness default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundled: Option<BundledSkills>,
    /// Policy for two `directories` entries that provide skills with the same
    /// name. Requires `directories`. `None` preserves native handling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duplicates: Option<SkillDuplicatePolicy>,
    /// Additive skill fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// Kind of one structured external-skill entry.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum SkillDirectoryKind {
    /// One skill's folder, which contains `SKILL.md`.
    Skill,
    /// A folder whose skills the adapter discovers.
    Folder,
}

impl SkillDirectoryKind {
    /// Stable wire name for this entry kind.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Skill => "skill",
            Self::Folder => "folder",
        }
    }
}

/// One structured external-skill entry: exactly one of `{"skill": path}` or
/// `{"folder": path}`. The other key may be present only as `null`, which
/// reads as absent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
#[schemars(transform = allow_null_skill_directory_key)]
pub enum SkillDirectory {
    /// One skill's folder; it must contain `SKILL.md`.
    Skill(#[schemars(length(min = 1), regex(pattern = r"\S"))] PathBuf),
    /// A folder of skills discovered by the selected adapter.
    Folder(#[schemars(length(min = 1), regex(pattern = r"\S"))] PathBuf),
}

impl SkillDirectory {
    /// Entry kind.
    pub fn kind(&self) -> SkillDirectoryKind {
        match self {
            Self::Skill(_) => SkillDirectoryKind::Skill,
            Self::Folder(_) => SkillDirectoryKind::Folder,
        }
    }

    /// Configured path.
    pub fn path(&self) -> &Path {
        match self {
            Self::Skill(path) | Self::Folder(path) => path,
        }
    }

    fn with_path(&self, path: PathBuf) -> Self {
        match self {
            Self::Skill(_) => Self::Skill(path),
            Self::Folder(_) => Self::Folder(path),
        }
    }

    /// Parse one entry, reporting failures relative to `field`.
    fn from_value(field: &str, value: Value) -> std::result::Result<Self, String> {
        let Value::Object(mut entry) = value else {
            return Err(format!(
                "{field}: must be an object with exactly one of `skill` or `folder`"
            ));
        };
        if let Some(unknown) = entry
            .keys()
            .find(|key| !matches!(key.as_str(), "skill" | "folder"))
        {
            return Err(format!(
                "{field}: unknown key `{unknown}`; expected exactly one of `skill` or `folder`"
            ));
        }
        // A key set to null is absent, as in the Python bindings.
        entry.retain(|_, path| !path.is_null());
        if entry.len() != 1 {
            let found = if entry.is_empty() { "neither" } else { "both" };
            return Err(format!(
                "{field}: must contain exactly one of `skill` or `folder`, found {found}"
            ));
        }
        let (key, path) = entry.into_iter().next().expect("entry has exactly one key");
        let Value::String(path) = path else {
            return Err(format!("{field}.{key}: must be a string path"));
        };
        if path.trim().is_empty() {
            return Err(format!("{field}.{key}: must be a non-empty path"));
        }
        let path = PathBuf::from(path);
        Ok(if key == "skill" {
            Self::Skill(path)
        } else {
            Self::Folder(path)
        })
    }
}

/// Let each closed `SkillDirectory` variant carry the other key as `null`,
/// matching [`SkillDirectory::from_value`].
fn allow_null_skill_directory_key(schema: &mut schemars::Schema) {
    let Some(variants) = schema.get_mut("oneOf").and_then(Value::as_array_mut) else {
        return;
    };
    for variant in variants {
        let Some(properties) = variant.get_mut("properties").and_then(Value::as_object_mut) else {
            continue;
        };
        let other = if properties.contains_key("skill") {
            "folder"
        } else {
            "skill"
        };
        properties.insert(other.to_string(), serde_json::json!({"type": "null"}));
    }
}

impl<'de> Deserialize<'de> for SkillDirectory {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Self::from_value("skill directory entry", Value::deserialize(deserializer)?)
            .map_err(D::Error::custom)
    }
}

fn deserialize_skill_directories_at<'de, D>(
    deserializer: D,
    field: &str,
) -> std::result::Result<Option<Vec<SkillDirectory>>, D::Error>
where
    D: Deserializer<'de>,
{
    let Some(entries) = Option::<Value>::deserialize(deserializer)? else {
        return Ok(None);
    };
    let Value::Array(entries) = entries else {
        return Err(D::Error::custom(format!(
            "{field}: must be a list of skill directory entries"
        )));
    };
    entries
        .into_iter()
        .enumerate()
        .map(|(index, entry)| SkillDirectory::from_value(&format!("{field}[{index}]"), entry))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map(Some)
        .map_err(D::Error::custom)
}

fn deserialize_config_skill_directories<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<Vec<SkillDirectory>>, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_skill_directories_at(deserializer, "skills.directories")
}

pub(crate) fn deserialize_agent_skill_directories<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<Vec<SkillDirectory>>, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_skill_directories_at(deserializer, "agent_config.skills.directories")
}

/// Bundled-skill selection.
///
/// `include` and `exclude` are mutually exclusive, and neither may be combined
/// with `enabled: false`; a `null` list reads as omitted. An empty `include`
/// selects no bundled skills; an empty `exclude` selects all of them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(extend("not" = {"anyOf": [
    {
        "required": ["include", "exclude"],
        "properties": {"include": {"type": "array"}, "exclude": {"type": "array"}}
    },
    {
        "required": ["enabled", "include"],
        "properties": {"enabled": {"const": false}, "include": {"type": "array"}}
    },
    {
        "required": ["enabled", "exclude"],
        "properties": {"enabled": {"const": false}, "exclude": {"type": "array"}}
    }
]}))]
pub struct BundledSkills {
    /// Whether bundled skills load at all.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Load only these bundled skills. `None` and `[]` differ.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(inner(length(min = 1), regex(pattern = r"\S")))]
    pub include: Option<Vec<String>>,
    /// Load every bundled skill except these. `None` and `[]` differ.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(inner(length(min = 1), regex(pattern = r"\S")))]
    pub exclude: Option<Vec<String>>,
}

impl Default for BundledSkills {
    fn default() -> Self {
        Self {
            enabled: true,
            include: None,
            exclude: None,
        }
    }
}

/// How two `skills.directories` entries that provide the same skill name resolve.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum SkillDuplicatePolicy {
    /// Start fails, naming both entries.
    Reject,
    /// The later entry's skill loads.
    LastWins,
    /// The earlier entry's skill loads.
    FirstWins,
}

impl SkillDuplicatePolicy {
    /// Stable wire name for this policy.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Reject => "reject",
            Self::LastWins => "last_wins",
            Self::FirstWins => "first_wins",
        }
    }
}

/// MCP capability configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema, Default)]
pub struct McpConfig {
    /// Named MCP servers.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub servers: BTreeMap<String, McpServerConfig>,
    /// Additive MCP fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// MCP server transport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum McpTransport {
    /// Standard input/output transport.
    Stdio,
    /// Server-Sent Events transport.
    Sse,
    /// Streamable HTTP transport.
    StreamableHttp,
}

impl McpTransport {
    /// Return the stable configuration value for this transport.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stdio => "stdio",
            Self::Sse => "sse",
            Self::StreamableHttp => "streamable-http",
        }
    }
}

/// OAuth client authentication method used at the token endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OAuthTokenEndpointAuthMethod {
    /// Public client without a client secret.
    None,
    /// Send the client secret in the token request body.
    ClientSecretPost,
    /// Send the client credentials with HTTP Basic authentication.
    ClientSecretBasic,
}

fn default_true() -> bool {
    true
}

fn is_true(value: &bool) -> bool {
    *value
}

fn default_mcp_oauth_timeout_seconds() -> u64 {
    300
}

fn is_default_mcp_oauth_timeout_seconds(value: &u64) -> bool {
    *value == default_mcp_oauth_timeout_seconds()
}

fn default_mcp_token_cache_buffer_seconds() -> u64 {
    300
}

fn is_default_mcp_token_cache_buffer_seconds(value: &u64) -> bool {
    *value == default_mcp_token_cache_buffer_seconds()
}

/// MCP server authentication configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum McpAuthenticationConfig {
    /// OAuth 2.0 authorization-code authentication.
    #[serde(rename = "oauth2")]
    OAuth2 {
        /// Pre-registered OAuth client identifier. Omit to allow dynamic registration.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        client_id: Option<String>,
        /// Environment variable containing the OAuth client secret.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        client_secret_env: Option<String>,
        /// OAuth scopes requested by the MCP client.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        scopes: Vec<String>,
        /// OAuth callback URI for clients that require a pre-registered redirect URI.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        redirect_uri: Option<String>,
        /// Whether the client may register dynamically when `client_id` is omitted.
        #[serde(default = "default_true", skip_serializing_if = "is_true")]
        enable_dynamic_registration: bool,
        /// Client name advertised during dynamic registration.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        client_name: Option<String>,
        /// Client authentication method used at the token endpoint.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        token_endpoint_auth_method: Option<OAuthTokenEndpointAuthMethod>,
        /// Maximum time to wait for interactive authorization.
        #[serde(
            default = "default_mcp_oauth_timeout_seconds",
            skip_serializing_if = "is_default_mcp_oauth_timeout_seconds"
        )]
        #[schemars(range(min = 1))]
        authorization_timeout_seconds: u64,
    },
    /// OAuth 2.0 client-credentials authentication for headless workloads.
    ServiceAccount {
        /// OAuth client identifier.
        client_id: String,
        /// Environment variable containing the OAuth client secret.
        client_secret_env: String,
        /// OAuth token endpoint.
        token_url: String,
        /// OAuth scopes requested by the MCP client.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        scopes: Vec<String>,
        /// Client authentication method used at the token endpoint.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        token_endpoint_auth_method: Option<OAuthTokenEndpointAuthMethod>,
        /// Refresh the cached token this many seconds before expiry.
        #[serde(
            default = "default_mcp_token_cache_buffer_seconds",
            skip_serializing_if = "is_default_mcp_token_cache_buffer_seconds"
        )]
        token_cache_buffer_seconds: u64,
    },
}

/// MCP server configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct McpServerConfig {
    /// MCP transport.
    pub transport: McpTransport,
    /// MCP server URL or process command (when transport=stdio), depending on transport.
    pub url: String,
    /// Command-line arguments passed to an MCP stdio server process.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    /// Environment variables passed to an MCP stdio server process.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    /// Authentication used by an HTTP MCP server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authentication: Option<McpAuthenticationConfig>,
    /// How NeMo Fabric exposes the MCP capability to the harness.
    pub exposure: McpExposure,
    /// MCP tool names to expose. `None` exposes every tool discovered from the server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_tools: Option<Vec<String>>,
    /// MCP tool names to block after applying the optional allowlist.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocked_tools: Vec<String>,
    /// Additive MCP server fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
    /// HTTP headers passed to an MCP server when transport is `sse` or `streamable-http`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub custom_headers: BTreeMap<String, String>,
}

/// MCP exposure strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum McpExposure {
    /// Map into harness-native MCP config through the selected adapter.
    HarnessNative,
    /// NeMo Fabric manages MCP and exposes basic tools/actions.
    FabricManaged,
}

/// Telemetry configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TelemetryConfig {
    /// Telemetry providers enabled for this run.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub providers: BTreeMap<TelemetryProvider, TelemetryProviderConfig>,
    /// Additive telemetry fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// Provider-specific telemetry configuration.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TelemetryProviderConfig {
    /// Provider-specific pass-through config.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config: Option<Value>,
    /// Additive provider fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// NeMo Relay integration configuration.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RelayConfig {
    /// Optional project name for Relay backends.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// Optional Relay output directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_dir: Option<PathBuf>,
    /// Relay observability component configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observability: Option<RelayObservabilityConfig>,
    /// Additional Relay plugin components.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<RelayComponentConfig>,
    /// Relay plugin validation policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy: Option<RelayConfigPolicy>,
    /// Additive Relay fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// Generic NeMo Relay plugin component configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RelayComponentConfig {
    /// Registered Relay plugin kind.
    pub kind: String,
    /// Whether this Relay component should be activated.
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    /// Component-local Relay plugin config.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub config: BTreeMap<String, Value>,
    /// Additive component fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// NeMo Relay observability component configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RelayObservabilityConfig {
    /// Relay observability config version.
    #[serde(
        default = "default_relay_observability_version",
        deserialize_with = "deserialize_relay_observability_version"
    )]
    #[schemars(schema_with = "relay_observability_version_schema")]
    pub version: u32,
    /// ATOF export configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atof: Option<RelayAtofConfig>,
    /// ATIF export configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atif: Option<RelayAtifConfig>,
    /// OpenTelemetry and OpenInference export configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opentelemetry: Option<RelayOpenTelemetryConfig>,
    /// Relay config validation policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy: Option<RelayConfigPolicy>,
    /// Retain complete sanitized request data on LLM start events.
    #[serde(default)]
    pub enable_full_payloads: bool,
    /// Additive observability fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

impl Default for RelayObservabilityConfig {
    fn default() -> Self {
        Self {
            version: default_relay_observability_version(),
            atof: None,
            atif: None,
            opentelemetry: None,
            policy: None,
            enable_full_payloads: false,
            extensions: BTreeMap::new(),
        }
    }
}

/// Relay ATOF export configuration.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RelayAtofConfig {
    /// Whether ATOF export is enabled.
    #[serde(default)]
    pub enabled: bool,
    /// ATOF file and stream sinks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sinks: Vec<RelayAtofSinkConfig>,
    /// Additive ATOF fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// Relay ATOF sink configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RelayAtofSinkConfig {
    /// Write ATOF records to a local file.
    File {
        /// Directory used for ATOF files.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_directory: Option<PathBuf>,
        /// ATOF file name.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        filename: Option<String>,
        /// File write mode.
        #[serde(default)]
        mode: RelayAtofMode,
        /// Additive file sink fields.
        #[serde(default, flatten)]
        extensions: BTreeMap<String, Value>,
    },
    /// Send ATOF records to a remote stream.
    Stream {
        /// Stream URL.
        url: String,
        /// Stream transport.
        #[serde(default)]
        transport: RelayAtofStreamTransport,
        /// Static stream headers.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        headers: BTreeMap<String, String>,
        /// Environment-variable-backed stream headers.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        header_env: BTreeMap<String, String>,
        /// Request timeout in milliseconds.
        #[serde(default = "default_relay_timeout_millis")]
        #[schemars(range(max = u64::MAX))]
        timeout_millis: u64,
        /// Field-name handling policy.
        #[serde(default)]
        field_name_policy: RelayAtofStreamFieldNamePolicy,
        /// Optional stream sink name.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        /// Additive stream sink fields.
        #[serde(default, flatten)]
        extensions: BTreeMap<String, Value>,
    },
}

/// Relay ATIF export configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RelayAtifConfig {
    /// Whether ATIF export is enabled.
    #[serde(default)]
    pub enabled: bool,
    /// Include raw observed events in the ATIF extension (Relay 0.11+).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_observed_events: Option<bool>,
    /// Include model request payloads in ATIF steps (Relay 0.11+).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_llm_requests: Option<bool>,
    /// Agent name written into ATIF.
    #[serde(default = "default_relay_atif_agent_name")]
    pub agent_name: String,
    /// Agent version written into ATIF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_version: Option<String>,
    /// Optional model name override written into ATIF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_name: Option<String>,
    /// Tool definitions written into ATIF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_definitions: Option<Vec<Value>>,
    /// Extra ATIF metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra: Option<Value>,
    /// Directory used for ATIF files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_directory: Option<PathBuf>,
    /// ATIF file name template.
    #[serde(default = "default_relay_atif_filename_template")]
    pub filename_template: String,
    /// Optional ATIF remote storage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub storage: Option<Vec<RelayAtifStorageConfig>>,
    /// Additive ATIF fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

impl Default for RelayAtifConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            include_observed_events: None,
            include_llm_requests: None,
            agent_name: default_relay_atif_agent_name(),
            agent_version: None,
            model_name: None,
            tool_definitions: None,
            extra: None,
            output_directory: None,
            filename_template: default_relay_atif_filename_template(),
            storage: None,
            extensions: BTreeMap::new(),
        }
    }
}

/// Relay ATIF remote storage configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RelayAtifStorageConfig {
    /// Upload ATIF artifacts to HTTP storage.
    Http {
        /// HTTP storage endpoint.
        #[serde(default)]
        endpoint: String,
        /// Static HTTP headers.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        headers: BTreeMap<String, String>,
        /// Environment-variable-backed HTTP headers.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        header_env: BTreeMap<String, String>,
        /// Request timeout in milliseconds.
        #[serde(default = "default_relay_timeout_millis")]
        #[schemars(range(max = u64::MAX))]
        timeout_millis: u64,
        /// Additive HTTP storage fields.
        #[serde(default, flatten)]
        extensions: BTreeMap<String, Value>,
    },
    /// Upload ATIF artifacts to S3-compatible storage.
    S3 {
        /// S3 bucket name.
        #[serde(default)]
        bucket: String,
        /// Optional S3 object key prefix.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        key_prefix: Option<String>,
        /// AWS access key id.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        access_key_id: Option<String>,
        /// Environment variable containing the AWS secret access key.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        secret_access_key_var: Option<String>,
        /// Environment variable containing the AWS session token.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_token_var: Option<String>,
        /// AWS region.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        region: Option<String>,
        /// S3-compatible endpoint URL.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        endpoint_url: Option<String>,
        /// Allow HTTP endpoints for S3-compatible storage.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        allow_http: Option<bool>,
        /// Additive S3 storage fields.
        #[serde(default, flatten)]
        extensions: BTreeMap<String, Value>,
    },
}

/// Relay OpenTelemetry export section.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RelayOpenTelemetryConfig {
    /// Whether OpenTelemetry export is enabled.
    #[serde(default)]
    pub enabled: bool,
    /// Typed OTLP destinations.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub endpoints: Vec<RelayOpenTelemetryEndpointConfig>,
    /// Additive OpenTelemetry section fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// One typed Relay OpenTelemetry OTLP destination.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RelayOpenTelemetryEndpointConfig {
    /// Span projection emitted to this destination.
    pub r#type: RelayOpenTelemetryEndpointType,
    /// OTLP endpoint.
    #[schemars(length(min = 1), regex(pattern = r"\S"))]
    pub endpoint: String,
    /// Mark projection policy.
    #[serde(default)]
    pub mark_projection: RelayOpenTelemetryMarkProjection,
    /// Event names excluded from mark projection.
    #[serde(default = "default_relay_mark_exclude_names")]
    pub mark_exclude_names: Vec<String>,
    /// Attribute mapping rules.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attribute_mappings: Vec<BTreeMap<String, String>>,
    /// OTLP transport.
    #[serde(default)]
    pub transport: RelayOtlpTransport,
    /// OTLP service name.
    #[serde(default = "default_relay_otel_service_name")]
    pub service_name: String,
    /// OTLP service namespace.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_namespace: Option<String>,
    /// OTLP service version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_version: Option<String>,
    /// OTLP instrumentation scope.
    #[serde(default = "default_relay_instrumentation_scope")]
    pub instrumentation_scope: String,
    /// Request timeout in milliseconds.
    #[serde(default = "default_relay_timeout_millis")]
    #[schemars(range(max = u64::MAX))]
    pub timeout_millis: u64,
    /// Static OTLP headers.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    /// Environment-variable-backed OTLP headers.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub header_env: BTreeMap<String, String>,
    /// OTLP resource attributes.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub resource_attributes: BTreeMap<String, String>,
    /// Additive endpoint fields.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
}

/// Relay validation policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RelayConfigPolicy {
    /// Policy for unknown components.
    #[serde(default)]
    pub unknown_component: RelayUnsupportedBehavior,
    /// Policy for unknown fields.
    #[serde(default)]
    pub unknown_field: RelayUnsupportedBehavior,
    /// Policy for unsupported values.
    #[serde(default = "default_relay_unsupported_value_behavior")]
    pub unsupported_value: RelayUnsupportedBehavior,
}

impl Default for RelayConfigPolicy {
    fn default() -> Self {
        Self {
            unknown_component: RelayUnsupportedBehavior::default(),
            unknown_field: RelayUnsupportedBehavior::default(),
            unsupported_value: default_relay_unsupported_value_behavior(),
        }
    }
}

/// Relay unsupported/unknown config handling.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RelayUnsupportedBehavior {
    /// Ignore the unsupported or unknown value.
    Ignore,
    /// Warn on the unsupported or unknown value.
    #[default]
    Warn,
    /// Error on the unsupported or unknown value.
    Error,
}

/// Relay ATOF file mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RelayAtofMode {
    /// Append to an existing ATOF file.
    #[default]
    Append,
    /// Overwrite an existing ATOF file.
    Overwrite,
}

/// Relay ATOF stream transport.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RelayAtofStreamTransport {
    /// HTTP POST transport.
    #[default]
    HttpPost,
    /// WebSocket transport.
    Websocket,
    /// NDJSON transport.
    Ndjson,
}

/// Relay ATOF stream field-name policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RelayAtofStreamFieldNamePolicy {
    /// Preserve field names.
    #[default]
    Preserve,
    /// Replace dots in field names.
    ReplaceDots,
}

/// Relay OTLP transport.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RelayOtlpTransport {
    /// OTLP HTTP binary transport.
    #[default]
    HttpBinary,
    /// OTLP gRPC transport.
    Grpc,
}

/// Relay OpenTelemetry span projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RelayOpenTelemetryEndpointType {
    /// Emit full Relay spans.
    Full,
    /// Emit GenAI semantic-convention spans.
    GenAi,
    /// Emit OpenInference semantic-convention spans.
    Openinference,
}

/// Relay OpenTelemetry mark projection policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RelayOpenTelemetryMarkProjection {
    /// Inherit the endpoint type's projection behavior.
    #[default]
    Inherit,
    /// Project marks as events.
    Event,
    /// Project marks as tool spans.
    Tool,
}

/// Telemetry runtime provider.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum TelemetryProvider {
    /// Use NeMo Relay for telemetry integration.
    #[default]
    Relay,
    /// Let the selected adapter handle telemetry natively.
    Native,
}

impl TelemetryProvider {
    const ALL: [Self; 2] = [Self::Relay, Self::Native];

    /// Return the stable configuration value for this provider.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Relay => "relay",
            Self::Native => "native",
        }
    }
}

const RELAY_OBSERVABILITY_VERSION: u32 = 4;

fn relay_observability_version_schema(generator: &mut SchemaGenerator) -> Schema {
    let mut schema = u32::json_schema(generator);
    schema.insert("const".into(), RELAY_OBSERVABILITY_VERSION.into());
    schema
}

fn default_relay_observability_version() -> u32 {
    RELAY_OBSERVABILITY_VERSION
}

fn deserialize_relay_observability_version<'de, D>(
    deserializer: D,
) -> std::result::Result<u32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let version = u32::deserialize(deserializer)?;
    if version == RELAY_OBSERVABILITY_VERSION {
        Ok(version)
    } else {
        Err(serde::de::Error::custom(format!(
            "NeMo Fabric requires Relay observability config version {RELAY_OBSERVABILITY_VERSION}; found {version}"
        )))
    }
}

fn default_enabled() -> bool {
    true
}

fn default_relay_atif_agent_name() -> String {
    "NeMo Relay".to_string()
}

fn default_relay_atif_filename_template() -> String {
    "nemo-relay-atif-{session_id}.json".to_string()
}

fn default_relay_timeout_millis() -> u64 {
    3000
}

fn default_relay_otel_service_name() -> String {
    "unknown_service".to_string()
}

fn default_relay_instrumentation_scope() -> String {
    "opentelemetry".to_string()
}

fn default_relay_mark_exclude_names() -> Vec<String> {
    vec!["llm.chunk".to_string()]
}

fn default_relay_unsupported_value_behavior() -> RelayUnsupportedBehavior {
    RelayUnsupportedBehavior::Error
}

/// Load an adapter descriptor from JSON package metadata.
pub fn load_adapter_descriptor(path: impl AsRef<Path>) -> Result<AdapterDescriptor> {
    let path = path.as_ref();
    let descriptor = read_json(path)?;
    validate_adapter_descriptor_shape(&descriptor, path)?;
    Ok(descriptor)
}

/// Load an Adapter Target Descriptor from declarative JSON metadata.
pub fn load_adapter_target_descriptor(path: impl AsRef<Path>) -> Result<AdapterTargetDescriptor> {
    let path = path.as_ref();
    let descriptor = read_json(path)?;
    validate_adapter_target_descriptor_shape(&descriptor, path)?;
    Ok(descriptor)
}

pub(crate) fn validate_config(config: &FabricConfig) -> Result<()> {
    if let Some(guard) = config.tools.as_ref().and_then(|tools| tools.guard.as_ref()) {
        guard.validate()?;
    }
    if let Some(stats) = &config.system_stats {
        stats.validate()?;
    }
    if config.harness.is_none() && config.workflow.is_none() {
        return invalid_config(
            "harness",
            "at least one of harness.adapter_id or workflow.target_id is required",
        );
    }
    if let Some(environment) = &config.environment
        && environment.provider == "openshell"
    {
        for (field, path) in [
            ("workspace", &environment.workspace),
            ("artifacts", &environment.artifacts),
        ] {
            if let Some(path) = path {
                let valid = path.to_str().is_some_and(|value| {
                    value.starts_with('/')
                        && !value.contains('\\')
                        && !value.contains('\0')
                        && !value.split('/').any(|part| part == "..")
                });
                if !valid {
                    return invalid_config(
                        format!("environment.{field}"),
                        "must be an absolute POSIX task path",
                    );
                }
            }
        }
    }
    if let Some(harness) = &config.harness
        && harness.adapter_id.trim().is_empty()
    {
        return invalid_config("harness.adapter_id", "must be a non-empty string");
    }
    if let Some(workflow) = &config.workflow
        && workflow.target_id.trim().is_empty()
    {
        return invalid_config("workflow.target_id", "must be a non-empty string");
    }
    if let Some(discovery) = &config.discovery {
        for (index, path) in discovery.local_paths.iter().enumerate() {
            if path.to_string_lossy().trim().is_empty() {
                return invalid_config(
                    format!("discovery.local_paths.{index}"),
                    "must contain at least one non-whitespace character",
                );
            }
        }
    }
    if let Some(limits) = config.runtime.response_limits {
        for (name, value) in [
            ("max_response_bytes", limits.max_response_bytes),
            ("max_artifact_bytes", limits.max_artifact_bytes),
            ("max_artifact_files", limits.max_artifact_files),
            ("max_artifact_file_bytes", limits.max_artifact_file_bytes),
        ] {
            if value == 0 {
                return invalid_config(
                    format!("runtime.response_limits.{name}"),
                    "must be greater than zero",
                );
            }
        }
    }
    if let Some(skills) = &config.skills {
        validate_skill_config(skills)?;
    }
    if config.runtime.max_turns == Some(0) {
        return invalid_config("runtime.max_turns", "must be greater than zero");
    }
    if config.runtime.keep_state && !is_one_folder_name(&config.metadata.name) {
        return invalid_config(
            "metadata.name",
            "must be usable as one folder name on Linux, macOS, and Windows when runtime.keep_state is set: not empty, `.` or `..`, without `/`, `\\`, `<>:\"|?*` or control characters, not ending in a space or `.`, and not a Windows device name such as `CON` or `NUL`",
        );
    }
    if let Some(timeout) = config.runtime.timeout_seconds
        && (!timeout.is_finite()
            || timeout <= 0.0
            || std::time::Duration::try_from_secs_f64(timeout).is_err())
    {
        return invalid_config(
            "runtime.timeout_seconds",
            "must be a finite number greater than zero",
        );
    }
    if let Some(system) = config
        .instructions
        .as_ref()
        .and_then(|instructions| instructions.system.as_ref())
        && system.content.trim().is_empty()
    {
        return invalid_config("instructions.system.content", "must be a non-empty string");
    }
    for (role, model) in &config.models {
        if model.provider.trim().is_empty()
            || model.provider.trim() != model.provider
            || model.provider.to_ascii_lowercase() != model.provider
        {
            return invalid_config(
                format!("models.{role}.provider"),
                "must be a non-empty lowercase identifier",
            );
        }
        if model.model.trim().is_empty() {
            return invalid_config(format!("models.{role}.model"), "must be a non-empty string");
        }
        if model
            .api_key_env
            .as_ref()
            .is_some_and(|name| name.trim().is_empty())
        {
            return invalid_config(
                format!("models.{role}.api_key_env"),
                "must be a non-empty string",
            );
        }
        if let Some(base_url) = &model.base_url
            && base_url.trim().is_empty()
        {
            return invalid_config(
                format!("models.{role}.base_url"),
                "must be a non-empty string",
            );
        }
        if let Some(top_p) = model.top_p
            && (!top_p.is_finite() || !(0.0..=1.0).contains(&top_p))
        {
            return invalid_config(
                format!("models.{role}.top_p"),
                "must be a finite number between zero and one",
            );
        }
        if model.max_tokens == Some(0) {
            return invalid_config(
                format!("models.{role}.max_tokens"),
                "must be greater than zero",
            );
        }
    }
    if let Some(environment) = &config.environment {
        for name in environment.env.keys() {
            if name.trim().is_empty() {
                return invalid_config("environment.env", "variable names must not be empty");
            }
        }
        for name in &environment.env_names {
            if !name.starts_with(|first: char| first == '_' || first.is_ascii_alphabetic())
                || !name.chars().all(|c| c == '_' || c.is_ascii_alphanumeric())
            {
                return invalid_config(
                    "environment.env_names",
                    "entries must be environment variable names",
                );
            }
            if environment.env.contains_key(name) {
                return invalid_config(
                    "environment.env_names",
                    format!("`{name}` is also set in environment.env"),
                );
            }
        }
    }
    if let Some(relay) = &config.relay {
        if let Some(observability) = relay.observability.as_ref() {
            if observability.version != RELAY_OBSERVABILITY_VERSION {
                return invalid_config(
                    "relay.observability.version",
                    format!(
                        "NeMo Fabric requires Relay observability config version {RELAY_OBSERVABILITY_VERSION}"
                    ),
                );
            }
            if observability.extensions.contains_key("openinference") {
                return invalid_config(
                    "relay.observability.openinference",
                    "was removed in observability config version 3; use an OpenTelemetry endpoint with type `openinference`",
                );
            }
            if let Some(opentelemetry) = observability.opentelemetry.as_ref() {
                if let Some(field) = relay_legacy_flat_otel_field(|field| {
                    opentelemetry.extensions.contains_key(field)
                }) {
                    return invalid_config(
                        format!("relay.observability.opentelemetry.{field}"),
                        "moved into each typed endpoint in observability config version 3",
                    );
                }
                let file_sinks = relay_otel_file_sinks(
                    "relay.observability.opentelemetry.file_sinks",
                    opentelemetry.extensions.get("file_sinks"),
                )?;
                if opentelemetry.enabled
                    && opentelemetry.endpoints.is_empty()
                    && file_sinks.is_empty()
                {
                    return invalid_config(
                        "relay.observability.opentelemetry.endpoints",
                        "must contain at least one endpoint or file sink when OpenTelemetry export is enabled",
                    );
                }
                for (index, endpoint) in opentelemetry.endpoints.iter().enumerate() {
                    if endpoint.endpoint.trim().is_empty() {
                        return invalid_config(
                            format!("relay.observability.opentelemetry.endpoints.{index}.endpoint"),
                            "must be a non-empty string",
                        );
                    }
                }
            }
        }
        for (index, component) in relay.components.iter().enumerate() {
            if component.kind != "observability" {
                continue;
            }
            if let Some(version) = component.config.get("version")
                && version.as_u64() != Some(u64::from(RELAY_OBSERVABILITY_VERSION))
            {
                return invalid_config(
                    format!("relay.components.{index}.config.version"),
                    format!(
                        "NeMo Fabric requires Relay observability config version {RELAY_OBSERVABILITY_VERSION}"
                    ),
                );
            }
            if component.config.contains_key("openinference") {
                return invalid_config(
                    format!("relay.components.{index}.config.openinference"),
                    "was removed in observability config version 3; use an OpenTelemetry endpoint with type `openinference`",
                );
            }
            if let Some(opentelemetry_value) = component.config.get("opentelemetry") {
                let Some(opentelemetry) = opentelemetry_value.as_object() else {
                    return invalid_config(
                        format!("relay.components.{index}.config.opentelemetry"),
                        "must be an object",
                    );
                };
                if let Some(field) =
                    relay_legacy_flat_otel_field(|field| opentelemetry.contains_key(field))
                {
                    return invalid_config(
                        format!("relay.components.{index}.config.opentelemetry.{field}"),
                        "moved into each typed endpoint in observability config version 3",
                    );
                }
                let enabled = match opentelemetry.get("enabled") {
                    Some(value) => {
                        let Some(enabled) = value.as_bool() else {
                            return invalid_config(
                                format!("relay.components.{index}.config.opentelemetry.enabled"),
                                "must be a boolean",
                            );
                        };
                        enabled
                    }
                    None => false,
                };
                let endpoints = match opentelemetry.get("endpoints") {
                    Some(value) => {
                        let Some(endpoints) = value.as_array() else {
                            return invalid_config(
                                format!("relay.components.{index}.config.opentelemetry.endpoints"),
                                "must be an array",
                            );
                        };
                        Some(endpoints)
                    }
                    None => None,
                };
                let file_sinks = relay_otel_file_sinks(
                    format!("relay.components.{index}.config.opentelemetry.file_sinks"),
                    opentelemetry.get("file_sinks"),
                )?;
                if enabled && endpoints.is_none_or(Vec::is_empty) && file_sinks.is_empty() {
                    return invalid_config(
                        format!("relay.components.{index}.config.opentelemetry.endpoints"),
                        "must contain at least one endpoint or file sink when OpenTelemetry export is enabled",
                    );
                }
                if let Some(endpoints) = endpoints {
                    for (endpoint_index, endpoint) in endpoints.iter().enumerate() {
                        let Some(endpoint) = endpoint.as_object() else {
                            return invalid_config(
                                format!(
                                    "relay.components.{index}.config.opentelemetry.endpoints.{endpoint_index}"
                                ),
                                "must be an object",
                            );
                        };
                        if !matches!(
                            endpoint.get("type").and_then(Value::as_str),
                            Some("full" | "gen_ai" | "openinference")
                        ) {
                            return invalid_config(
                                format!(
                                    "relay.components.{index}.config.opentelemetry.endpoints.{endpoint_index}.type"
                                ),
                                "must be one of `full`, `gen_ai`, or `openinference`",
                            );
                        }
                        if endpoint
                            .get("endpoint")
                            .and_then(Value::as_str)
                            .is_none_or(|value| value.trim().is_empty())
                        {
                            return invalid_config(
                                format!(
                                    "relay.components.{index}.config.opentelemetry.endpoints.{endpoint_index}.endpoint"
                                ),
                                "must be a non-empty string",
                            );
                        }
                    }
                }
            }
        }
    }
    if let Some(tools) = &config.tools {
        for (name, definition) in &tools.definitions {
            if name.trim().is_empty() {
                return invalid_config("tools.definitions", "definition names must not be empty");
            }
            if definition.kind.trim().is_empty() {
                return invalid_config(
                    format!("tools.definitions.{name}.kind"),
                    "must be a non-empty string",
                );
            }
            if definition.r#ref.trim().is_empty() {
                return invalid_config(
                    format!("tools.definitions.{name}.ref"),
                    "must be a non-empty string",
                );
            }
        }
        if let Some(enabled) = &tools.enabled {
            validate_names("tools.enabled", enabled)?;
            if let Some(name) = enabled.iter().find(|name| tools.blocked.contains(name)) {
                return invalid_config(
                    "tools",
                    format!("`{name}` cannot be both enabled and blocked"),
                );
            }
        }
        validate_names("tools.blocked", &tools.blocked)?;
    }
    if let Some(mcp) = &config.mcp {
        for (server_name, server) in &mcp.servers {
            let field = format!("mcp.servers.{server_name}");
            if server.transport != McpTransport::Stdio && !server.env.is_empty() {
                return invalid_config(format!("{field}.env"), "is only valid for stdio transport");
            }
            if server.transport == McpTransport::Stdio
                && (server.authentication.is_some() || !server.custom_headers.is_empty())
            {
                return invalid_config(
                    &field,
                    "authentication and custom_headers require an HTTP transport",
                );
            }
            if let Some(authentication) = &server.authentication {
                match authentication {
                    McpAuthenticationConfig::OAuth2 {
                        client_id,
                        client_secret_env,
                        scopes,
                        redirect_uri,
                        enable_dynamic_registration,
                        client_name,
                        token_endpoint_auth_method,
                        authorization_timeout_seconds,
                    } => {
                        validate_names(&format!("{field}.authentication.scopes"), scopes)?;
                        if client_id
                            .as_ref()
                            .is_some_and(|value| value.trim().is_empty())
                        {
                            return invalid_config(
                                format!("{field}.authentication.client_id"),
                                "must be a non-empty string",
                            );
                        }
                        if client_secret_env
                            .as_ref()
                            .is_some_and(|value| value.trim().is_empty())
                        {
                            return invalid_config(
                                format!("{field}.authentication.client_secret_env"),
                                "must be a non-empty string",
                            );
                        }
                        if client_secret_env.is_some() && client_id.is_none() {
                            return invalid_config(
                                format!("{field}.authentication.client_secret_env"),
                                "requires client_id",
                            );
                        }
                        if !enable_dynamic_registration && client_id.is_none() {
                            return invalid_config(
                                format!("{field}.authentication.client_id"),
                                "is required when dynamic registration is disabled",
                            );
                        }
                        if matches!(
                            token_endpoint_auth_method,
                            Some(
                                OAuthTokenEndpointAuthMethod::ClientSecretBasic
                                    | OAuthTokenEndpointAuthMethod::ClientSecretPost
                            )
                        ) && client_secret_env.is_none()
                            && client_id.is_some()
                        {
                            return invalid_config(
                                format!("{field}.authentication.token_endpoint_auth_method"),
                                "requires client_secret_env for a pre-registered client",
                            );
                        }
                        if *token_endpoint_auth_method == Some(OAuthTokenEndpointAuthMethod::None)
                            && client_secret_env.is_some()
                        {
                            return invalid_config(
                                format!("{field}.authentication.token_endpoint_auth_method"),
                                "`none` cannot be combined with client_secret_env",
                            );
                        }
                        if redirect_uri
                            .as_ref()
                            .is_some_and(|value| value.trim().is_empty())
                        {
                            return invalid_config(
                                format!("{field}.authentication.redirect_uri"),
                                "must be a non-empty string",
                            );
                        }
                        if client_name
                            .as_ref()
                            .is_some_and(|value| value.trim().is_empty())
                        {
                            return invalid_config(
                                format!("{field}.authentication.client_name"),
                                "must be a non-empty string",
                            );
                        }
                        if *authorization_timeout_seconds == 0 {
                            return invalid_config(
                                format!("{field}.authentication.authorization_timeout_seconds"),
                                "must be greater than zero",
                            );
                        }
                    }
                    McpAuthenticationConfig::ServiceAccount {
                        client_id,
                        client_secret_env,
                        token_url,
                        scopes,
                        token_endpoint_auth_method,
                        ..
                    } => {
                        for (name, value) in [
                            ("client_id", client_id),
                            ("client_secret_env", client_secret_env),
                            ("token_url", token_url),
                        ] {
                            if value.trim().is_empty() {
                                return invalid_config(
                                    format!("{field}.authentication.{name}"),
                                    "must be a non-empty string",
                                );
                            }
                        }
                        validate_names(&format!("{field}.authentication.scopes"), scopes)?;
                        if *token_endpoint_auth_method == Some(OAuthTokenEndpointAuthMethod::None) {
                            return invalid_config(
                                format!("{field}.authentication.token_endpoint_auth_method"),
                                "service_account requires client_secret_basic or client_secret_post",
                            );
                        }
                    }
                }
            }
            if let Some(allowed_tools) = &server.allowed_tools {
                validate_names(&format!("{field}.allowed_tools"), allowed_tools)?;
                if let Some(name) = allowed_tools
                    .iter()
                    .find(|name| server.blocked_tools.contains(name))
                {
                    return invalid_config(
                        field,
                        format!("`{name}` cannot be both allowed and blocked"),
                    );
                }
            }
            validate_names(&format!("{field}.blocked_tools"), &server.blocked_tools)?;
        }
    }
    Ok(())
}

fn relay_otel_file_sinks(field: impl Into<String>, value: Option<&Value>) -> Result<&[Value]> {
    match value {
        None => Ok(&[]),
        Some(Value::Array(file_sinks)) => Ok(file_sinks),
        Some(_) => invalid_config(field, "must be an array"),
    }
}

fn relay_legacy_flat_otel_field(contains_field: impl Fn(&str) -> bool) -> Option<&'static str> {
    const LEGACY_FLAT_OTEL_FIELDS: [&str; 15] = [
        "attribute_mappings",
        "capture_content",
        "endpoint",
        "header_env",
        "headers",
        "instrumentation_scope",
        "mark_exclude_names",
        "mark_projection",
        "resource_attributes",
        "semantic_selector",
        "service_name",
        "service_namespace",
        "service_version",
        "timeout_millis",
        "transport",
    ];
    LEGACY_FLAT_OTEL_FIELDS
        .into_iter()
        .find(|field| contains_field(field))
}

/// Check the structured skill rules that do not depend on the selected adapter.
fn validate_skill_config(skills: &SkillConfig) -> Result<()> {
    if skills.directories.is_some() && !skills.paths.is_empty() {
        return invalid_config(
            "skills.directories",
            "cannot be combined with skills.paths; use one or the other (an empty skills.paths is the same as omitting it)",
        );
    }
    // Serde already rejects blank paths; this covers values built in Rust.
    for (index, entry) in skills.directories.iter().flatten().enumerate() {
        if entry.path().to_string_lossy().trim().is_empty() {
            return invalid_config(
                format!("skills.directories[{index}].{}", entry.kind().as_str()),
                "must be a non-empty path",
            );
        }
    }
    if skills.duplicates.is_some() && skills.directories.is_none() {
        return invalid_config("skills.duplicates", "requires skills.directories");
    }
    if let Some(bundled) = &skills.bundled {
        if bundled.include.is_some() && bundled.exclude.is_some() {
            return invalid_config(
                "skills.bundled",
                "set at most one of include or exclude, even when empty",
            );
        }
        for (field, names) in [
            ("skills.bundled.include", &bundled.include),
            ("skills.bundled.exclude", &bundled.exclude),
        ] {
            let Some(names) = names else {
                continue;
            };
            if !bundled.enabled {
                return invalid_config(field, "cannot be set when skills.bundled.enabled is false");
            }
            validate_names(field, names)?;
        }
    }
    Ok(())
}

/// Return every adapter-capability problem with the structured skill fields
/// (`directories`, `bundled` and `duplicates`) as `(field, reason)` pairs.
///
/// `skills.paths` keeps its route-based check in [`resolve_capability_plan`].
fn skill_support_issues(
    skills: &SkillConfig,
    descriptor: Option<&AdapterDescriptor>,
) -> Vec<(String, String)> {
    let accepts_skills = descriptor.is_some_and(|descriptor| {
        descriptor
            .config
            .accepts
            .contains(&AdapterConfigField::Skills)
    });
    let support = descriptor.and_then(|descriptor| descriptor.skills.as_ref());
    let mut issues = Vec::new();
    let not_accepted =
        || "the adapter does not declare `skills` support in config.accepts".to_string();

    if let Some(directories) = skills.directories.as_ref().filter(|dirs| !dirs.is_empty()) {
        match support.and_then(|support| support.directory_loading.as_ref()) {
            _ if !accepts_skills => issues.push(("skills.directories".to_string(), not_accepted())),
            None => issues.push((
                "skills.directories".to_string(),
                "the adapter does not declare `skills.directory_loading` support".to_string(),
            )),
            Some(loading) => {
                for (index, entry) in directories.iter().enumerate() {
                    let kind = entry.kind();
                    if !loading.supported_entries.contains(&kind) {
                        let supported = loading
                            .supported_entries
                            .iter()
                            .map(|kind| kind.as_str())
                            .collect::<Vec<_>>()
                            .join(", ");
                        issues.push((
                            format!("skills.directories[{index}].{}", kind.as_str()),
                            format!(
                                "the adapter does not support `{}` entries; supported entries: {supported}",
                                kind.as_str()
                            ),
                        ));
                    }
                }
            }
        }
    }

    if let Some(bundled) = &skills.bundled {
        match support.and_then(|support| support.bundled.as_ref()) {
            _ if !accepts_skills => issues.push(("skills.bundled".to_string(), not_accepted())),
            None => issues.push((
                "skills.bundled".to_string(),
                "the adapter does not declare `skills.bundled` support".to_string(),
            )),
            Some(bundled_support) => {
                let (field, supported, operation) = if !bundled.enabled {
                    (
                        "skills.bundled.enabled",
                        bundled_support.supports_disable,
                        "disabling bundled skills (`supports_disable`)",
                    )
                } else if bundled.include.is_some() {
                    (
                        "skills.bundled.include",
                        bundled_support.supports_include,
                        "selecting bundled skills with include (`supports_include`)",
                    )
                } else if bundled.exclude.is_some() {
                    (
                        "skills.bundled.exclude",
                        bundled_support.supports_exclude,
                        "filtering bundled skills with exclude (`supports_exclude`)",
                    )
                } else {
                    (
                        "skills.bundled",
                        bundled_support.supports_enable,
                        "enabling all bundled skills (`supports_enable`)",
                    )
                };
                if !supported {
                    issues.push((
                        field.to_string(),
                        format!("the adapter does not support {operation}"),
                    ));
                }
            }
        }
    }

    if let Some(policy) = skills.duplicates {
        match support.and_then(|support| support.duplicates.as_ref()) {
            _ if !accepts_skills => issues.push(("skills.duplicates".to_string(), not_accepted())),
            None => issues.push((
                "skills.duplicates".to_string(),
                "the adapter does not declare `skills.duplicates` support".to_string(),
            )),
            // The policy travels with `directories`, so it needs directory
            // loading too. Loaded descriptors cannot omit it; built ones can.
            Some(_) if support.is_some_and(|support| support.directory_loading.is_none()) => issues
                .push((
                    "skills.duplicates".to_string(),
                    "the adapter does not declare `skills.directory_loading` support, which \
                     `skills.duplicates` requires"
                        .to_string(),
                )),
            Some(duplicates) if !duplicates.supported_policies.contains(&policy) => {
                let supported = duplicates
                    .supported_policies
                    .iter()
                    .map(|policy| policy.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                issues.push((
                    "skills.duplicates".to_string(),
                    format!(
                        "policy `{}` is not supported; supported policies: {supported}",
                        policy.as_str()
                    ),
                ));
            }
            Some(_) => {}
        }
    }
    issues
}

fn validate_names(field: &str, names: &[String]) -> Result<()> {
    if names.iter().any(|name| name.trim().is_empty()) {
        return invalid_config(field, "entries must be non-empty strings");
    }
    Ok(())
}

/// Whether a name can be one path component on every platform Fabric runs on,
/// including Windows: not empty, `.` or `..`, without a path separator,
/// `<>:"|?*` or a control character, not ending in a space or `.`, and not a
/// Windows device name such as `CON` or `NUL.txt`.
pub(crate) fn is_one_folder_name(name: &str) -> bool {
    !name.trim().is_empty()
        && name != "."
        && name != ".."
        && !name.chars().any(|character| {
            matches!(
                character,
                '/' | '\\' | '<' | '>' | ':' | '"' | '|' | '?' | '*'
            ) || character.is_control()
        })
        && !name.ends_with([' ', '.'])
        && !is_windows_device_name(name)
}

/// Windows reserves these names, with or without an extension, in any folder.
fn is_windows_device_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name).trim_end_matches(' ');
    let upper = stem.to_ascii_uppercase();
    if matches!(
        upper.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) {
        return true;
    }
    let Some(number) = upper
        .strip_prefix("COM")
        .or_else(|| upper.strip_prefix("LPT"))
    else {
        return false;
    };
    let mut characters = number.chars();
    matches!(
        (characters.next(), characters.next()),
        (Some('0'..='9' | '\u{b9}' | '\u{b2}' | '\u{b3}'), None)
    )
}

fn invalid_config<T>(field: impl Into<String>, reason: impl Into<String>) -> Result<T> {
    Err(FabricError::InvalidConfig {
        field: field.into(),
        reason: reason.into(),
    })
}

/// Resolve a typed NVIDIA NeMo Fabric config into a runnable plan.
///
/// Callers provide an already-composed typed config and the explicit base
/// directory used for resolving relative paths.
pub fn resolve_run_plan_from_config(
    config: FabricConfig,
    context: ResolveContext,
) -> Result<RunPlan> {
    resolve_run_plan_from_config_with_adapter_directories(config, context, &[])
}

/// Resolve a typed Fabric config with additional adapter descriptor directories.
///
/// This is an internal integration surface for hosts that know about
/// environment-specific package data directories. Callers should otherwise use
/// [`resolve_run_plan_from_config`].
#[doc(hidden)]
pub fn resolve_run_plan_from_config_with_adapter_directories(
    config: FabricConfig,
    context: ResolveContext,
    adapter_directories: &[PathBuf],
) -> Result<RunPlan> {
    resolve_run_plan_from_config_with_adapter_directories_mode(
        config,
        context,
        adapter_directories,
        true,
    )
}

/// Metadata-only inspection result. This value cannot start a runtime.
#[derive(Debug, Serialize)]
#[non_exhaustive]
pub struct AdapterInspection {
    /// Core-normalized supplied descriptor, also used for fingerprinting.
    pub descriptor: AdapterDescriptor,
    /// Core-normalized workflow target, when selected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_descriptor: Option<AdapterTargetDescriptor>,
    /// Requested providers and their resolved configuration, only on success.
    pub telemetry_plan: Option<TelemetryPlan>,
    /// Compatibility failures in deterministic field/reason order.
    pub issues: Vec<AdapterCompatibilityIssue>,
}

/// Inspect canonical descriptor values without discovery, filesystem access, or runtime startup.
///
/// Pass `diagnostics = true` to return compatibility failures in `issues`;
/// `false` returns an error for incompatibilities.
/// Malformed configurations, descriptors, schemas, and selector mismatches are errors.
/// Settings, tool-definition schemas, and extensions retain their first-error boundary; independent model, tool-routing, and MCP checks aggregate.
/// Compatibility is conditional on the supplied metadata, not runtime readiness.
pub fn inspect_adapter_config(
    mut config: FabricConfig,
    descriptor: &AdapterDescriptor,
    target_descriptor: Option<&AdapterTargetDescriptor>,
    diagnostics: bool,
) -> Result<AdapterInspection> {
    if config.workflow.is_some() != target_descriptor.is_some() {
        return invalid_config(
            "workflow",
            "workflow inspection requires exactly one supplied target descriptor",
        );
    }
    // Discovery belongs to the task and is never consulted for host inspection.
    config.discovery = None;
    validate_inspection_config(&config)?;
    // These paths are diagnostic labels only, never filesystem origins.
    validate_adapter_descriptor_shape(descriptor, Path::new("<supplied adapter>"))?;
    if config
        .harness
        .as_ref()
        .is_some_and(|h| h.adapter_id != descriptor.adapter_id)
    {
        return invalid_config(
            "harness.adapter_id",
            "does not match supplied host metadata",
        );
    }
    if let Some(target) = target_descriptor {
        validate_adapter_target_descriptor_shape(target, Path::new("<supplied target>"))?;
        if target.id
            != config
                .workflow
                .as_ref()
                .expect("target requires workflow")
                .target_id
        {
            return invalid_config(
                "workflow.target_id",
                "does not match supplied host metadata",
            );
        }
        if target.adapter_id != descriptor.adapter_id {
            return invalid_config(
                "workflow.target_id",
                "target adapter does not match supplied host adapter",
            );
        }
    }
    let (mut issues, telemetry_plan) =
        inspect_metadata_compatibility(&config, descriptor, target_descriptor)?;
    if let Err(error) = crate::tool_guard::validate_admission(&config, Some(descriptor)) {
        issues.push(AdapterCompatibilityIssue {
            adapter_id: descriptor.adapter_id.clone(),
            field: "tools.guard".into(),
            reason: error.to_string(),
        });
    }
    if !diagnostics && let Some(issue) = issues.first() {
        return Err(FabricError::AdapterCompatibility {
            adapter_id: issue.adapter_id.clone(),
            field: issue.field.clone(),
            reason: issue.reason.clone(),
        });
    }
    Ok(AdapterInspection {
        descriptor: descriptor.clone(),
        target_descriptor: target_descriptor.cloned(),
        telemetry_plan,
        issues,
    })
}

/// Validate metadata-independent inspection inputs without filesystem discovery.
#[doc(hidden)]
pub fn validate_inspection_config(config: &FabricConfig) -> Result<()> {
    validate_config(config)?;
    validate_runtime_artifacts(config)?;
    relay_atif_state(config)?;
    Ok(())
}

#[derive(Debug)]
enum MetadataValidationError {
    Compatibility(AdapterCompatibilityIssue),
    ExtensionSchema(AdapterCompatibilityIssue),
    AdapterSchema(String),
    TargetSchema(String),
    Other(FabricError),
}

type MetadataResult<T> = std::result::Result<T, MetadataValidationError>;

impl From<FabricError> for MetadataValidationError {
    fn from(error: FabricError) -> Self {
        Self::Other(error)
    }
}

fn metadata_error(
    error: MetadataValidationError,
    adapter: Option<&ResolvedAdapterDescriptor>,
    target: Option<&ResolvedAdapterTargetDescriptor>,
) -> FabricError {
    match error {
        MetadataValidationError::Compatibility(issue)
        | MetadataValidationError::ExtensionSchema(issue) => FabricError::AdapterCompatibility {
            adapter_id: issue.adapter_id,
            field: issue.field,
            reason: issue.reason,
        },
        MetadataValidationError::AdapterSchema(message) => FabricError::InvalidAdapterDescriptor {
            path: adapter
                .map(|a| a.primary().path.clone())
                .unwrap_or_else(|| PathBuf::from("<supplied adapter>")),
            message,
        },
        MetadataValidationError::TargetSchema(message) => {
            FabricError::InvalidAdapterTargetDescriptor {
                path: target
                    .map(|t| t.primary().path.clone())
                    .unwrap_or_else(|| PathBuf::from("<supplied target>")),
                message,
            }
        }
        MetadataValidationError::Other(error) => error,
    }
}

// Check this static configuration requirement without resolving execution paths.
fn validate_runtime_artifacts(config: &FabricConfig) -> Result<()> {
    if config.runtime.keep_state
        && config.runtime.artifacts.is_none()
        && config
            .environment
            .as_ref()
            .is_none_or(|environment| environment.artifacts.is_none())
    {
        return invalid_config(
            "runtime.keep_state",
            "requires an artifact directory, from runtime.artifacts or environment.artifacts",
        );
    }
    Ok(())
}

#[derive(Default)]
struct RelayAtifState {
    components: usize,
    requested: bool,
}

fn relay_atif_state(config: &FabricConfig) -> Result<RelayAtifState> {
    let mut state = RelayAtifState::default();
    if !config
        .telemetry
        .as_ref()
        .is_some_and(|t| t.providers.contains_key(&TelemetryProvider::Relay))
    {
        return Ok(state);
    }
    let Some(relay) = config.relay.as_ref() else {
        return Ok(state);
    };
    if let Some(observability) = relay.observability.as_ref() {
        state.components += 1;
        state.requested |= observability.atif.as_ref().is_some_and(|atif| atif.enabled);
    }
    for (index, component) in relay.components.iter().enumerate() {
        if component.kind != "observability" {
            continue;
        }
        state.components += 1;
        if !component.enabled {
            continue;
        }
        let Some(atif) = component.config.get("atif") else {
            continue;
        };
        if atif.is_null() {
            continue;
        }
        let Some(atif) = atif.as_object() else {
            return invalid_config(
                format!("relay.components.{index}.config.atif"),
                "Relay ATIF admission requires an object with a boolean enabled field",
            );
        };
        match atif.get("enabled") {
            None => {}
            Some(Value::Bool(enabled)) => state.requested |= *enabled,
            Some(_) => {
                return invalid_config(
                    format!("relay.components.{index}.config.atif.enabled"),
                    "Relay ATIF admission requires an object with a boolean enabled field",
                );
            }
        }
    }
    Ok(state)
}

fn validate_relay_atif_metadata(
    config: &FabricConfig,
    descriptor: Option<&AdapterDescriptor>,
) -> MetadataResult<()> {
    let atif = relay_atif_state(config)?;
    let Some(descriptor) = descriptor else {
        return Ok(());
    };
    let supports_atif = descriptor
        .telemetry
        .providers
        .get(&TelemetryProvider::Relay)
        .is_some_and(|provider| provider.outputs.iter().any(|output| output == "atif"));
    if atif.requested && (atif.components != 1 || !supports_atif) {
        return incompatible(
            descriptor,
            "telemetry.providers.relay".to_string(),
            "Cannot confirm requested Relay ATIF output: the provider must declare ATIF and exactly one observability component must enable it",
        );
    }
    Ok(())
}

// Execution's provenance-aware wrappers use the same metadata validators.
// Inspection never constructs resolved descriptors or a RunPlan.
fn inspect_metadata_compatibility(
    config: &FabricConfig,
    descriptor: &AdapterDescriptor,
    target: Option<&AdapterTargetDescriptor>,
) -> Result<(Vec<AdapterCompatibilityIssue>, Option<TelemetryPlan>)> {
    let mut issues = adapter_config_compatibility_issues(config, Some(descriptor));
    if let Some(target) = target
        && !descriptor.target_types.contains(&target.target_type())
    {
        issues.push(AdapterCompatibilityIssue {
            adapter_id: descriptor.adapter_id.clone(),
            field: "workflow.target_id".to_string(),
            reason: "the selected adapter does not declare support for the supplied target type"
                .to_string(),
        });
    }

    for result in [
        validate_harness_settings_metadata(config, Some(descriptor)),
        validate_workflow_metadata(config, target),
        validate_tool_definitions_metadata(config, Some(descriptor)),
        validate_agent_config_extensions_metadata(config, Some(descriptor), target),
        validate_relay_atif_metadata(config, Some(descriptor)),
    ] {
        match result {
            Ok(()) => {}
            Err(
                MetadataValidationError::Compatibility(issue)
                | MetadataValidationError::ExtensionSchema(issue),
            ) => issues.push(issue),
            Err(error) => return Err(metadata_error(error, None, None)),
        }
    }
    // Capability routing is pure: paths here are only lexically joined and are
    // never opened. In particular this includes tools.enabled and tools.blocked.
    let capabilities = resolve_capability_plan_metadata(config, Path::new(""), Some(descriptor));
    for route in &capabilities.routes {
        if route.target == CapabilityTarget::Unsupported {
            issues.push(AdapterCompatibilityIssue {
                adapter_id: descriptor.adapter_id.clone(),
                field: route.config_field(),
                reason: route.reason.clone(),
            });
        }
    }
    // Telemetry retains a first-error boundary, but valid incompatible input
    // still belongs in a diagnostic report rather than an input error.
    let telemetry_plan = match resolve_telemetry_plan(config, Some(descriptor)) {
        Ok(plan) => plan,
        Err(FabricError::AdapterDescriptorUnsupported { field, .. }) => {
            issues.push(AdapterCompatibilityIssue {
                adapter_id: descriptor.adapter_id.clone(),
                field: field.to_string(),
                reason: "the adapter does not declare the selected telemetry provider".to_string(),
            });
            None
        }
        Err(error) => return Err(error),
    };
    issues.sort_by(|a, b| (&a.field, &a.reason).cmp(&(&b.field, &b.reason)));
    issues.dedup();
    let telemetry_plan = if issues.is_empty() {
        telemetry_plan
    } else {
        None
    };
    Ok((issues, telemetry_plan))
}

fn incompatible<T>(
    descriptor: &AdapterDescriptor,
    field: String,
    reason: impl Into<String>,
) -> MetadataResult<T> {
    Err(MetadataValidationError::Compatibility(
        AdapterCompatibilityIssue {
            adapter_id: descriptor.adapter_id.clone(),
            field,
            reason: reason.into(),
        },
    ))
}

/// Resolve a typed Fabric config while retaining adapter incompatibilities for diagnostics.
#[doc(hidden)]
pub fn resolve_diagnostic_plan_from_config(
    config: FabricConfig,
    context: ResolveContext,
) -> Result<RunPlan> {
    resolve_diagnostic_plan_from_config_with_adapter_directories(config, context, &[])
}

/// Resolve a diagnostic plan with additional adapter descriptor directories.
#[doc(hidden)]
pub fn resolve_diagnostic_plan_from_config_with_adapter_directories(
    config: FabricConfig,
    context: ResolveContext,
    adapter_directories: &[PathBuf],
) -> Result<RunPlan> {
    resolve_run_plan_from_config_with_adapter_directories_mode(
        config,
        context,
        adapter_directories,
        false,
    )
}

fn resolve_run_plan_from_config_with_adapter_directories_mode(
    config: FabricConfig,
    context: ResolveContext,
    adapter_directories: &[PathBuf],
    enforce_compatibility: bool,
) -> Result<RunPlan> {
    validate_config(&config)?;
    let supplied_base_dir = context.base_dir;
    let base_dir = std::path::absolute(&supplied_base_dir)
        .map(normalize_path)
        .map_err(|source| FabricError::ResolveBaseDirectory {
            path: supplied_base_dir,
            source,
        })?;
    resolve_run_plan(config, base_dir, adapter_directories, enforce_compatibility)
}

fn read_json<T>(path: &Path) -> Result<T>
where
    T: for<'de> Deserialize<'de>,
{
    let raw = std::fs::read_to_string(path).map_err(|source| FabricError::Read {
        path: path.to_path_buf(),
        source,
    })?;
    serde_json::from_str(&raw).map_err(|source| FabricError::ParseJson {
        path: path.to_path_buf(),
        source,
    })
}

fn resolve_run_plan(
    config: FabricConfig,
    base_dir: PathBuf,
    installed_roots: &[PathBuf],
    enforce_compatibility: bool,
) -> Result<RunPlan> {
    let registry = DescriptorRegistry::from_config(&config, &base_dir, installed_roots)?;
    let (adapter_descriptor, adapter_target_descriptor) = resolve_descriptors(&config, &registry)?;
    let mut plan = resolve_selected_descriptors(
        config,
        base_dir,
        adapter_descriptor,
        adapter_target_descriptor,
        enforce_compatibility,
    )?;
    if let Some(guard) = plan.config.tools.as_ref().and_then(|t| t.guard.as_ref()) {
        let compiled = guard.compile(&plan.base_dir)?;
        plan.agent_config
            .tools
            .get_or_insert_with(Default::default)
            .guard = Some(compiled);
    }
    Ok(plan)
}

// Share validation between execution planning and metadata-only inspection,
// without allowing inspection to discover an execution origin.
fn resolve_selected_descriptors(
    config: FabricConfig,
    base_dir: PathBuf,
    adapter_descriptor: Option<ResolvedAdapterDescriptor>,
    adapter_target_descriptor: Option<ResolvedAdapterTargetDescriptor>,
    enforce_compatibility: bool,
) -> Result<RunPlan> {
    validate_harness_settings(&config, adapter_descriptor.as_ref())?;
    validate_workflow(&config, adapter_target_descriptor.as_ref())?;
    let descriptor = adapter_descriptor
        .as_ref()
        .map(|adapter| &adapter.descriptor);
    if enforce_compatibility {
        validate_adapter_config_compatibility(&config, descriptor)?;
    }
    validate_tool_definitions(&config, adapter_descriptor.as_ref())?;
    validate_agent_config_extensions(
        &config,
        adapter_descriptor.as_ref(),
        adapter_target_descriptor.as_ref(),
    )?;
    crate::tool_guard::validate_admission(&config, descriptor)?;
    let resolution = resolve_resolution(&config, descriptor)?;
    let environment_plan = resolve_environment_plan(&config, &base_dir);
    validate_runtime_artifacts(&config)?;
    validate_control_location(descriptor, environment_plan.as_ref())?;
    let capability_plan = resolve_capability_plan(&config, &base_dir, adapter_descriptor.as_ref());
    if enforce_compatibility {
        validate_capability_plan_compatibility(&capability_plan, descriptor)?;
    }
    let capabilities = resolve_runtime_capabilities(descriptor);
    let telemetry_plan = resolve_telemetry_plan(&config, descriptor)?;
    validate_relay_atif_metadata(&config, descriptor)
        .map_err(|error| metadata_error(error, adapter_descriptor.as_ref(), None))?;
    let agent_config = project_agent_config(
        &config,
        &capability_plan,
        descriptor,
        adapter_target_descriptor.as_ref(),
    );
    Ok(RunPlan {
        session_ref: None,
        agent_name: config.metadata.name.clone(),
        base_dir,
        config,
        agent_config,
        adapter_descriptor,
        adapter_target_descriptor,
        resolution,
        environment_plan,
        capability_plan,
        capabilities,
        telemetry_plan,
    })
}

fn validate_capability_plan_compatibility(
    capability_plan: &CapabilityPlan,
    descriptor: Option<&AdapterDescriptor>,
) -> Result<()> {
    let Some(route) = capability_plan
        .routes
        .iter()
        .find(|route| route.target == CapabilityTarget::Unsupported)
    else {
        return Ok(());
    };
    Err(FabricError::AdapterCompatibility {
        adapter_id: descriptor
            .map(|descriptor| descriptor.adapter_id.clone())
            .unwrap_or_else(|| "unknown".to_string()),
        field: route.config_field(),
        reason: route.reason.clone(),
    })
}

pub(crate) fn validate_adapter_config_compatibility(
    config: &FabricConfig,
    descriptor: Option<&AdapterDescriptor>,
) -> Result<()> {
    let Some(issue) = adapter_config_compatibility_issues(config, descriptor)
        .into_iter()
        .next()
    else {
        return Ok(());
    };
    Err(FabricError::AdapterCompatibility {
        adapter_id: issue.adapter_id,
        field: issue.field,
        reason: issue.reason,
    })
}

/// A configuration field unsupported by the selected adapter metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct AdapterCompatibilityIssue {
    /// Selected adapter identifier.
    pub adapter_id: String,
    /// NeMo Fabric configuration path.
    pub field: String,
    /// Value-free explanation of the incompatibility.
    pub reason: String,
}

/// Return normalized sampling fields that a legacy adapter still accepts through
/// its model extension schema.
pub(crate) fn legacy_model_sampling_extensions(
    model: &ModelConfig,
    descriptor: &AdapterDescriptor,
) -> BTreeMap<String, Value> {
    let Some(schema) = descriptor
        .extension_schemas
        .get(&AdapterExtensionPoint::Model)
    else {
        return BTreeMap::new();
    };
    let mut candidates = BTreeMap::new();
    if model.top_p.is_some()
        && !descriptor
            .config
            .accepts
            .contains(&AdapterConfigField::ModelTopP)
    {
        candidates.insert("top_p".to_string(), serde_json::json!(model.top_p));
    }
    if model.max_tokens.is_some()
        && !descriptor
            .config
            .accepts
            .contains(&AdapterConfigField::ModelMaxTokens)
    {
        candidates.insert(
            "max_tokens".to_string(),
            serde_json::json!(model.max_tokens),
        );
    }
    if candidates.is_empty() {
        return candidates;
    }

    let validator = jsonschema::validator_for(&Value::Object(schema.clone()))
        .expect("adapter extension schema was validated during descriptor resolution");
    let accepts = |legacy: &BTreeMap<String, Value>| {
        let mut extensions = model.extensions.clone();
        extensions.extend(legacy.clone());
        validator.is_valid(
            &serde_json::to_value(extensions)
                .expect("typed model extensions are always JSON serializable"),
        )
    };

    if accepts(&candidates) {
        return candidates;
    }
    for (name, value) in &candidates {
        let candidate = BTreeMap::from([(name.clone(), value.clone())]);
        if accepts(&candidate) {
            return candidate;
        }
    }
    BTreeMap::new()
}

pub(crate) fn adapter_config_compatibility_issues(
    config: &FabricConfig,
    descriptor: Option<&AdapterDescriptor>,
) -> Vec<AdapterCompatibilityIssue> {
    let Some(descriptor) = descriptor else {
        return Vec::new();
    };
    let accepts = |field: AdapterConfigField| descriptor.config.accepts.contains(&field);
    let incompatible = |field: String, reason: String| AdapterCompatibilityIssue {
        adapter_id: descriptor.adapter_id.clone(),
        reason,
        field,
    };
    let mut issues = Vec::new();

    if let Some(schema) = &descriptor.config_schema {
        match jsonschema::validator_for(&Value::Object(schema.clone())) {
            Ok(validator) => {
                let value = serde_json::to_value(config)
                    .expect("typed configuration is always JSON serializable");
                for error in validator.iter_errors(&value) {
                    let path = schema_error_path(&error, "config");
                    issues.push(incompatible(
                        path.strip_prefix("config.").unwrap_or(&path).to_string(),
                        // A cross-field error can contain the entire config instance.
                        // Report only its schema location, never configured values.
                        format!(
                            "{} (schema path: {})",
                            schema
                                .get("description")
                                .and_then(Value::as_str)
                                .unwrap_or("does not satisfy the adapter config schema"),
                            error.schema_path()
                        ),
                    ));
                }
            }
            Err(_) => issues.push(incompatible(
                "config_schema".to_string(),
                "the adapter config schema is invalid".to_string(),
            )),
        }
    }

    if let Some(system) = config
        .instructions
        .as_ref()
        .and_then(|instructions| instructions.system.as_ref())
    {
        if !accepts(AdapterConfigField::SystemInstructions) {
            issues.push(incompatible(
                "instructions.system".to_string(),
                "the adapter does not declare an equivalent native mapping".to_string(),
            ));
        } else if !descriptor
            .config
            .supports_system_instruction_mode(system.mode)
        {
            let supported = descriptor
                .config
                .supported_system_instruction_modes()
                .into_iter()
                .map(InstructionMode::as_str)
                .collect::<Vec<_>>()
                .join(", ");
            issues.push(incompatible(
                "instructions.system.mode".to_string(),
                format!(
                    "requested instruction mode is not supported; supported modes: {supported}"
                ),
            ));
        }
    }
    if config.runtime.keep_state && !accepts(AdapterConfigField::KeepState) {
        issues.push(incompatible(
            "runtime.keep_state".to_string(),
            "the adapter does not declare that it keeps its state in an agent-named folder"
                .to_string(),
        ));
    }
    if config.runtime.max_turns.is_some() && !accepts(AdapterConfigField::MaxTurns) {
        issues.push(incompatible(
            "runtime.max_turns".to_string(),
            "the adapter does not declare an equivalent native mapping".to_string(),
        ));
    }
    if config
        .tools
        .as_ref()
        .is_some_and(|tools| !tools.definitions.is_empty())
        && !accepts(AdapterConfigField::ToolDefinitions)
    {
        issues.push(incompatible(
            "tools.definitions".to_string(),
            "the adapter does not consume normalized tool definitions".to_string(),
        ));
    }
    if let Some(skills) = &config.skills {
        issues.extend(
            skill_support_issues(skills, Some(descriptor))
                .into_iter()
                .map(|(field, reason)| incompatible(field, reason)),
        );
    }
    if !config.models.is_empty() && !accepts(AdapterConfigField::Models) {
        issues.push(incompatible(
            "models".to_string(),
            "the adapter does not consume normalized model configuration".to_string(),
        ));
    }

    if accepts(AdapterConfigField::Models) {
        match (config.models.contains_key("default"), config.models.len()) {
            (true, _) | (false, 0 | 1) => {}
            (false, _) => {
                issues.push(incompatible(
                    "models".to_string(),
                    "multiple model roles are configured and no default role selects one"
                        .to_string(),
                ));
            }
        }

        if let Some(schema) = &descriptor.model_schema {
            let schema = Value::Object(schema.clone());
            let validator = jsonschema::validator_for(&schema)
                .expect("adapter model schema was validated during descriptor resolution");
            for (role, model) in &config.models {
                let legacy_extensions = legacy_model_sampling_extensions(model, descriptor);
                let mut value = serde_json::to_value(model)
                    .expect("typed model configuration is always JSON serializable");
                if let Some(object) = value.as_object_mut() {
                    for extension in model.extensions.keys() {
                        object.remove(extension);
                    }
                    for extension in legacy_extensions.keys() {
                        object.remove(extension);
                    }
                }
                for error in validator.iter_errors(&value) {
                    issues.push(incompatible(
                        schema_error_path(&error, &format!("models.{role}")),
                        schema_error_reason(&error, "adapter model schema"),
                    ));
                }
            }
        }

        for (role, model) in &config.models {
            let legacy_extensions = legacy_model_sampling_extensions(model, descriptor);
            if model.base_url.is_some() && !accepts(AdapterConfigField::ModelBaseUrl) {
                issues.push(incompatible(
                    format!("models.{role}.base_url"),
                    "the adapter does not declare custom endpoint support".to_string(),
                ));
            }
            if model.temperature.is_some() && !accepts(AdapterConfigField::ModelTemperature) {
                issues.push(incompatible(
                    format!("models.{role}.temperature"),
                    "the adapter does not declare an equivalent native mapping".to_string(),
                ));
            }
            if model.top_p.is_some()
                && !accepts(AdapterConfigField::ModelTopP)
                && !legacy_extensions.contains_key("top_p")
            {
                issues.push(incompatible(
                    format!("models.{role}.top_p"),
                    "the adapter does not declare an equivalent native mapping".to_string(),
                ));
            }
            if model.max_tokens.is_some()
                && !accepts(AdapterConfigField::ModelMaxTokens)
                && !legacy_extensions.contains_key("max_tokens")
            {
                issues.push(incompatible(
                    format!("models.{role}.max_tokens"),
                    "the adapter does not declare an equivalent native mapping".to_string(),
                ));
            }
        }
    }
    for (name, server) in config.mcp.iter().flat_map(|mcp| mcp.servers.iter()) {
        let required = match server.authentication.as_ref() {
            Some(McpAuthenticationConfig::OAuth2 { .. }) => {
                Some((AdapterConfigField::McpAuthOauth2, "mcp.auth.oauth2"))
            }
            Some(McpAuthenticationConfig::ServiceAccount { .. }) => Some((
                AdapterConfigField::McpAuthServiceAccount,
                "mcp.auth.service_account",
            )),
            None => None,
        };
        if let Some((field, capability)) = required
            && !accepts(field)
        {
            issues.push(incompatible(
                format!("mcp.servers.{name}.authentication"),
                format!("the adapter does not declare `{capability}` support"),
            ));
        }
    }
    if accepts(AdapterConfigField::Mcp) && !accepts(AdapterConfigField::McpToolFilters) {
        for (name, server) in config.mcp.iter().flat_map(|mcp| mcp.servers.iter()) {
            let field = if server.allowed_tools.is_some() {
                Some("allowed_tools")
            } else if !server.blocked_tools.is_empty() {
                Some("blocked_tools")
            } else {
                None
            };
            if let Some(field) = field {
                issues.push(incompatible(
                    format!("mcp.servers.{name}.{field}"),
                    "the adapter does not declare per-server MCP tool-filter support".to_string(),
                ));
            }
        }
    }
    issues
}

fn resolve_descriptors(
    config: &FabricConfig,
    registry: &DescriptorRegistry,
) -> Result<(
    Option<ResolvedAdapterDescriptor>,
    Option<ResolvedAdapterTargetDescriptor>,
)> {
    let target_record = config
        .workflow
        .as_ref()
        .map(|workflow| registry.target(&workflow.target_id))
        .transpose()?;
    let target_adapter_id = target_record.map(|record| record.descriptor.adapter_id.as_str());
    let harness_adapter_id = config
        .harness
        .as_ref()
        .map(|harness| harness.adapter_id.as_str());
    if let (Some(harness_adapter_id), Some(target_adapter_id)) =
        (harness_adapter_id, target_adapter_id)
        && harness_adapter_id != target_adapter_id
    {
        return invalid_config(
            "harness.adapter_id",
            format!(
                "selects `{harness_adapter_id}` but workflow target selects `{target_adapter_id}`"
            ),
        );
    }
    let adapter_id = target_adapter_id
        .or(harness_adapter_id)
        .expect("config validation requires an adapter selector");
    let adapter_record = registry.adapter(adapter_id)?;
    if let Some(target_record) = target_record {
        let target_type = target_record.descriptor.target_type();
        if !adapter_record
            .descriptor
            .target_types
            .contains(&target_type)
        {
            return Err(FabricError::AdapterDescriptorUnsupported {
                adapter_id: adapter_id.to_string(),
                field: "target_types",
                value: target_type.as_str().to_string(),
            });
        }
    }
    Ok((
        Some(ResolvedAdapterDescriptor {
            provenance: adapter_record.provenance.clone(),
            descriptor: adapter_record.descriptor.clone(),
        }),
        target_record.map(|record| ResolvedAdapterTargetDescriptor {
            provenance: record.provenance.clone(),
            descriptor: record.descriptor.clone(),
        }),
    ))
}

fn validate_adapter_descriptor_shape(descriptor: &AdapterDescriptor, path: &Path) -> Result<()> {
    if descriptor.contract_version.trim().is_empty() {
        return invalid_adapter_descriptor(path, "contract_version must not be empty");
    }
    if descriptor.contract_version != ADAPTER_CONTRACT_VERSION {
        return Err(FabricError::AdapterDescriptorUnsupported {
            adapter_id: descriptor.adapter_id.clone(),
            field: "contract_version",
            value: descriptor.contract_version.clone(),
        });
    }
    if descriptor.adapter_id.trim().is_empty() {
        return invalid_adapter_descriptor(path, "adapter_id must not be empty");
    }
    for legacy_field in ["harness", "workflow_schema"] {
        if descriptor.extensions.contains_key(legacy_field) {
            return invalid_adapter_descriptor(
                path,
                format!("legacy field `{legacy_field}` is not part of the adapter contract"),
            );
        }
    }
    if let Some(modes) = &descriptor.config.system_instruction_modes {
        if !descriptor
            .config
            .accepts
            .contains(&AdapterConfigField::SystemInstructions)
        {
            return invalid_adapter_descriptor(
                path,
                "config.system_instruction_modes requires config.accepts to include `instructions.system`",
            );
        }
        if modes.is_empty() {
            return invalid_adapter_descriptor(
                path,
                "config.system_instruction_modes must contain at least one mode",
            );
        }
        if modes
            .iter()
            .enumerate()
            .any(|(index, mode)| modes[..index].contains(mode))
        {
            return invalid_adapter_descriptor(
                path,
                "config.system_instruction_modes must not contain duplicate modes",
            );
        }
    }
    if let Some(guard) = &descriptor.tool_guard {
        guard.validate()?;
        if !descriptor
            .config
            .accepts
            .contains(&AdapterConfigField::ToolGuard)
        {
            return invalid_adapter_descriptor(
                path,
                "tool_guard requires config.accepts tools.guard",
            );
        }
    }
    if let Some(skills) = &descriptor.skills {
        // Public Rust structs can bypass custom deserializers. Reapply the
        // canonical skill contract, including directory-loading invariants.
        let value = serde_json::to_value(skills).map_err(FabricError::SerializeJson)?;
        let validated: AdapterSkillsSupport =
            serde_json::from_value(value).map_err(|_| FabricError::InvalidAdapterDescriptor {
                path: path.to_path_buf(),
                message: "skills metadata violates the adapter contract".to_string(),
            })?;
        // Flattened extension keys must not mask invalid typed field values.
        if &validated != skills {
            return invalid_adapter_descriptor(path, "skills metadata is not canonical");
        }
    }
    // A duplicate policy applies only between `skills.directories` entries,
    // which reach only adapters that load them.
    if let Some(skills) = &descriptor.skills
        && skills.duplicates.is_some()
        && skills.directory_loading.is_none()
    {
        return invalid_adapter_descriptor(
            path,
            "skills.duplicates requires skills.directory_loading",
        );
    }
    for (field, schema) in [
        ("config_schema", descriptor.config_schema.as_ref()),
        ("settings_schema", descriptor.settings_schema.as_ref()),
        ("model_schema", descriptor.model_schema.as_ref()),
        (
            "tool_definition_schema",
            descriptor.tool_definition_schema.as_ref(),
        ),
    ] {
        if let Some(schema) = schema {
            validate_adapter_object_schema(path, field, schema)?;
        }
    }
    for (point, schema) in &descriptor.extension_schemas {
        let field = format!("extension_schemas.{}", point.as_str());
        validate_adapter_object_schema(path, &field, schema)?;
    }
    Ok(())
}

fn validate_adapter_target_descriptor_shape(
    descriptor: &AdapterTargetDescriptor,
    path: &Path,
) -> Result<()> {
    if descriptor.contract_version != ADAPTER_CONTRACT_VERSION {
        return invalid_adapter_target_descriptor(
            path,
            format!(
                "contract_version must be `{ADAPTER_CONTRACT_VERSION}`, found `{}`",
                descriptor.contract_version
            ),
        );
    }
    if descriptor.id.trim().is_empty() {
        return invalid_adapter_target_descriptor(path, "id must not be empty");
    }
    if descriptor.adapter_id.trim().is_empty() {
        return invalid_adapter_target_descriptor(path, "adapter_id must not be empty");
    }
    let workflow = descriptor.target.workflow();
    if workflow.entrypoint.kind.trim().is_empty() {
        return invalid_adapter_target_descriptor(path, "spec.entrypoint.kind must not be empty");
    }
    if workflow.entrypoint.r#ref.trim().is_empty() {
        return invalid_adapter_target_descriptor(path, "spec.entrypoint.ref must not be empty");
    }
    if let Some(schema) = &workflow.settings_schema {
        validate_adapter_target_object_schema(path, "spec.settings_schema", schema)?;
    }
    Ok(())
}

fn validate_adapter_object_schema(
    path: &Path,
    field: &str,
    schema: &serde_json::Map<String, Value>,
) -> Result<()> {
    validate_descriptor_object_schema(field, schema, |message| {
        FabricError::InvalidAdapterDescriptor {
            path: path.to_path_buf(),
            message,
        }
    })
}

fn invalid_adapter_descriptor<T>(path: &Path, message: impl Into<String>) -> Result<T> {
    Err(FabricError::InvalidAdapterDescriptor {
        path: path.to_path_buf(),
        message: message.into(),
    })
}

fn validate_adapter_target_object_schema(
    path: &Path,
    field: &str,
    schema: &serde_json::Map<String, Value>,
) -> Result<()> {
    validate_descriptor_object_schema(field, schema, |message| {
        FabricError::InvalidAdapterTargetDescriptor {
            path: path.to_path_buf(),
            message,
        }
    })
}

fn validate_descriptor_object_schema(
    field: &str,
    schema: &serde_json::Map<String, Value>,
    invalid: impl Fn(String) -> FabricError,
) -> Result<()> {
    let schema = Value::Object(schema.clone());
    jsonschema::meta::options()
        .validate(&schema)
        .map_err(|error| invalid(format!("{field} is not valid JSON Schema: {error}")))?;
    let allows_object_instances = match schema.get("type") {
        Some(Value::String(root_type)) => root_type == "object",
        Some(Value::Array(root_types)) => root_types
            .iter()
            .any(|root_type| root_type.as_str() == Some("object")),
        _ => true,
    };
    if !allows_object_instances {
        return Err(invalid(format!(
            "{field} root type must allow object instances"
        )));
    }
    jsonschema::validator_for(&schema)
        .map_err(|error| invalid(format!("{field} could not be compiled: {error}")))?;
    Ok(())
}

fn invalid_adapter_target_descriptor<T>(path: &Path, message: impl Into<String>) -> Result<T> {
    Err(FabricError::InvalidAdapterTargetDescriptor {
        path: path.to_path_buf(),
        message: message.into(),
    })
}

pub(crate) fn validate_harness_settings(
    config: &FabricConfig,
    resolved: Option<&ResolvedAdapterDescriptor>,
) -> Result<()> {
    validate_harness_settings_metadata(config, resolved.map(|r| &r.descriptor)).map_err(|error| {
        match (metadata_error(error, resolved, None), resolved) {
            (FabricError::AdapterCompatibility { field, reason, .. }, Some(resolved)) => {
                FabricError::InvalidHarnessSettings {
                    adapter_id: resolved.descriptor.adapter_id.clone(),
                    descriptor_source: resolved.primary().source,
                    descriptor_path: resolved.primary().path.clone(),
                    settings_path: field,
                    reason,
                }
            }
            (error, _) => error,
        }
    })
}

fn validate_harness_settings_metadata(
    config: &FabricConfig,
    resolved: Option<&AdapterDescriptor>,
) -> MetadataResult<()> {
    let Some(resolved) = resolved else {
        return Ok(());
    };
    let Some(harness) = &config.harness else {
        return Ok(());
    };
    let Some(schema) = &resolved.settings_schema else {
        if harness.settings.is_empty() {
            return Ok(());
        }
        let name = harness
            .settings
            .keys()
            .min()
            .expect("non-empty settings have a key");
        return incompatible(
            resolved,
            format!("harness.settings.{name}"),
            "the resolved descriptor does not declare a settings_schema",
        );
    };

    let schema = Value::Object(schema.clone());
    let settings = Value::Object(harness.settings.clone());
    let validator = jsonschema::validator_for(&schema).map_err(|error| {
        MetadataValidationError::AdapterSchema(format!(
            "settings_schema could not be compiled: {error}"
        ))
    })?;
    if let Some(error) = validator.iter_errors(&settings).next() {
        let settings_path = schema_error_path(&error, "harness.settings");
        let reason = schema_error_reason(&error, "adapter settings schema");
        return incompatible(resolved, settings_path, reason);
    }
    Ok(())
}

pub(crate) fn validate_workflow(
    config: &FabricConfig,
    resolved: Option<&ResolvedAdapterTargetDescriptor>,
) -> Result<()> {
    validate_workflow_metadata(config, resolved.map(|r| &r.descriptor)).map_err(|error| {
        match (metadata_error(error, None, resolved), resolved) {
            (FabricError::AdapterCompatibility { field, reason, .. }, Some(resolved)) => {
                FabricError::InvalidWorkflow {
                    adapter_id: resolved.descriptor.adapter_id.clone(),
                    descriptor_source: resolved.primary().source,
                    descriptor_path: resolved.primary().path.clone(),
                    workflow_path: field,
                    reason,
                }
            }
            (error, _) => error,
        }
    })
}

fn validate_workflow_metadata(
    config: &FabricConfig,
    resolved: Option<&AdapterTargetDescriptor>,
) -> MetadataResult<()> {
    let (Some(workflow), Some(resolved)) = (&config.workflow, resolved) else {
        return Ok(());
    };
    let target = resolved.target.workflow();
    let Some(schema) = &target.settings_schema else {
        if workflow.settings.is_empty() {
            return Ok(());
        }
        let name = workflow
            .settings
            .keys()
            .min()
            .expect("non-empty settings have a key");
        return invalid_workflow_metadata(
            resolved,
            format!("workflow.settings.{name}"),
            "the resolved target descriptor does not declare a settings_schema",
        );
    };

    let schema = Value::Object(schema.clone());
    let settings = Value::Object(workflow.settings.clone());
    let validator = jsonschema::validator_for(&schema).map_err(|error| {
        MetadataValidationError::TargetSchema(format!(
            "spec.settings_schema could not be compiled: {error}"
        ))
    })?;
    if let Some(error) = validator.iter_errors(&settings).next() {
        let workflow_path = schema_error_path(&error, "workflow.settings");
        let reason = schema_error_reason(&error, "adapter target settings schema");
        return invalid_workflow_metadata(resolved, workflow_path, reason);
    }
    Ok(())
}

pub(crate) fn validate_tool_definitions(
    config: &FabricConfig,
    resolved: Option<&ResolvedAdapterDescriptor>,
) -> Result<()> {
    validate_tool_definitions_metadata(config, resolved.map(|r| &r.descriptor)).map_err(|error| {
        match (metadata_error(error, resolved, None), resolved) {
            (FabricError::AdapterCompatibility { field, reason, .. }, Some(resolved)) => {
                FabricError::InvalidToolDefinition {
                    adapter_id: resolved.descriptor.adapter_id.clone(),
                    descriptor_source: resolved.primary().source,
                    descriptor_path: resolved.primary().path.clone(),
                    definition_path: field,
                    reason,
                }
            }
            (error, _) => error,
        }
    })
}

fn validate_tool_definitions_metadata(
    config: &FabricConfig,
    resolved: Option<&AdapterDescriptor>,
) -> MetadataResult<()> {
    let Some(definitions) = config
        .tools
        .as_ref()
        .map(|tools| &tools.definitions)
        .filter(|definitions| !definitions.is_empty())
    else {
        return Ok(());
    };
    let Some(resolved) = resolved else {
        return Ok(());
    };
    let Some(schema) = &resolved.tool_definition_schema else {
        let name = definitions
            .keys()
            .next()
            .expect("non-empty definitions have a key");
        return incompatible(
            resolved,
            format!("tools.definitions.{name}"),
            "the resolved descriptor does not declare a tool_definition_schema",
        );
    };

    let schema = Value::Object(schema.clone());
    let validator = jsonschema::validator_for(&schema).map_err(|error| {
        MetadataValidationError::AdapterSchema(format!(
            "tool_definition_schema could not be compiled: {error}"
        ))
    })?;
    for (name, definition) in definitions {
        let mut value = serde_json::to_value(definition).map_err(FabricError::SerializeJson)?;
        if let Some(object) = value.as_object_mut() {
            for extension in definition.extensions.keys() {
                object.remove(extension);
            }
        }
        if let Some(error) = validator.iter_errors(&value).next() {
            let prefix = format!("tools.definitions.{name}");
            let definition_path = schema_error_path(&error, &prefix);
            let reason = schema_error_reason(&error, "adapter tool definition schema");
            return incompatible(resolved, definition_path, reason);
        }
    }
    Ok(())
}

pub(crate) fn validate_agent_config_extensions(
    config: &FabricConfig,
    resolved: Option<&ResolvedAdapterDescriptor>,
    target: Option<&ResolvedAdapterTargetDescriptor>,
) -> Result<()> {
    validate_agent_config_extensions_metadata(
        config,
        resolved.map(|r| &r.descriptor),
        target.map(|t| &t.descriptor),
    )
    .map_err(|error| extension_execution_error(error, resolved))
}

fn extension_execution_error(
    error: MetadataValidationError,
    resolved: Option<&ResolvedAdapterDescriptor>,
) -> FabricError {
    match (error, resolved) {
        (MetadataValidationError::ExtensionSchema(issue), Some(resolved)) => {
            FabricError::InvalidAdapterExtension {
                adapter_id: issue.adapter_id,
                descriptor_source: resolved.primary().source,
                descriptor_path: resolved.primary().path.clone(),
                extension_path: issue.field,
                reason: issue.reason,
            }
        }
        (error, _) => metadata_error(error, resolved, None),
    }
}

fn validate_agent_config_extensions_metadata(
    config: &FabricConfig,
    resolved: Option<&AdapterDescriptor>,
    target: Option<&AdapterTargetDescriptor>,
) -> MetadataResult<()> {
    let Some(resolved) = resolved else {
        return Ok(());
    };
    let mut validators = BTreeMap::new();

    validate_extension_block_metadata(
        resolved,
        AdapterExtensionPoint::AgentConfig,
        "extensions",
        &config.extensions,
        &mut validators,
    )?;
    if let Some(harness) = &config.harness {
        validate_extension_block_metadata(
            resolved,
            AdapterExtensionPoint::Harness,
            "harness",
            &harness.extensions,
            &mut validators,
        )?;
    }
    for (name, model) in &config.models {
        let mut extensions = model.extensions.clone();
        extensions.extend(legacy_model_sampling_extensions(model, &resolved));
        validate_extension_block_metadata(
            resolved,
            AdapterExtensionPoint::Model,
            &format!("models.{name}"),
            &extensions,
            &mut validators,
        )?;
    }
    if let Some(instructions) = &config.instructions {
        validate_extension_block_metadata(
            resolved,
            AdapterExtensionPoint::Instructions,
            "instructions",
            &instructions.extensions,
            &mut validators,
        )?;
        if let Some(system) = &instructions.system {
            validate_extension_block_metadata(
                resolved,
                AdapterExtensionPoint::Instruction,
                "instructions.system",
                &system.extensions,
                &mut validators,
            )?;
        }
    }
    validate_extension_block_metadata(
        resolved,
        AdapterExtensionPoint::Runtime,
        "runtime",
        &config.runtime.extensions,
        &mut validators,
    )?;
    if let Some(skills) = &config.skills {
        validate_extension_block_metadata(
            resolved,
            AdapterExtensionPoint::Skills,
            "skills",
            &skills.extensions,
            &mut validators,
        )?;
    }
    if let Some(mcp) = &config.mcp {
        validate_extension_block_metadata(
            resolved,
            AdapterExtensionPoint::Mcp,
            "mcp",
            &mcp.extensions,
            &mut validators,
        )?;
        for (name, server) in &mcp.servers {
            validate_extension_block_metadata(
                resolved,
                AdapterExtensionPoint::McpServer,
                &format!("mcp.servers.{name}"),
                &server.extensions,
                &mut validators,
            )?;
        }
    }
    if let Some(tools) = &config.tools {
        validate_extension_block_metadata(
            resolved,
            AdapterExtensionPoint::Tools,
            "tools",
            &tools.extensions,
            &mut validators,
        )?;
        for (name, definition) in &tools.definitions {
            validate_extension_block_metadata(
                resolved,
                AdapterExtensionPoint::ToolDefinition,
                &format!("tools.definitions.{name}"),
                &definition.extensions,
                &mut validators,
            )?;
        }
    }
    if let Some(workflow) = &config.workflow {
        validate_extension_block_metadata(
            resolved,
            AdapterExtensionPoint::Workflow,
            "workflow",
            &workflow.extensions,
            &mut validators,
        )?;
    }
    if let Some(target) = target {
        validate_extension_block_metadata(
            resolved,
            AdapterExtensionPoint::WorkflowEntrypoint,
            "workflow.entrypoint",
            &target.target.workflow().entrypoint.extensions,
            &mut validators,
        )?;
    }
    Ok(())
}

pub(crate) fn validate_agent_run_request_extensions(
    request: &AgentRunRequest,
    resolved: Option<&ResolvedAdapterDescriptor>,
) -> Result<()> {
    let Some(resolved) = resolved else {
        if request.extensions.is_empty() {
            return Ok(());
        }
        return Err(FabricError::AdapterCompatibility {
            adapter_id: "unresolved".to_string(),
            field: "request.extensions".to_string(),
            reason: "request extensions require a resolved adapter descriptor".to_string(),
        });
    };
    validate_extension_block(
        resolved,
        AdapterExtensionPoint::RunRequest,
        "request.extensions",
        &request.extensions,
        &mut BTreeMap::new(),
    )
}

pub(crate) fn validate_agent_run_result_extensions(
    result: &AgentRunResult,
    resolved: Option<&ResolvedAdapterDescriptor>,
) -> Result<()> {
    let Some(resolved) = resolved else {
        let has_extensions = !result.extensions.is_empty()
            || result
                .error
                .as_ref()
                .is_some_and(|error| !error.extensions.is_empty())
            || result
                .usage
                .as_ref()
                .is_some_and(|usage| !usage.extensions.is_empty())
            || result
                .artifacts
                .iter()
                .any(|artifact| !artifact.extensions.is_empty());
        if !has_extensions {
            return Ok(());
        }
        return Err(FabricError::AdapterCompatibility {
            adapter_id: "unresolved".to_string(),
            field: "result.extensions".to_string(),
            reason: "result extensions require a resolved adapter descriptor".to_string(),
        });
    };
    let mut validators = BTreeMap::new();
    validate_extension_block(
        resolved,
        AdapterExtensionPoint::RunResult,
        "result.extensions",
        &result.extensions,
        &mut validators,
    )?;
    if let Some(error) = &result.error {
        validate_extension_block(
            resolved,
            AdapterExtensionPoint::RunError,
            "result.error.extensions",
            &error.extensions,
            &mut validators,
        )?;
    }
    if let Some(usage) = &result.usage {
        validate_extension_block(
            resolved,
            AdapterExtensionPoint::Usage,
            "result.usage.extensions",
            &usage.extensions,
            &mut validators,
        )?;
    }
    for (index, artifact) in result.artifacts.iter().enumerate() {
        validate_extension_block(
            resolved,
            AdapterExtensionPoint::Artifact,
            &format!("result.artifacts.{index}.extensions"),
            &artifact.extensions,
            &mut validators,
        )?;
    }
    Ok(())
}

fn validate_extension_block(
    resolved: &ResolvedAdapterDescriptor,
    point: AdapterExtensionPoint,
    path: &str,
    extensions: &BTreeMap<String, Value>,
    validators: &mut BTreeMap<AdapterExtensionPoint, jsonschema::Validator>,
) -> Result<()> {
    validate_extension_block_metadata(&resolved.descriptor, point, path, extensions, validators)
        .map_err(|error| extension_execution_error(error, Some(resolved)))
}

fn validate_extension_block_metadata(
    resolved: &AdapterDescriptor,
    point: AdapterExtensionPoint,
    path: &str,
    extensions: &BTreeMap<String, Value>,
    validators: &mut BTreeMap<AdapterExtensionPoint, jsonschema::Validator>,
) -> MetadataResult<()> {
    if extensions.is_empty() {
        return Ok(());
    }
    let validator = match validators.entry(point) {
        Entry::Occupied(entry) => entry.into_mut(),
        Entry::Vacant(entry) => {
            let Some(schema) = resolved.extension_schemas.get(&point) else {
                return Err(MetadataValidationError::Compatibility(
                    AdapterCompatibilityIssue {
                        adapter_id: resolved.adapter_id.clone(),
                        field: path.to_string(),
                        reason: format!(
                            "the adapter descriptor does not declare an extension schema for {}",
                            point.as_str()
                        ),
                    },
                ));
            };
            let schema = Value::Object(schema.clone());
            let validator = jsonschema::validator_for(&schema).map_err(|error| {
                MetadataValidationError::AdapterSchema(format!(
                    "extension_schemas.{} could not be compiled: {error}",
                    point.as_str()
                ))
            })?;
            entry.insert(validator)
        }
    };
    let value = serde_json::to_value(extensions).map_err(FabricError::SerializeJson)?;
    if let Some(error) = validator.iter_errors(&value).next() {
        return Err(MetadataValidationError::ExtensionSchema(
            AdapterCompatibilityIssue {
                adapter_id: resolved.adapter_id.clone(),
                field: schema_error_path(&error, path),
                reason: schema_error_reason(&error, "adapter extension schema"),
            },
        ));
    }
    Ok(())
}

fn invalid_workflow_metadata<T>(
    target: &AdapterTargetDescriptor,
    field: String,
    reason: impl Into<String>,
) -> MetadataResult<T> {
    Err(MetadataValidationError::Compatibility(
        AdapterCompatibilityIssue {
            adapter_id: target.adapter_id.clone(),
            field,
            reason: reason.into(),
        },
    ))
}

fn schema_error_path(error: &jsonschema::ValidationError<'_>, prefix: &str) -> String {
    let mut segments = error
        .instance_path()
        .as_str()
        .split('/')
        .skip(1)
        .map(decode_json_pointer_segment)
        .collect::<Vec<_>>();
    match error.kind() {
        jsonschema::error::ValidationErrorKind::AdditionalProperties { unexpected }
        | jsonschema::error::ValidationErrorKind::UnevaluatedProperties { unexpected } => {
            if let Some(name) = unexpected.iter().min() {
                segments.push(name.clone());
            }
        }
        jsonschema::error::ValidationErrorKind::Required { property } => {
            if let Some(name) = property.as_str() {
                segments.push(name.to_string());
            }
        }
        _ => {}
    }
    if segments.is_empty() {
        prefix.to_string()
    } else {
        format!("{prefix}.{}", segments.join("."))
    }
}

fn decode_json_pointer_segment(segment: &str) -> String {
    segment.replace("~1", "/").replace("~0", "~")
}

fn schema_error_reason(error: &jsonschema::ValidationError<'_>, schema_name: &str) -> String {
    match error.kind() {
        jsonschema::error::ValidationErrorKind::AdditionalProperties { .. }
        | jsonschema::error::ValidationErrorKind::UnevaluatedProperties { .. } => {
            format!("is not declared by the {schema_name}")
        }
        jsonschema::error::ValidationErrorKind::Required { .. } => {
            format!("is required by the {schema_name}")
        }
        jsonschema::error::ValidationErrorKind::Type { .. } => {
            format!("has a type that is not accepted by the {schema_name}")
        }
        jsonschema::error::ValidationErrorKind::Enum { .. } => {
            format!("is not one of the values accepted by the {schema_name}")
        }
        jsonschema::error::ValidationErrorKind::ExclusiveMinimum { .. } => {
            format!("must be greater than the minimum declared by the {schema_name}")
        }
        _ => format!("does not satisfy the {schema_name}"),
    }
}

fn validate_control_location(
    _adapter_descriptor: Option<&AdapterDescriptor>,
    _environment_plan: Option<&EnvironmentPlan>,
) -> Result<()> {
    Ok(())
}

fn resolve_runtime_capabilities(descriptor: Option<&AdapterDescriptor>) -> RuntimeCapabilities {
    let implemented_runtime = descriptor.is_some_and(|descriptor| {
        matches!(
            descriptor.adapter_kind,
            AdapterKind::Process | AdapterKind::Python
        )
    });
    let descriptor_capabilities = descriptor
        .map(|descriptor| descriptor.capabilities.clone())
        .unwrap_or_default();
    RuntimeCapabilities {
        session_resume: implemented_runtime && descriptor_capabilities.session_resume,
        service: implemented_runtime && descriptor_capabilities.service,
        streaming: implemented_runtime && descriptor_capabilities.streaming,
        updates: implemented_runtime && descriptor_capabilities.updates,
        cancellation: implemented_runtime && descriptor_capabilities.cancellation,
        steering: implemented_runtime && descriptor_capabilities.steering,
        metadata: descriptor_capabilities.metadata,
    }
}

fn resolve_resolution(
    config: &FabricConfig,
    _adapter_descriptor: Option<&AdapterDescriptor>,
) -> Result<Option<ResolutionStrategy>> {
    Ok(config
        .harness
        .as_ref()
        .and_then(|harness| harness.resolution))
}

fn resolve_environment_plan(config: &FabricConfig, base_dir: &Path) -> Option<EnvironmentPlan> {
    let environment = config.environment.as_ref()?;
    Some(EnvironmentPlan {
        provider: environment.provider.clone(),
        control_location: environment.control_location,
        ownership: environment.ownership,
        workspace: environment
            .workspace
            .as_ref()
            .map(|workspace| environment_path(environment, base_dir, workspace)),
        artifacts: environment
            .artifacts
            .as_ref()
            .or_else(|| {
                (environment.provider == "local")
                    .then_some(config.runtime.artifacts.as_ref())
                    .flatten()
            })
            .map(|artifacts| environment_path(environment, base_dir, artifacts)),
        env: environment.env.clone(),
        env_names: environment.env_names.clone(),
        connection: environment.connection.clone(),
        metadata: environment.metadata.clone(),
        settings: environment.settings.clone(),
    })
}

fn environment_path(environment: &EnvironmentConfig, base_dir: &Path, path: &Path) -> PathBuf {
    if environment.provider == "local" {
        resolve_path(base_dir, path)
    } else {
        // Provider paths belong to the task. Do not resolve them on the host.
        path.to_path_buf()
    }
}

fn resolve_capability_plan(
    config: &FabricConfig,
    base_dir: &Path,
    descriptor: Option<&ResolvedAdapterDescriptor>,
) -> CapabilityPlan {
    resolve_capability_plan_metadata(config, base_dir, descriptor.map(|r| &r.descriptor))
}

fn resolve_capability_plan_metadata(
    config: &FabricConfig,
    base_dir: &Path,
    adapter_descriptor: Option<&AdapterDescriptor>,
) -> CapabilityPlan {
    let accepts = |field: AdapterConfigField| {
        adapter_descriptor
            .map(|adapter| adapter.config.accepts.contains(&field))
            .unwrap_or(false)
    };
    let skill_paths: Vec<PathBuf> = config
        .skills
        .as_ref()
        .map(|skills| {
            skills
                .paths
                .iter()
                .map(|path| resolve_path(base_dir, path))
                .collect()
        })
        .unwrap_or_default();
    let skills_are_native = !skill_paths.is_empty() && accepts(AdapterConfigField::Skills);
    let skill_directories: Option<Vec<SkillDirectory>> = config
        .skills
        .as_ref()
        .and_then(|skills| skills.directories.as_ref())
        .map(|directories| {
            directories
                .iter()
                .map(|entry| entry.with_path(resolve_path(base_dir, entry.path())))
                .collect()
        });
    let bundled_skills = config
        .skills
        .as_ref()
        .and_then(|skills| skills.bundled.clone());
    let skill_duplicates = config.skills.as_ref().and_then(|skills| skills.duplicates);
    let skill_issues = config
        .skills
        .as_ref()
        .map(|skills| skill_support_issues(skills, adapter_descriptor))
        .unwrap_or_default();
    let skill_issue = |field: &str| {
        skill_issues
            .iter()
            .find(|(issue, _)| {
                issue
                    .strip_prefix(field)
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with(['.', '[']))
            })
            .map(|(_, reason)| reason.clone())
    };
    let mcp_servers: BTreeMap<String, McpServerPlan> = config
        .mcp
        .as_ref()
        .map(|mcp| {
            mcp.servers
                .iter()
                .map(|(name, server)| {
                    (
                        name.clone(),
                        McpServerPlan {
                            transport: server.transport,
                            url: server.url.clone(),
                            args: server.args.clone(),
                            env: server.env.clone(),
                            authentication: server.authentication.clone(),
                            custom_headers: server.custom_headers.clone(),
                            exposure: server.exposure,
                            extensions: server.extensions.clone(),
                            allowed_tools: server.allowed_tools.clone(),
                            blocked_tools: server.blocked_tools.clone(),
                        },
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    let enabled_tools = config
        .tools
        .as_ref()
        .and_then(|tools| tools.enabled.clone());
    let blocked_tools = config
        .tools
        .as_ref()
        .map(|tools| tools.blocked.clone())
        .unwrap_or_default();
    let tool_definitions = config
        .tools
        .as_ref()
        .map(|tools| tools.definitions.clone())
        .unwrap_or_default();
    let tool_definitions_configured = !tool_definitions.is_empty();
    let enabled_tools_configured = enabled_tools.is_some();
    let blocked_tools_configured = !blocked_tools.is_empty();
    let tools_configured =
        tool_definitions_configured || enabled_tools_configured || blocked_tools_configured;
    let mut native = CapabilityTargetPlan::default();
    let managed = CapabilityTargetPlan::default();
    let mut unsupported = CapabilityTargetPlan::default();
    let mut routes = Vec::new();

    for (configured, support, field, description) in [
        (
            tool_definitions_configured,
            AdapterConfigField::ToolDefinitions,
            "tools.definitions",
            "named tool definitions",
        ),
        (
            enabled_tools_configured,
            AdapterConfigField::EnabledTools,
            "tools.enabled",
            "enabled-tools selection",
        ),
        (
            blocked_tools_configured,
            AdapterConfigField::BlockedTools,
            "tools.blocked",
            "blocked-tools policy",
        ),
    ] {
        if !configured {
            continue;
        }
        if accepts(support) {
            native.tools_configured = true;
            routes.push(CapabilityRoute {
                kind: CapabilityKind::Tools,
                name: field.to_string(),
                target: CapabilityTarget::HarnessNative,
                reason: format!(
                    "selected adapter explicitly supports the NeMo Fabric {description}"
                ),
            });
        } else {
            unsupported.tools_configured = true;
            routes.push(CapabilityRoute {
                kind: CapabilityKind::Tools,
                name: field.to_string(),
                target: CapabilityTarget::Unsupported,
                reason: format!(
                    "selected adapter does not explicitly declare {description} support and NeMo Fabric-managed enforcement is not implemented"
                ),
            });
        }
    }

    if !skill_paths.is_empty() {
        if skills_are_native {
            native.skill_paths = skill_paths.clone();
            routes.push(CapabilityRoute {
                kind: CapabilityKind::Skills,
                name: "skills".to_string(),
                target: CapabilityTarget::HarnessNative,
                reason: "selected adapter accepts NeMo Fabric skills config".to_string(),
            });
        } else {
            unsupported.skill_paths = skill_paths.clone();
            routes.push(CapabilityRoute {
                kind: CapabilityKind::Skills,
                name: "skills".to_string(),
                target: CapabilityTarget::Unsupported,
                reason: "selected adapter does not declare native skills support and NeMo Fabric-managed skills are not implemented".to_string(),
            });
        }
    }

    // An empty `directories` list asks for no external skills, so it only
    // reaches adapters that implement directory loading and never fails.
    let empty_directories_supported = accepts(AdapterConfigField::Skills)
        && adapter_descriptor
            .and_then(|adapter| adapter.skills.as_ref())
            .is_some_and(|skills| skills.directory_loading.is_some());
    let directories_requested = skill_directories
        .as_ref()
        .is_some_and(|directories| !directories.is_empty() || empty_directories_supported);
    for (requested, field, description) in [
        (
            directories_requested,
            "skills.directories",
            "structured skill directories",
        ),
        (
            bundled_skills.is_some(),
            "skills.bundled",
            "bundled-skill selection",
        ),
        (
            skill_duplicates.is_some(),
            "skills.duplicates",
            "skill duplicate policy",
        ),
    ] {
        if !requested {
            continue;
        }
        let issue = skill_issue(field);
        let target = if issue.is_some() {
            &mut unsupported
        } else {
            &mut native
        };
        match field {
            "skills.directories" => target.skill_directories = skill_directories.clone(),
            "skills.bundled" => target.bundled_skills = bundled_skills.clone(),
            _ => target.skill_duplicates = skill_duplicates,
        }
        routes.push(CapabilityRoute {
            kind: CapabilityKind::Skills,
            name: field.to_string(),
            target: if issue.is_some() {
                CapabilityTarget::Unsupported
            } else {
                CapabilityTarget::HarnessNative
            },
            reason: issue.unwrap_or_else(|| {
                format!("selected adapter declares support for the NeMo Fabric {description}")
            }),
        });
    }

    for (name, server) in &mcp_servers {
        let filters_configured = server.allowed_tools.is_some() || !server.blocked_tools.is_empty();
        let can_map_native = accepts(AdapterConfigField::Mcp)
            && (!filters_configured || accepts(AdapterConfigField::McpToolFilters))
            && matches!(server.exposure, McpExposure::HarnessNative);
        if can_map_native {
            native.mcp_servers.insert(name.clone(), server.clone());
            routes.push(CapabilityRoute {
                kind: CapabilityKind::Mcp,
                name: name.clone(),
                target: CapabilityTarget::HarnessNative,
                reason: format!(
                    "MCP server uses {} exposure and adapter accepts mcp",
                    mcp_exposure_name(server.exposure)
                ),
            });
        } else {
            unsupported.mcp_servers.insert(name.clone(), server.clone());
            routes.push(CapabilityRoute {
                kind: CapabilityKind::Mcp,
                name: name.clone(),
                target: CapabilityTarget::Unsupported,
                reason: match server.exposure {
                    McpExposure::FabricManaged => {
                        "MCP server explicitly requests NeMo Fabric-managed exposure but NeMo Fabric-managed MCP is not implemented".to_string()
                    }
                    _ if accepts(AdapterConfigField::Mcp)
                        && filters_configured
                        && !accepts(AdapterConfigField::McpToolFilters) =>
                    {
                        "MCP server configures tool filters but the selected adapter does not declare native MCP tool-filter support".to_string()
                    }
                    _ => "selected adapter does not declare native MCP support and NeMo Fabric-managed MCP is not implemented".to_string(),
                },
            });
        }
    }

    CapabilityPlan {
        tools: ToolsPlan {
            definitions: tool_definitions,
            enabled: enabled_tools,
            blocked: blocked_tools,
        },
        tools_configured,
        skill_paths,
        skill_directories,
        bundled_skills,
        skill_duplicates,
        mcp_servers,
        native,
        managed,
        unsupported,
        routes,
    }
}

fn mcp_exposure_name(exposure: McpExposure) -> &'static str {
    match exposure {
        McpExposure::HarnessNative => "harness_native",
        McpExposure::FabricManaged => "fabric_managed",
    }
}

fn resolve_telemetry_plan(
    config: &FabricConfig,
    adapter_descriptor: Option<&AdapterDescriptor>,
) -> Result<Option<TelemetryPlan>> {
    let Some(telemetry) = config.telemetry.as_ref() else {
        return Ok(None);
    };
    if telemetry.providers.is_empty() {
        return Ok(None);
    }
    let relay_provider = telemetry.providers.get(&TelemetryProvider::Relay);
    let native_provider = telemetry.providers.get(&TelemetryProvider::Native);
    let relay = config.relay.as_ref();
    let relay_enabled = relay_provider.is_some();
    let providers = TelemetryProvider::ALL
        .into_iter()
        .filter(|provider| telemetry.providers.contains_key(provider))
        .collect::<Vec<_>>();
    if let Some(descriptor) = adapter_descriptor {
        for provider in &providers {
            if !descriptor.telemetry.providers.contains_key(provider) {
                return Err(FabricError::AdapterDescriptorUnsupported {
                    adapter_id: descriptor.adapter_id.clone(),
                    field: "telemetry.providers",
                    value: provider.as_str().to_string(),
                });
            }
        }
    }
    let adapter_outputs = adapter_descriptor
        .map(|descriptor| {
            providers
                .iter()
                .filter_map(|provider| descriptor.telemetry.providers.get(provider))
                .flat_map(|support| support.outputs.iter().cloned())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect()
        })
        .unwrap_or_default();
    Ok(Some(TelemetryPlan {
        providers,
        relay_enabled,
        relay_project: relay_enabled
            .then(|| relay.and_then(|relay| relay.project.clone()))
            .flatten(),
        relay_output_dir: relay_enabled
            .then(|| relay.and_then(|relay| relay.output_dir.clone()))
            .flatten(),
        relay_config: relay_enabled
            .then(|| resolve_relay_plugin_config(relay, selected_model_name(config)))
            .flatten(),
        native_config: native_provider.and_then(|provider| provider.config.clone()),
        adapter_outputs,
    }))
}

fn selected_model_name(config: &FabricConfig) -> Option<&str> {
    config
        .models
        .get("default")
        .or_else(|| {
            (config.models.len() == 1)
                .then(|| config.models.values().next())
                .flatten()
        })
        .map(|model| model.model.as_str())
}

fn resolve_relay_plugin_config(
    relay: Option<&RelayConfig>,
    selected_model_name: Option<&str>,
) -> Option<Value> {
    let relay = relay?;
    let mut components = Vec::new();

    if let Some(observability) = relay.observability.as_ref() {
        let mut observability = observability.clone();
        if let Some(atif) = observability.atif.as_mut()
            && atif.model_name.is_none()
        {
            atif.model_name = Some(selected_model_name.unwrap_or("unknown").to_string());
        }
        components.push(serde_json::json!({
            "kind": "observability",
            "enabled": true,
            "config": serde_json::to_value(observability).unwrap_or(Value::Null),
        }));
    }

    for component in &relay.components {
        components.push(serde_json::to_value(component).unwrap_or(Value::Null));
    }

    let plugins = relay.extensions.get("plugins");
    if !components.is_empty() || relay.policy.is_some() || plugins.is_some() {
        let mut plugin_config = serde_json::json!({
            "version": 1,
            "components": components,
        });
        // Relay owns validation and activation of dynamic plugin manifests.
        if let Some(plugins) = plugins {
            plugin_config["plugins"] = plugins.clone();
        }
        if let Some(policy) = relay.policy.as_ref()
            && let Some(object) = plugin_config.as_object_mut()
        {
            object.insert(
                "policy".to_string(),
                serde_json::to_value(policy).unwrap_or(Value::Null),
            );
        }
        return Some(plugin_config);
    }

    None
}

fn resolve_path(root: &Path, path: &Path) -> PathBuf {
    let resolved = if path.is_absolute() {
        path.to_path_buf()
    } else {
        root.join(path)
    };
    normalize_path(resolved)
}

fn normalize_path(path: PathBuf) -> PathBuf {
    path.components()
        .filter(|component| !matches!(component, std::path::Component::CurDir))
        .collect()
}

/// Resolved NeMo Fabric run plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RunPlan {
    /// Native session to resume. Omission starts a fresh conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_ref: Option<crate::SessionRef>,
    /// Stable agent name.
    pub agent_name: String,
    /// Base directory used to resolve relative NeMo Fabric paths.
    pub base_dir: PathBuf,
    /// Complete typed NeMo Fabric config.
    pub config: FabricConfig,
    /// Configuration projected southbound to the selected adapter target.
    pub agent_config: AgentConfig,
    /// Adapter descriptor resolved for this plan, when configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_descriptor: Option<ResolvedAdapterDescriptor>,
    /// Adapter Target Descriptor resolved for this plan, when selected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_target_descriptor: Option<ResolvedAdapterTargetDescriptor>,
    /// Selected install or availability strategy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution: Option<ResolutionStrategy>,
    /// Resolved environment plan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment_plan: Option<EnvironmentPlan>,
    /// Resolved capability configuration.
    #[serde(default)]
    pub capability_plan: CapabilityPlan,
    /// Lifecycle behavior implemented by the selected runtime path.
    pub capabilities: RuntimeCapabilities,
    /// Resolved telemetry pass-through plan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub telemetry_plan: Option<TelemetryPlan>,
}

/// Lifecycle behavior implemented by a resolved runtime path.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RuntimeCapabilities {
    /// Whether the adapter implements durable native session creation and resume.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub session_resume: bool,
    /// Whether the selected runtime supports service lifecycle operations.
    #[serde(default)]
    pub service: bool,
    /// Whether invocations can emit progressive output.
    #[serde(default)]
    pub streaming: bool,
    /// Whether a running runtime can accept config updates.
    #[serde(default)]
    pub updates: bool,
    /// Whether an in-flight invocation can be cancelled.
    #[serde(default)]
    pub cancellation: bool,
    /// Whether an in-flight invocation can receive corrections.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub steering: bool,
    /// Additional adapter-specific capability metadata.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
}

/// Resolved environment plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EnvironmentPlan {
    /// Environment provider.
    pub provider: String,
    /// NeMo Fabric control location.
    pub control_location: ControlLocation,
    /// Environment resource ownership.
    pub ownership: EnvironmentOwnership,
    /// Resolved workspace path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace: Option<PathBuf>,
    /// Resolved artifact path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifacts: Option<PathBuf>,
    /// Environment variables visible to the harness and its tools.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    /// Names of environment variables whose values NeMo Fabric reads from its
    /// process environment when it starts or invokes the adapter.
    /// Changed values require restarting the runtime and any associated service.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub env_names: Vec<String>,
    /// Provider connection metadata.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub connection: serde_json::Map<String, Value>,
    /// Consumer-provided environment metadata.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub metadata: serde_json::Map<String, Value>,
    /// Provider-specific settings.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub settings: serde_json::Map<String, Value>,
}

/// Resolved capability configuration.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CapabilityPlan {
    /// Normalized tool policy.
    #[serde(default)]
    pub tools: ToolsPlan,
    /// Whether tool configuration was provided.
    #[serde(default)]
    pub tools_configured: bool,
    /// Resolved skill paths.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skill_paths: Vec<PathBuf>,
    /// Structured skill entries with paths resolved against the base directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skill_directories: Option<Vec<SkillDirectory>>,
    /// Bundled-skill selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundled_skills: Option<BundledSkills>,
    /// Duplicate-name policy between `skill_directories` entries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skill_duplicates: Option<SkillDuplicatePolicy>,
    /// MCP server exposure plan.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mcp_servers: BTreeMap<String, McpServerPlan>,
    /// Capabilities mapped into the harness-native surface.
    #[serde(default)]
    pub native: CapabilityTargetPlan,
    /// Capabilities that NeMo Fabric must expose or manage outside the native harness config.
    #[serde(default)]
    pub managed: CapabilityTargetPlan,
    /// Capabilities that are configured but not executable by this NeMo Fabric build.
    #[serde(default)]
    pub unsupported: CapabilityTargetPlan,
    /// Routing decisions made while planning the configured capabilities.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub routes: Vec<CapabilityRoute>,
}

/// Normalized tool policy for a run.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ToolsPlan {
    /// Named normalized tool and tool-group definitions.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub definitions: BTreeMap<String, ToolDefinitionConfig>,
    /// Adapter-native tool names to expose. `None` preserves the harness default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<Vec<String>>,
    /// Adapter-native tool names to block.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocked: Vec<String>,
}

/// Capabilities routed to one target.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CapabilityTargetPlan {
    /// Whether tool configuration was provided for this target.
    #[serde(default)]
    pub tools_configured: bool,
    /// Resolved skill paths for this target.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skill_paths: Vec<PathBuf>,
    /// Resolved structured skill entries for this target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skill_directories: Option<Vec<SkillDirectory>>,
    /// Bundled-skill selection for this target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundled_skills: Option<BundledSkills>,
    /// Duplicate-name policy for this target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skill_duplicates: Option<SkillDuplicatePolicy>,
    /// MCP servers for this target.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mcp_servers: BTreeMap<String, McpServerPlan>,
}

/// One capability execution assignment.
///
/// Routes apply to executable tool, skill, and MCP capabilities. Adapter-translated
/// scalar configuration is validated separately against [`AdapterConfigSupport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CapabilityRoute {
    /// Capability kind.
    pub kind: CapabilityKind,
    /// Capability name.
    pub name: String,
    /// Component responsible for executing the capability.
    pub target: CapabilityTarget,
    /// Human-readable reason for the selected route.
    pub reason: String,
}

impl CapabilityRoute {
    pub(crate) fn config_field(&self) -> String {
        match self.kind {
            CapabilityKind::Mcp => format!("mcp.servers.{}", self.name),
            // `skills` for paths; `skills.directories`, `skills.bundled` or
            // `skills.duplicates` for the structured fields.
            CapabilityKind::Skills | CapabilityKind::Tools => self.name.clone(),
        }
    }
}

/// Capability kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityKind {
    /// Tool config.
    Tools,
    /// Skills.
    Skills,
    /// MCP server.
    Mcp,
}

/// Component responsible for executing a configured capability.
///
/// This target describes execution ownership, not network routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityTarget {
    /// The selected adapter maps and executes the capability through its harness.
    HarnessNative,
    /// NeMo Fabric executes the capability outside the harness-native surface.
    FabricManaged,
    /// Neither the adapter nor NeMo Fabric can execute the configured capability.
    Unsupported,
}

/// Resolved MCP server exposure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct McpServerPlan {
    /// MCP transport.
    pub transport: McpTransport,
    /// MCP server URL for network transports or executable for stdio.
    pub url: String,
    /// Command-line arguments passed to an MCP stdio server process.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    /// Environment variables passed to an MCP stdio server process.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    /// Authentication used by an HTTP MCP server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authentication: Option<McpAuthenticationConfig>,
    /// HTTP headers passed to an MCP server.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub custom_headers: BTreeMap<String, String>,
    /// Exposure strategy.
    pub exposure: McpExposure,
    /// Additive MCP server fields from author config.
    #[serde(default, flatten)]
    pub extensions: BTreeMap<String, Value>,
    /// MCP tool names to expose. `None` exposes every discovered tool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_tools: Option<Vec<String>>,
    /// MCP tool names to block after applying the optional allowlist.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocked_tools: Vec<String>,
}

/// Resolved telemetry plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TelemetryPlan {
    /// Telemetry providers selected for this run.
    pub providers: Vec<TelemetryProvider>,
    /// Whether Relay is enabled.
    pub relay_enabled: bool,
    /// Relay project, when configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relay_project: Option<String>,
    /// Relay output directory, when configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relay_output_dir: Option<PathBuf>,
    /// Relay pass-through config.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relay_config: Option<Value>,
    /// Native telemetry pass-through config.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_config: Option<Value>,
    /// Telemetry outputs declared by the selected adapter descriptor.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub adapter_outputs: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_resume_capability_comes_from_the_adapter_descriptor() {
        for enabled in [None, Some(true), Some(false)] {
            let mut config = typed_config("nvidia.fabric.hermes");
            let settings = &mut config.harness.as_mut().unwrap().settings;
            settings.insert(
                "interfaces".into(),
                serde_json::json!({"api": {"port": 8642}}),
            );
            if let Some(enabled) = enabled {
                settings.insert("sdk".into(), serde_json::json!({"enabled": enabled}));
            }
            assert!(
                resolve_run_plan_from_config(config, ResolveContext::new(repository_root()))
                    .expect("resolve Hermes configuration")
                    .capabilities
                    .session_resume,
            );
        }
    }

    #[test]
    fn agent_config_round_trips_explicit_extensions() {
        let config: AgentConfig = serde_json::from_value(serde_json::json!({
            "extensions": {
                "profile": {
                    "enabled": true
                }
            }
        }))
        .expect("typed agent config");

        assert_eq!(config.extensions["profile"]["enabled"], true);
        assert_eq!(
            serde_json::to_value(config).expect("serialize agent config"),
            serde_json::json!({
                "extensions": {
                    "profile": {
                        "enabled": true
                    }
                }
            })
        );
    }

    #[test]
    fn agent_config_rejects_implicit_extensions() {
        let error = serde_json::from_value::<AgentConfig>(serde_json::json!({
            "implicit_extension": true
        }))
        .expect_err("implicit extension must fail");

        assert!(
            error
                .to_string()
                .contains("unknown field `implicit_extension`")
        );
    }

    #[test]
    fn host_inspection_uses_only_supplied_metadata_and_returns_no_execution_plan() {
        let path = repository_adapter_dir().join("python/hermes/hermes.fabric-adapter.json");
        let mut config = typed_config("nvidia.fabric.hermes");
        config.discovery = Some(DiscoveryConfig {
            local_paths: vec![PathBuf::from("/task-only/nonexistent-descriptor")],
            ..Default::default()
        });
        let inspection = inspect_adapter_config(
            config.clone(),
            &load_adapter_descriptor(&path).expect("descriptor"),
            None,
            true,
        )
        .expect("host inspection");
        assert_eq!(
            inspection.descriptor,
            load_adapter_descriptor(&path).expect("descriptor")
        );
        let value = serde_json::to_value(inspection).expect("inspection JSON");
        assert!(value.get("adapter_descriptor").is_none());
        assert!(value.get("adapter").is_none());
        assert!(value.get("config").is_none());
        config
            .harness
            .as_mut()
            .expect("harness")
            .settings
            .insert("not_a_supported_setting".to_string(), Value::Bool(true));
        assert!(
            inspect_adapter_config(
                config,
                &load_adapter_descriptor(&path).expect("descriptor"),
                None,
                true
            )
            .expect("valid incompatible settings")
            .issues
            .iter()
            .any(|issue| issue.field.starts_with("harness.settings"))
        );
        let mismatch = typed_config("nvidia.fabric.codex");
        assert!(
            inspect_adapter_config(
                mismatch,
                &load_adapter_descriptor(&path).expect("descriptor"),
                None,
                true
            )
            .is_err()
        );
    }

    #[test]
    fn host_workflow_inspection_uses_only_supplied_metadata() {
        let adapter_path = repository_adapter_dir().join("python/nooa/nooa.fabric-adapter.json");
        let target_path =
            repository_adapter_dir().join("python/nooa/targets/coding-agent.fabric-target.json");
        let target = load_adapter_target_descriptor(&target_path).expect("target metadata");
        let mut config = typed_config("nvidia.fabric.nooa");
        config.workflow = Some(WorkflowConfig {
            target_id: target.id.clone(),
            settings: serde_json::Map::new(),
            extensions: BTreeMap::new(),
        });
        config.discovery = Some(DiscoveryConfig {
            local_paths: vec![PathBuf::from("/task-only/nonexistent-descriptors")],
            ..Default::default()
        });
        let inspection = inspect_adapter_config(
            config.clone(),
            &load_adapter_descriptor(&adapter_path).expect("descriptor"),
            Some(&load_adapter_target_descriptor(&target_path).expect("target")),
            true,
        )
        .expect("supplied metadata validates without discovery");
        assert_eq!(inspection.target_descriptor, Some(target));
        let value = serde_json::to_value(inspection).expect("inspection JSON");
        assert!(value.get("adapter_target_descriptor").is_none());
        assert!(value.get("config").is_none());
        config.harness = None;
        inspect_adapter_config(
            config,
            &load_adapter_descriptor(&adapter_path).expect("descriptor"),
            Some(&load_adapter_target_descriptor(&target_path).expect("target")),
            true,
        )
        .expect("workflow alone selects the supplied adapter");
    }

    #[test]
    fn host_workflow_inspection_rejects_incomplete_mismatched_or_invalid_metadata() {
        let adapter_path = repository_adapter_dir().join("python/nooa/nooa.fabric-adapter.json");
        let target_path =
            repository_adapter_dir().join("python/nooa/targets/coding-agent.fabric-target.json");
        let mut config = typed_config("nvidia.fabric.nooa");
        assert!(
            inspect_adapter_config(
                config.clone(),
                &load_adapter_descriptor(&adapter_path).expect("descriptor"),
                Some(&load_adapter_target_descriptor(&target_path).expect("target")),
                true
            )
            .is_err()
        );
        config.workflow = Some(WorkflowConfig {
            target_id: "nvidia.nooa.coding-agent".to_string(),
            settings: serde_json::Map::new(),
            extensions: BTreeMap::new(),
        });
        assert!(
            inspect_adapter_config(
                config.clone(),
                &load_adapter_descriptor(&adapter_path).expect("descriptor"),
                None,
                true
            )
            .is_err()
        );
        let mut wrong_target = config.clone();
        wrong_target.workflow.as_mut().expect("workflow").target_id = "wrong.target".to_string();
        assert!(
            inspect_adapter_config(
                wrong_target,
                &load_adapter_descriptor(&adapter_path).expect("descriptor"),
                Some(&load_adapter_target_descriptor(&target_path).expect("target")),
                true
            )
            .is_err()
        );
        config
            .workflow
            .as_mut()
            .expect("workflow")
            .settings
            .insert("unsupported".to_string(), Value::Bool(true));
        assert!(
            inspect_adapter_config(
                config,
                &load_adapter_descriptor(&adapter_path).expect("descriptor"),
                Some(&load_adapter_target_descriptor(&target_path).expect("target")),
                true
            )
            .expect("valid incompatible settings")
            .issues
            .iter()
            .any(|issue| issue.field.starts_with("workflow.settings"))
        );
        let mut wrong_adapter = typed_config("nvidia.fabric.hermes");
        wrong_adapter.workflow = Some(WorkflowConfig {
            target_id: "nvidia.nooa.coding-agent".to_string(),
            settings: serde_json::Map::new(),
            extensions: BTreeMap::new(),
        });
        let hermes_path = repository_adapter_dir().join("python/hermes/hermes.fabric-adapter.json");
        assert!(
            inspect_adapter_config(
                wrong_adapter,
                &load_adapter_descriptor(&hermes_path).expect("descriptor"),
                Some(&load_adapter_target_descriptor(&target_path).expect("target")),
                true
            )
            .is_err()
        );
    }

    #[test]
    fn host_workflow_inspection_requires_adapter_target_type_support() {
        let original = repository_adapter_dir().join("python/nooa/nooa.fabric-adapter.json");
        let target_path =
            repository_adapter_dir().join("python/nooa/targets/coding-agent.fabric-target.json");
        let mut descriptor = load_adapter_descriptor(original).expect("adapter metadata");
        descriptor.target_types.clear();
        let mut config = typed_config("nvidia.fabric.nooa");
        config.workflow = Some(WorkflowConfig {
            target_id: "nvidia.nooa.coding-agent".to_string(),
            settings: serde_json::Map::new(),
            extensions: BTreeMap::new(),
        });
        let result = inspect_adapter_config(
            config,
            &descriptor,
            Some(&load_adapter_target_descriptor(&target_path).expect("target")),
            true,
        );
        let report = result.expect("unsupported target type is a compatibility issue");
        assert!(
            report
                .issues
                .iter()
                .any(|issue| issue.field == "workflow.target_id")
        );
        assert!(report.telemetry_plan.is_none());
    }

    #[test]
    fn host_inspection_aggregates_independent_issues_and_rejects_malformed_metadata() {
        let config: FabricConfig = serde_json::from_value(serde_json::json!({
            "schema_version": "fabric.agent/v1alpha1",
            "metadata": {"name": "inspection"},
            "runtime": {},
            "harness": {"adapter_id": "example.custom"},
            "models": {"default": {"provider": "openai", "model": "private-model", "temperature": 0.5}},
            "tools": {"enabled": ["private-tool"]},
            "mcp": {"servers": {"tools": {"transport": "stdio", "url": "private-command", "exposure": "harness_native"}}}
        }))
        .expect("config");
        let mut descriptor: AdapterDescriptor = serde_json::from_value(serde_json::json!({
            "contract_version": ADAPTER_CONTRACT_VERSION,
            "adapter_id": "example.custom",
            "adapter_kind": "python",
            "runner": {"module": "not_installed.adapter"},
            "config": {"accepts": ["models"]}
        }))
        .expect("descriptor");
        let report =
            inspect_adapter_config(config.clone(), &descriptor, None, true).expect("diagnostics");
        let fields: Vec<_> = report
            .issues
            .iter()
            .map(|issue| issue.field.as_str())
            .collect();
        assert!(fields.contains(&"models.default.temperature"));
        assert!(fields.contains(&"tools.enabled"));
        assert!(fields.iter().any(|field| field.starts_with("mcp.servers.")));
        assert!(fields.windows(2).all(|pair| pair[0] <= pair[1]));
        let serialized = serde_json::to_string(&report.issues).expect("issues JSON");
        for private in ["private-model", "private-tool", "private-command"] {
            assert!(!serialized.contains(private));
        }
        descriptor.model_schema = Some(
            serde_json::from_value(serde_json::json!({
                "type": "invalid"
            }))
            .expect("schema map"),
        );
        assert!(inspect_adapter_config(config.clone(), &descriptor, None, true).is_err());
    }

    #[test]
    fn supplied_skill_metadata_uses_the_deserialization_contract() {
        let original = load_adapter_descriptor(
            repository_adapter_dir().join("python/hermes/hermes.fabric-adapter.json"),
        )
        .expect("descriptor");
        let config = typed_config("nvidia.fabric.hermes");
        assert!(
            inspect_adapter_config(config.clone(), &original, None, true)
                .expect("valid metadata")
                .issues
                .is_empty()
        );
        for invalid in [
            "skill_file",
            "empty_entries",
            "duplicate_entries",
            "zero_depth",
            "required_fields",
            "empty_policies",
            "native_policy",
        ] {
            let mut descriptor = original.clone();
            let skills = descriptor.skills.as_mut().expect("skills");
            let loading = skills.directory_loading.as_mut().expect("loading");
            match invalid {
                "skill_file" => loading.skill_file = "OTHER.md".to_string(),
                "empty_entries" => loading.supported_entries.clear(),
                "duplicate_entries" => loading.supported_entries.push(loading.supported_entries[0]),
                "zero_depth" => {
                    loading.discovery.depth_limit = SkillDepthLimit::Fixed { levels: 0 }
                }
                "required_fields" => {
                    loading.parsing.required_frontmatter_fields = vec![" ".to_string()]
                }
                "empty_policies" => skills
                    .duplicates
                    .as_mut()
                    .expect("duplicates")
                    .supported_policies
                    .clear(),
                "native_policy" => {
                    skills.duplicates.as_mut().expect("duplicates").native = Some(" ".to_string())
                }
                _ => unreachable!(),
            }
            let wire = serde_json::to_value(&descriptor).expect("metadata JSON");
            assert!(
                serde_json::from_value::<AdapterDescriptor>(wire).is_err(),
                "{invalid}"
            );
            assert!(
                inspect_adapter_config(config.clone(), &descriptor, None, true).is_err(),
                "{invalid}"
            );
        }
    }

    #[test]
    fn rust_inspection_reports_relay_atif_and_rejects_malformed_input() {
        let mut descriptor = load_adapter_descriptor(
            repository_adapter_dir().join("python/hermes/hermes.fabric-adapter.json"),
        )
        .expect("descriptor");
        descriptor
            .telemetry
            .providers
            .get_mut(&TelemetryProvider::Relay)
            .expect("Relay")
            .outputs
            .clear();
        let mut config = typed_config("nvidia.fabric.hermes");
        config.telemetry = Some(
            serde_json::from_value(serde_json::json!({"providers": {"relay": {}}}))
                .expect("telemetry"),
        );
        config.relay = Some(
            serde_json::from_value(
                serde_json::json!({"observability": {"atif": {"enabled": true}}}),
            )
            .expect("Relay"),
        );
        let report =
            inspect_adapter_config(config.clone(), &descriptor, None, true).expect("diagnostics");
        assert!(report.issues.iter().any(
            |issue| issue.field == "telemetry.providers.relay" && issue.reason.contains("ATIF")
        ));
        assert!(report.telemetry_plan.is_none());
        assert!(
            matches!(inspect_adapter_config(config.clone(), &descriptor, None, false), Err(FabricError::AdapterCompatibility { field, .. }) if field == "telemetry.providers.relay")
        );
        config.relay = Some(serde_json::from_value(serde_json::json!({"components": [{"kind": "observability", "config": {"atif": {"enabled": "private-invalid-value"}}}]})).expect("generic Relay"));
        config.tools = Some(
            serde_json::from_value(serde_json::json!({"enabled": ["private-tool"]}))
                .expect("tools"),
        );
        descriptor
            .config
            .accepts
            .retain(|field| *field != AdapterConfigField::EnabledTools);
        for diagnostics in [false, true] {
            let error = inspect_adapter_config(config.clone(), &descriptor, None, diagnostics)
                .expect_err("malformed ATIF");
            assert!(
                matches!(&error, FabricError::InvalidConfig { field, .. } if field == "relay.components.0.config.atif.enabled")
            );
            assert!(!error.to_string().contains("private-invalid-value"));
        }
    }

    #[test]
    fn startup_metadata_schema_errors_keep_real_descriptor_paths() {
        let descriptor = load_adapter_descriptor(
            repository_adapter_dir().join("python/hermes/hermes.fabric-adapter.json"),
        )
        .expect("descriptor");
        let adapter_path = PathBuf::from("/host/adapters/hermes.fabric-adapter.json");
        let provenance = vec![DescriptorProvenance {
            source: DescriptorSource::ExplicitLocal,
            path: adapter_path.clone(),
            root: PathBuf::from("/host/adapters"),
        }];
        let invalid_schema = serde_json::json!({"type": "invalid"})
            .as_object()
            .expect("schema")
            .clone();
        for category in ["settings", "tools", "extensions"] {
            let mut resolved = ResolvedAdapterDescriptor {
                descriptor: descriptor.clone(),
                provenance: provenance.clone(),
            };
            let mut config = typed_config("nvidia.fabric.hermes");
            let result = match category {
                "settings" => {
                    resolved.descriptor.settings_schema = Some(invalid_schema.clone());
                    validate_harness_settings(&config, Some(&resolved))
                }
                "tools" => {
                    resolved.descriptor.tool_definition_schema = Some(invalid_schema.clone());
                    config.tools = Some(serde_json::from_value(serde_json::json!({"definitions": {"a": {"kind": "function", "ref": "a"}}})).expect("tools"));
                    validate_tool_definitions(&config, Some(&resolved))
                }
                _ => {
                    resolved
                        .descriptor
                        .extension_schemas
                        .insert(AdapterExtensionPoint::AgentConfig, invalid_schema.clone());
                    config.extensions.insert("a".to_string(), Value::Bool(true));
                    validate_agent_config_extensions(&config, Some(&resolved), None)
                }
            };
            assert!(
                matches!(result, Err(FabricError::InvalidAdapterDescriptor { path, .. }) if path == adapter_path),
                "{category}"
            );
        }
        let mut target = load_adapter_target_descriptor(
            repository_adapter_dir().join("python/nooa/targets/coding-agent.fabric-target.json"),
        )
        .expect("target");
        let AdapterTarget::Workflow(spec) = &mut target.target;
        spec.settings_schema = Some(invalid_schema);
        let target_path = PathBuf::from("/host/targets/coding-agent.fabric-target.json");
        let resolved = ResolvedAdapterTargetDescriptor {
            descriptor: target,
            provenance: vec![DescriptorProvenance {
                source: DescriptorSource::ExplicitLocal,
                path: target_path.clone(),
                root: PathBuf::from("/host/targets"),
            }],
        };
        let mut config = typed_config("nvidia.fabric.nooa");
        config.workflow = Some(
            serde_json::from_value(serde_json::json!({"target_id": "nvidia.nooa.coding-agent"}))
                .expect("workflow"),
        );
        assert!(
            matches!(validate_workflow(&config, Some(&resolved)), Err(FabricError::InvalidAdapterTargetDescriptor { path, .. }) if path == target_path)
        );
    }

    #[test]
    fn instruction_mode_diagnostics_do_not_echo_the_requested_mode() {
        let mut descriptor = load_adapter_descriptor(
            repository_adapter_dir().join("python/hermes/hermes.fabric-adapter.json"),
        )
        .expect("descriptor");
        descriptor.config.system_instruction_modes = Some(vec![InstructionMode::Replace]);
        let mut config = typed_config("nvidia.fabric.hermes");
        config.instructions = Some(serde_json::from_value(serde_json::json!({"system": {"content": "private instructions", "mode": "append"}})).expect("instructions"));
        let report = inspect_adapter_config(config, &descriptor, None, true).expect("report");
        let issue = report
            .issues
            .iter()
            .find(|issue| issue.field == "instructions.system.mode")
            .expect("mode issue");
        assert!(!issue.reason.contains("append"));
        assert!(issue.reason.contains("replace"));
    }

    fn typed_config(adapter_id: &str) -> FabricConfig {
        serde_json::from_value(serde_json::json!({
            "schema_version": "fabric.agent/v1alpha1",
            "metadata": {"name": "typed-agent"},
            "harness": {
                "adapter_id": adapter_id,
                "resolution": "preinstalled"
            },
            "runtime": {},
            "environment": {
                "provider": "local",
                "workspace": "workspace"
            },
            "skills": {"paths": ["skills/review"]}
        }))
        .expect("typed config")
    }

    #[test]
    fn transport_budgets_saturate_at_the_platform_ceiling() {
        let limits = ResponseLimits {
            max_response_bytes: u32::MAX,
            max_artifact_bytes: u32::MAX,
            ..Default::default()
        };
        let response = u128::from(u32::MAX) * 6 + 1024 * 1024;
        let artifact = u128::from(u32::MAX) * 8 + response;
        assert_eq!(
            limits.response_transport_bytes(),
            response.min(usize::MAX as u128) as usize
        );
        assert_eq!(
            limits.artifact_transport_bytes(),
            artifact.min(usize::MAX as u128) as usize
        );
    }

    #[test]
    fn response_transport_budget_matches_the_shared_python_fixture() {
        let cases: Vec<serde_json::Value> = serde_json::from_str(include_str!(
            "../../../tests/fixtures/response-transport-limits.json"
        ))
        .unwrap();
        for case in cases {
            let limits = ResponseLimits {
                max_response_bytes: case["max_response_bytes"].as_u64().unwrap() as u32,
                ..Default::default()
            };
            assert_eq!(
                limits.response_transport_bytes() as u128,
                u128::from(case["transport_bytes"].as_u64().unwrap()).min(usize::MAX as u128)
            );
        }
    }

    #[test]
    fn response_limit_defaults_validation_and_unknown_fields() {
        let limits: ResponseLimits =
            serde_json::from_value(serde_json::json!({"max_response_bytes": 8})).unwrap();
        assert_eq!(limits.max_response_bytes, 8);
        assert_eq!(limits.max_artifact_files, 16);
        assert_eq!(limits.max_artifact_bytes, 2 * 1024 * 1024);
        assert_eq!(limits.max_artifact_file_bytes, 1024 * 1024);
        assert!(
            serde_json::from_value::<ResponseLimits>(serde_json::json!({"max_response_byte": 8}))
                .is_err()
        );
        for field in [
            "max_response_bytes",
            "max_artifact_bytes",
            "max_artifact_files",
            "max_artifact_file_bytes",
        ] {
            for value in [
                serde_json::json!(0),
                serde_json::json!(-1),
                serde_json::json!(1.5),
                serde_json::json!(true),
                serde_json::json!("12"),
                Value::Null,
            ] {
                let mut config = typed_config("test.host");
                let value = serde_json::from_value(serde_json::json!({field: value}));
                match value {
                    Err(_) => {}
                    Ok(limits) => {
                        config.runtime.response_limits = Some(limits);
                        let error = validate_config(&config).expect_err("invalid limit");
                        assert!(
                            error
                                .to_string()
                                .contains(&format!("runtime.response_limits.{field}"))
                        );
                    }
                }
            }
        }
    }

    fn config_with_model(adapter_id: &str, provider: &str) -> FabricConfig {
        let mut config = typed_config(adapter_id);
        config.models.insert(
            "default".to_string(),
            ModelConfig {
                provider: provider.to_string(),
                model: "test-model".to_string(),
                temperature: None,
                top_p: None,
                max_tokens: None,
                api_key_env: None,
                base_url: None,
                settings: serde_json::Map::new(),
                extensions: BTreeMap::new(),
            },
        );
        config
    }

    fn typed_workflow() -> WorkflowConfig {
        serde_json::from_value(serde_json::json!({
            "target_id": "test.fabric.workflow",
            "settings": {
                "llm_name": "default"
            }
        }))
        .expect("typed workflow")
    }

    fn workflow_settings_schema() -> serde_json::Map<String, Value> {
        serde_json::json!({
            "type": "object",
            "properties": {
                "llm_name": {"type": "string"}
            },
            "additionalProperties": false
        })
        .as_object()
        .expect("object workflow settings schema")
        .clone()
    }

    fn resolved_adapter(path: PathBuf, descriptor: AdapterDescriptor) -> ResolvedAdapterDescriptor {
        ResolvedAdapterDescriptor {
            provenance: vec![DescriptorProvenance {
                source: DescriptorSource::Bundled,
                root: path.parent().expect("descriptor directory").to_path_buf(),
                path,
            }],
            descriptor,
        }
    }

    fn resolved_workflow_target(
        path: PathBuf,
        settings_schema: Option<serde_json::Map<String, Value>>,
    ) -> ResolvedAdapterTargetDescriptor {
        ResolvedAdapterTargetDescriptor {
            provenance: vec![DescriptorProvenance {
                source: DescriptorSource::Bundled,
                root: path.parent().expect("descriptor directory").to_path_buf(),
                path,
            }],
            descriptor: AdapterTargetDescriptor {
                contract_version: ADAPTER_CONTRACT_VERSION.to_string(),
                id: "test.fabric.workflow".to_string(),
                adapter_id: "test.fabric.adapter".to_string(),
                target: AdapterTarget::Workflow(WorkflowTargetSpec {
                    entrypoint: WorkflowEntrypointConfig {
                        kind: "workflow_registry".to_string(),
                        r#ref: "test_agent".to_string(),
                        extensions: BTreeMap::new(),
                    },
                    settings_schema,
                    extensions: BTreeMap::new(),
                }),
                extensions: BTreeMap::new(),
            },
        }
    }

    fn tool_definition_schema() -> serde_json::Map<String, Value> {
        serde_json::json!({
            "type": "object",
            "properties": {
                "kind": {"enum": ["function", "function_group"]},
                "ref": {"type": "string", "minLength": 1},
                "settings": {
                    "type": "object",
                    "properties": {
                        "llm": {"type": "string"}
                    },
                    "additionalProperties": false
                }
            },
            "required": ["kind", "ref"],
            "additionalProperties": false
        })
        .as_object()
        .expect("object tool definition schema")
        .clone()
    }

    fn repository_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    #[test]
    fn relay_dynamic_plugins_survive_telemetry_planning() {
        let plugins = serde_json::json!({
            "dynamic": [{
                "manifest": "/opt/switchyard/relay-plugin.toml",
                "enabled": true,
                "config": {"route": "canary"}
            }]
        });
        for with_observability in [false, true] {
            let mut config = config_with_model("nvidia.fabric.hermes", "nvidia");
            config.telemetry = Some(
                serde_json::from_value(serde_json::json!({
                    "providers": {"relay": {}}
                }))
                .expect("Relay telemetry config"),
            );
            let mut relay = serde_json::json!({"plugins": plugins});
            if with_observability {
                relay["observability"] = serde_json::json!({"atif": {"enabled": true}});
                relay["policy"] = serde_json::json!({"unknown_component": "error"});
                relay["components"] = serde_json::json!([{"kind": "custom"}]);
            }
            config.relay = Some(serde_json::from_value(relay).expect("Relay plugin config"));

            let telemetry = resolve_telemetry_plan(&config, None)
                .expect("resolved telemetry")
                .expect("telemetry plan");
            let resolved = telemetry.relay_config.expect("Relay plugin config");

            assert_eq!(resolved["version"], 1);
            assert_eq!(resolved["plugins"], plugins);
            let components = resolved["components"].as_array().expect("components");
            if with_observability {
                assert_eq!(components.len(), 2);
                assert_eq!(components[0]["kind"], "observability");
                assert_eq!(components[1]["kind"], "custom");
                assert_eq!(resolved["policy"]["unknown_component"], "error");
            } else {
                assert!(components.is_empty());
            }
        }
    }

    #[test]
    fn relay_observability_uses_v4_typed_endpoints() {
        let observability: RelayObservabilityConfig = serde_json::from_value(serde_json::json!({
            "atof": {
                "enabled": true,
                "sinks": [
                    {
                        "type": "file",
                        "output_directory": "artifacts/relay",
                        "filename": "events.atof.jsonl",
                        "mode": "overwrite"
                    },
                    {
                        "type": "stream",
                        "url": "http://localhost:4319/events",
                        "transport": "ndjson",
                        "header_env": {"authorization": "RELAY_AUTHORIZATION"},
                        "name": "live-events"
                    }
                ]
            },
            "opentelemetry": {
                "enabled": true,
                "endpoints": [
                    {
                        "type": "openinference",
                        "endpoint": "http://localhost:4318/v1/traces",
                        "header_env": {"authorization": "OTEL_AUTHORIZATION"}
                    }
                ]
            }
        }))
        .expect("Relay v4 observability config");

        let value = serde_json::to_value(observability).expect("serialized observability");
        assert_eq!(value["version"], 4);
        assert_eq!(value["atof"]["sinks"][0]["type"], "file");
        assert_eq!(value["atof"]["sinks"][1]["type"], "stream");
        assert_eq!(
            value["opentelemetry"]["endpoints"][0]["type"],
            "openinference"
        );
        assert_eq!(
            value["opentelemetry"]["endpoints"][0]["service_name"],
            "unknown_service"
        );
    }

    #[test]
    fn relay_plugin_config_keeps_explicit_atif_options_and_omits_unset_options() {
        let mut config = config_with_model("nvidia.fabric.hermes", "nvidia");
        config.telemetry = Some(
            serde_json::from_value(serde_json::json!({
                "providers": {"relay": {}}
            }))
            .expect("Relay telemetry config"),
        );

        for (atif, expected_observed, expected_requests) in [
            (serde_json::json!({"enabled": true}), None, None),
            (
                serde_json::json!({
                    "enabled": true,
                    "include_observed_events": false,
                    "include_llm_requests": true
                }),
                Some(false),
                Some(true),
            ),
        ] {
            config.relay = Some(
                serde_json::from_value(serde_json::json!({
                    "observability": {"atif": atif, "atof": {"enabled": false}}
                }))
                .expect("Relay observability config"),
            );
            let telemetry = resolve_telemetry_plan(&config, None)
                .expect("resolved telemetry")
                .expect("telemetry plan");
            let relay_config = telemetry.relay_config.expect("Relay plugin config");
            let observability = &relay_config["components"][0]["config"];

            assert_eq!(observability["atif"]["enabled"], true);
            assert_eq!(
                observability["atif"]["include_observed_events"].as_bool(),
                expected_observed,
            );
            assert_eq!(
                observability["atif"]["include_llm_requests"].as_bool(),
                expected_requests,
            );
            assert_eq!(observability["atof"]["enabled"], false);
        }
    }

    #[test]
    fn relay_atif_model_name_uses_selected_model_unless_overridden() {
        for (role, configured_model, model_name, expected) in [
            ("default", "test-model", None, "test-model"),
            ("review", "test-model", None, "test-model"),
            ("default", "openai/gpt-5-codex", None, "openai/gpt-5-codex"),
            (
                "default",
                "test-model",
                Some("trajectory-model"),
                "trajectory-model",
            ),
        ] {
            let mut config = config_with_model("nvidia.fabric.hermes", "nvidia");
            config
                .models
                .get_mut("default")
                .expect("default model")
                .model = configured_model.to_string();
            if role != "default" {
                let model = config.models.remove("default").expect("default model");
                config.models.insert(role.to_string(), model);
            }
            config.telemetry = Some(
                serde_json::from_value(serde_json::json!({
                    "providers": {"relay": {}}
                }))
                .expect("Relay telemetry config"),
            );
            let mut atif = serde_json::json!({"enabled": true});
            if let Some(model_name) = model_name {
                atif["model_name"] = serde_json::json!(model_name);
            }
            config.relay = Some(
                serde_json::from_value(serde_json::json!({
                    "observability": {"atif": atif}
                }))
                .expect("Relay ATIF config"),
            );

            let telemetry = resolve_telemetry_plan(&config, None)
                .expect("resolved telemetry")
                .expect("telemetry plan");
            let relay_config = telemetry.relay_config.expect("Relay plugin config");

            assert_eq!(
                relay_config["components"][0]["config"]["atif"]["model_name"],
                expected
            );
        }
    }

    #[test]
    fn relay_atif_model_name_is_unknown_when_no_model_is_configured() {
        let mut config = config_with_model("nvidia.fabric.hermes", "nvidia");
        config.models.clear();
        config.telemetry = Some(
            serde_json::from_value(serde_json::json!({
                "providers": {"relay": {}}
            }))
            .expect("Relay telemetry config"),
        );
        config.relay = Some(
            serde_json::from_value(serde_json::json!({
                "observability": {"atif": {"enabled": true}}
            }))
            .expect("Relay ATIF config"),
        );

        let telemetry = resolve_telemetry_plan(&config, None)
            .expect("resolved telemetry")
            .expect("telemetry plan");
        let relay_config = telemetry.relay_config.expect("Relay plugin config");

        assert_eq!(
            relay_config["components"][0]["config"]["atif"]["model_name"],
            "unknown"
        );
    }

    #[test]
    fn relay_opentelemetry_deserializes_complete_typed_v4_config() {
        let opentelemetry: RelayOpenTelemetryConfig = serde_json::from_value(serde_json::json!({
            "enabled": true,
            "endpoints": [
                {
                    "type": "openinference",
                    "endpoint": "http://localhost:4318/v1/traces",
                    "mark_projection": "event",
                    "mark_exclude_names": ["llm.chunk", "tool.result"],
                    "attribute_mappings": [{"source": "target"}],
                    "transport": "grpc",
                    "service_name": "fabric",
                    "service_namespace": "evaluation",
                    "service_version": "1.0.0",
                    "instrumentation_scope": "nemo.fabric",
                    "timeout_millis": 5000,
                    "headers": {"authorization": "Bearer token"},
                    "header_env": {"x-api-key": "API_KEY"},
                    "resource_attributes": {"deployment.environment": "test"}
                }
            ]
        }))
        .expect("complete Relay v4 OpenTelemetry config");

        assert!(opentelemetry.enabled);
        assert!(opentelemetry.extensions.is_empty());
        let [endpoint] = opentelemetry.endpoints.as_slice() else {
            panic!("expected one typed OpenTelemetry endpoint");
        };
        assert_eq!(
            endpoint.r#type,
            RelayOpenTelemetryEndpointType::Openinference
        );
        assert_eq!(endpoint.transport, RelayOtlpTransport::Grpc);
        assert_eq!(endpoint.service_name, "fabric");
        assert!(endpoint.extensions.is_empty());
    }

    #[test]
    fn relay_observability_rejects_versions_before_v4() {
        for version in [2, 3] {
            let error = serde_json::from_value::<RelayObservabilityConfig>(serde_json::json!({
                "version": version,
                "atif": {"enabled": true}
            }))
            .expect_err("Relay observability config before v4 must fail");

            assert!(error.to_string().contains(&format!(
                "NeMo Fabric requires Relay observability config version 4; found {version}"
            )));
        }
    }

    #[test]
    fn generic_relay_observability_component_rejects_versions_before_v4() {
        for component_config in [
            BTreeMap::from([("version".to_string(), serde_json::json!(2))]),
            BTreeMap::from([("version".to_string(), serde_json::json!(3))]),
            BTreeMap::from([
                ("version".to_string(), serde_json::json!(2)),
                (
                    "opentelemetry".to_string(),
                    serde_json::json!({
                        "enabled": true,
                        "endpoint": "http://localhost:4318/v1/traces"
                    }),
                ),
            ]),
        ] {
            let mut config = typed_config("nvidia.fabric.hermes");
            config.relay = Some(RelayConfig {
                components: vec![RelayComponentConfig {
                    kind: "observability".to_string(),
                    enabled: true,
                    config: component_config,
                    extensions: BTreeMap::new(),
                }],
                ..RelayConfig::default()
            });

            let error = validate_config(&config).expect_err("pre-v4 component must fail");
            assert!(matches!(
                &error,
                FabricError::InvalidConfig { field, .. }
                    if field == "relay.components.0.config.version"
            ));
            assert!(
                error
                    .to_string()
                    .contains("NeMo Fabric requires Relay observability config version 4")
            );
        }
    }

    #[test]
    fn generic_relay_observability_component_accepts_implicit_v4() {
        let mut config = typed_config("nvidia.fabric.hermes");
        config.relay = Some(RelayConfig {
            components: vec![RelayComponentConfig {
                kind: "observability".to_string(),
                enabled: true,
                config: BTreeMap::new(),
                extensions: BTreeMap::new(),
            }],
            ..RelayConfig::default()
        });

        validate_config(&config).expect("Relay 0.9 and 0.10 default a missing version to v4");
    }

    #[test]
    fn generic_relay_observability_component_requires_enabled_endpoint_or_file_sink() {
        for (opentelemetry, valid) in [
            (serde_json::json!({"enabled": true}), false),
            (serde_json::json!({"enabled": true, "endpoints": []}), false),
            (
                serde_json::json!({"enabled": true, "file_sinks": []}),
                false,
            ),
            (serde_json::json!({"enabled": false, "endpoints": []}), true),
            (
                serde_json::json!({"enabled": true, "file_sinks": [{"type": "openinference"}]}),
                true,
            ),
        ] {
            let mut config = typed_config("nvidia.fabric.hermes");
            config.relay = Some(RelayConfig {
                components: vec![RelayComponentConfig {
                    kind: "observability".to_string(),
                    enabled: true,
                    config: BTreeMap::from([
                        ("version".to_string(), serde_json::json!(4)),
                        ("opentelemetry".to_string(), opentelemetry),
                    ]),
                    extensions: BTreeMap::new(),
                }],
                ..RelayConfig::default()
            });

            if valid {
                validate_config(&config).expect("exporter has a destination or is disabled");
            } else {
                let error = validate_config(&config)
                    .expect_err("enabled exporter needs an endpoint or file sink");
                assert!(matches!(
                    error,
                    FabricError::InvalidConfig { field, .. }
                        if field == "relay.components.0.config.opentelemetry.endpoints"
                ));
            }
        }
    }

    #[test]
    fn generic_relay_observability_component_rejects_invalid_endpoint() {
        for endpoint in [
            serde_json::json!({"type": "openinference"}),
            serde_json::json!({"type": "openinference", "endpoint": null}),
            serde_json::json!({"type": "openinference", "endpoint": 42}),
            serde_json::json!({"type": "openinference", "endpoint": ""}),
            serde_json::json!({"type": "openinference", "endpoint": " \t"}),
        ] {
            let mut config = typed_config("nvidia.fabric.hermes");
            config.relay = Some(RelayConfig {
                components: vec![RelayComponentConfig {
                    kind: "observability".to_string(),
                    enabled: true,
                    config: BTreeMap::from([
                        ("version".to_string(), serde_json::json!(4)),
                        (
                            "opentelemetry".to_string(),
                            serde_json::json!({
                                "enabled": true,
                                "endpoints": [
                                    {
                                        "type": "full",
                                        "endpoint": "http://localhost:4318/v1/traces"
                                    },
                                    endpoint
                                ]
                            }),
                        ),
                    ]),
                    extensions: BTreeMap::new(),
                }],
                ..RelayConfig::default()
            });

            let error = validate_config(&config).expect_err("invalid endpoint must fail");
            assert!(matches!(
                error,
                FabricError::InvalidConfig { field, .. }
                    if field == "relay.components.0.config.opentelemetry.endpoints.1.endpoint"
            ));
        }
    }

    #[test]
    fn generic_relay_observability_component_accepts_endpoint_types() {
        let mut config = typed_config("nvidia.fabric.hermes");
        config.relay = Some(RelayConfig {
            components: vec![RelayComponentConfig {
                kind: "observability".to_string(),
                enabled: true,
                config: BTreeMap::from([
                    ("version".to_string(), serde_json::json!(4)),
                    (
                        "opentelemetry".to_string(),
                        serde_json::json!({
                            "endpoints": [
                                {
                                    "type": "full",
                                    "endpoint": "http://localhost:4318/v1/traces"
                                },
                                {
                                    "type": "gen_ai",
                                    "endpoint": "http://localhost:4318/v1/traces"
                                },
                                {
                                    "type": "openinference",
                                    "endpoint": "http://localhost:4318/v1/traces"
                                }
                            ]
                        }),
                    ),
                ]),
                extensions: BTreeMap::new(),
            }],
            ..RelayConfig::default()
        });

        validate_config(&config).expect("all Relay endpoint types must pass");
    }

    #[test]
    fn generic_relay_observability_component_rejects_malformed_opentelemetry() {
        for (opentelemetry, expected_field) in [
            (
                serde_json::json!(false),
                "relay.components.0.config.opentelemetry",
            ),
            (
                serde_json::json!({"enabled": "true"}),
                "relay.components.0.config.opentelemetry.enabled",
            ),
            (
                serde_json::json!({"endpoints": null}),
                "relay.components.0.config.opentelemetry.endpoints",
            ),
            (
                serde_json::json!({"endpoints": "endpoint"}),
                "relay.components.0.config.opentelemetry.endpoints",
            ),
            (
                serde_json::json!({"file_sinks": null}),
                "relay.components.0.config.opentelemetry.file_sinks",
            ),
            (
                serde_json::json!({"endpoints": [false]}),
                "relay.components.0.config.opentelemetry.endpoints.0",
            ),
            (
                serde_json::json!({
                    "endpoints": [{"endpoint": "http://localhost:4318/v1/traces"}]
                }),
                "relay.components.0.config.opentelemetry.endpoints.0.type",
            ),
            (
                serde_json::json!({
                    "endpoints": [{
                        "type": "zipkin",
                        "endpoint": "http://localhost:4318/v1/traces"
                    }]
                }),
                "relay.components.0.config.opentelemetry.endpoints.0.type",
            ),
        ] {
            let mut config = typed_config("nvidia.fabric.hermes");
            config.relay = Some(RelayConfig {
                components: vec![RelayComponentConfig {
                    kind: "observability".to_string(),
                    enabled: true,
                    config: BTreeMap::from([
                        ("version".to_string(), serde_json::json!(4)),
                        ("opentelemetry".to_string(), opentelemetry),
                    ]),
                    extensions: BTreeMap::new(),
                }],
                ..RelayConfig::default()
            });

            let error = validate_config(&config).expect_err("malformed config must fail");
            assert!(matches!(
                error,
                FabricError::InvalidConfig { field, .. } if field == expected_field
            ));
        }
    }

    #[test]
    fn enabled_relay_opentelemetry_requires_an_endpoint_or_file_sink() {
        for (file_sinks, invalid_field) in [
            (None, Some("relay.observability.opentelemetry.endpoints")),
            (
                Some(serde_json::json!([])),
                Some("relay.observability.opentelemetry.endpoints"),
            ),
            (
                Some(serde_json::json!(null)),
                Some("relay.observability.opentelemetry.file_sinks"),
            ),
            (Some(serde_json::json!([{"type": "openinference"}])), None),
        ] {
            let mut config = typed_config("nvidia.fabric.hermes");
            config.relay = Some(RelayConfig {
                observability: Some(RelayObservabilityConfig {
                    opentelemetry: Some(RelayOpenTelemetryConfig {
                        enabled: true,
                        extensions: BTreeMap::from_iter(
                            file_sinks.map(|file_sinks| ("file_sinks".to_string(), file_sinks)),
                        ),
                        ..RelayOpenTelemetryConfig::default()
                    }),
                    ..RelayObservabilityConfig::default()
                }),
                ..RelayConfig::default()
            });

            let result = validate_config(&config);
            match invalid_field {
                None => result.expect("a file sink needs no endpoint"),
                Some(invalid_field) => assert!(matches!(
                    result,
                    Err(FabricError::InvalidConfig { field, .. }) if field == invalid_field
                )),
            }
        }
    }

    #[test]
    fn relay_observability_rejects_removed_v2_exporter_fields() {
        let mut config = typed_config("nvidia.fabric.hermes");
        config.relay = Some(RelayConfig {
            observability: Some(
                serde_json::from_value(serde_json::json!({
                    "version": 4,
                    "openinference": {
                        "enabled": true,
                        "endpoint": "http://localhost:6006/v1/traces"
                    }
                }))
                .expect("additive field deserializes before semantic validation"),
            ),
            ..RelayConfig::default()
        });

        let error = validate_config(&config).expect_err("removed exporter must fail");
        assert!(matches!(
            error,
            FabricError::InvalidConfig { field, .. }
                if field == "relay.observability.openinference"
        ));
    }

    #[test]
    fn mcp_server_args_and_env_survive_capability_planning() {
        let mut config = typed_config("nvidia.fabric.hermes");
        config.skills = None;
        config.mcp = Some(McpConfig {
            servers: BTreeMap::from([(
                "analyzer".to_string(),
                serde_json::from_value(serde_json::json!({
                    "transport": "stdio",
                    "url": "/tmp/analyzer-mcp",
                    "exposure": "harness_native",
                    "env": {"NVIDIA_API_KEY": "${NVIDIA_API_KEY}"},
                    "args": ["--stdio"]
                }))
                .expect("mcp server with args and env"),
            )]),
            extensions: BTreeMap::new(),
        });

        let plan = resolve_run_plan_from_config(config, ResolveContext::new(repository_root()))
            .expect("hermes plan with mcp args and env");

        let server = plan
            .capability_plan
            .native
            .mcp_servers
            .get("analyzer")
            .expect("native analyzer mcp server");
        assert_eq!(server.transport, McpTransport::Stdio);
        assert_eq!(server.url, "/tmp/analyzer-mcp");
        assert_eq!(server.exposure, McpExposure::HarnessNative);
        assert_eq!(server.args, vec!["--stdio".to_string()]);
        assert_eq!(
            server.env,
            BTreeMap::from([(
                "NVIDIA_API_KEY".to_string(),
                "${NVIDIA_API_KEY}".to_string()
            )])
        );
        assert!(server.extensions.is_empty());
    }

    #[test]
    fn mcp_env_requires_stdio_transport() {
        for transport in [McpTransport::Sse, McpTransport::StreamableHttp] {
            let mut config = typed_config("nvidia.fabric.hermes");
            config.mcp = Some(McpConfig {
                servers: BTreeMap::from([(
                    "docs".to_string(),
                    McpServerConfig {
                        transport,
                        url: "https://mcp.example".to_string(),
                        args: Vec::new(),
                        env: BTreeMap::from([("MCP_SECRET".to_string(), "secret".to_string())]),
                        authentication: None,
                        custom_headers: BTreeMap::new(),
                        exposure: McpExposure::HarnessNative,
                        allowed_tools: None,
                        blocked_tools: Vec::new(),
                        extensions: BTreeMap::new(),
                    },
                )]),
                extensions: BTreeMap::new(),
            });

            let error = resolve_run_plan_from_config(
                config,
                ResolveContext::new("/tmp/fabric-invalid-mcp-env"),
            )
            .expect_err("HTTP MCP env must be rejected");

            assert!(matches!(
                error,
                FabricError::InvalidConfig { field, .. }
                    if field == "mcp.servers.docs.env"
            ));
        }
    }

    #[test]
    fn mcp_transport_rejects_unknown_values() {
        let error = serde_json::from_value::<McpServerConfig>(serde_json::json!({
            "transport": "websocket",
            "url": "https://mcp.example",
            "exposure": "harness_native"
        }))
        .expect_err("unknown MCP transport");

        assert!(error.to_string().contains("unknown variant `websocket`"));
    }

    #[test]
    fn mcp_transport_as_str_matches_serialized_value() {
        for transport in [
            McpTransport::Stdio,
            McpTransport::Sse,
            McpTransport::StreamableHttp,
        ] {
            assert_eq!(
                serde_json::to_value(transport).expect("serialize MCP transport"),
                transport.as_str()
            );
        }
    }

    #[test]
    fn mcp_oauth_authentication_rejects_unknown_fields() {
        let error = serde_json::from_value::<McpAuthenticationConfig>(serde_json::json!({
            "type": "oauth2",
            "client_id": "fabric-client",
            "unknown": true
        }))
        .expect_err("unknown OAuth field");

        assert!(error.to_string().contains("unknown field `unknown`"));
    }

    #[test]
    fn mcp_service_account_authentication_rejects_unknown_fields() {
        let error = serde_json::from_value::<McpAuthenticationConfig>(serde_json::json!({
            "type": "service_account",
            "client_id": "fabric-client",
            "client_secret_env": "MCP_CLIENT_SECRET",
            "token_url": "https://auth.example/token",
            "unknown": true
        }))
        .expect_err("unknown service-account field");

        assert!(error.to_string().contains("unknown field `unknown`"));
    }

    #[test]
    fn mcp_http_authentication_and_headers_survive_capability_planning() {
        let mut config = typed_config("nvidia.fabric.hermes");
        config.skills = None;
        config.mcp = Some(McpConfig {
            servers: BTreeMap::from([(
                "jira".to_string(),
                serde_json::from_value(serde_json::json!({
                    "transport": "streamable-http",
                    "url": "https://mcp.example/jira",
                    "exposure": "harness_native",
                    "custom_headers": {"X-Tenant": "fabric"},
                    "authentication": {
                        "type": "oauth2",
                        "client_id": "fabric-client",
                        "client_secret_env": "MCP_CLIENT_SECRET",
                        "scopes": ["read:jira", "write:jira"],
                        "redirect_uri": "http://127.0.0.1:8765/callback",
                        "enable_dynamic_registration": false,
                        "client_name": "NeMo Fabric",
                        "token_endpoint_auth_method": "client_secret_post",
                        "authorization_timeout_seconds": 120
                    }
                }))
                .expect("authenticated MCP server"),
            )]),
            extensions: BTreeMap::new(),
        });

        let plan = resolve_run_plan_from_config(config, ResolveContext::new(repository_root()))
            .expect("authenticated Hermes MCP plan");
        let server = plan
            .capability_plan
            .native
            .mcp_servers
            .get("jira")
            .expect("native Jira MCP server");

        assert_eq!(server.transport, McpTransport::StreamableHttp);
        assert_eq!(
            server.custom_headers,
            BTreeMap::from([("X-Tenant".to_string(), "fabric".to_string())])
        );
        assert_eq!(
            server.authentication,
            Some(McpAuthenticationConfig::OAuth2 {
                client_id: Some("fabric-client".to_string()),
                client_secret_env: Some("MCP_CLIENT_SECRET".to_string()),
                scopes: vec!["read:jira".to_string(), "write:jira".to_string()],
                redirect_uri: Some("http://127.0.0.1:8765/callback".to_string()),
                enable_dynamic_registration: false,
                client_name: Some("NeMo Fabric".to_string()),
                token_endpoint_auth_method: Some(OAuthTokenEndpointAuthMethod::ClientSecretPost,),
                authorization_timeout_seconds: 120,
            })
        );
        let projected = plan
            .agent_config
            .mcp
            .as_ref()
            .and_then(|mcp| mcp.servers.get("jira"))
            .expect("projected Jira MCP server");
        assert_eq!(projected.custom_headers, server.custom_headers);
        assert_eq!(projected.authentication, server.authentication);
    }

    #[test]
    fn agent_config_projects_only_harness_native_mcp_servers() {
        let path = repository_root().join("adapters/python/hermes/hermes.fabric-adapter.json");
        let descriptor = load_adapter_descriptor(&path).expect("Hermes descriptor");
        let resolved = resolved_adapter(path.clone(), descriptor);
        let mut config = typed_config("nvidia.fabric.hermes");
        config.skills = None;
        config.mcp = Some(
            serde_json::from_value(serde_json::json!({
                "servers": {
                    "native": {
                        "transport": "stdio",
                        "url": "native-mcp",
                        "exposure": "harness_native"
                    },
                    "managed": {
                        "transport": "stdio",
                        "url": "managed-mcp",
                        "exposure": "fabric_managed"
                    }
                }
            }))
            .expect("mixed MCP config"),
        );

        let capability_plan =
            resolve_capability_plan(&config, Path::new("/tmp/mixed-mcp"), Some(&resolved));
        let agent_config =
            project_agent_config(&config, &capability_plan, Some(&resolved.descriptor), None);
        let projected = &agent_config.mcp.expect("projected MCP config").servers;

        assert!(projected.contains_key("native"));
        assert!(!projected.contains_key("managed"));
        assert!(capability_plan.native.mcp_servers.contains_key("native"));
        assert!(
            capability_plan
                .unsupported
                .mcp_servers
                .contains_key("managed")
        );
    }

    #[test]
    fn hermes_normalized_model_sampling_is_validated_and_projected() {
        let mut config = config_with_model("nvidia.fabric.hermes", "nvidia");
        let model = config.models.get_mut("default").expect("default model");
        model.top_p = Some(0.85);
        model.max_tokens = Some(768);

        let plan = resolve_run_plan_from_config(config, ResolveContext::new(repository_root()))
            .expect("Hermes normalized model sampling");
        let model = plan
            .agent_config
            .models
            .get("default")
            .expect("projected default model");

        assert_eq!(model.top_p, Some(0.85));
        assert_eq!(model.max_tokens, Some(768));
    }

    #[test]
    fn normalized_model_sampling_rejects_invalid_values() {
        let mut config = config_with_model("nvidia.fabric.hermes", "nvidia");
        config
            .models
            .get_mut("default")
            .expect("default model")
            .top_p = Some(1.1);

        let error = resolve_run_plan_from_config(config, ResolveContext::new(repository_root()))
            .expect_err("top_p above one");

        assert!(matches!(
            error,
            FabricError::InvalidConfig { field, .. } if field == "models.default.top_p"
        ));

        let mut config = config_with_model("nvidia.fabric.hermes", "nvidia");
        config
            .models
            .get_mut("default")
            .expect("default model")
            .max_tokens = Some(0);

        let error = resolve_run_plan_from_config(config, ResolveContext::new(repository_root()))
            .expect_err("zero max_tokens");

        assert!(matches!(
            error,
            FabricError::InvalidConfig { field, .. } if field == "models.default.max_tokens"
        ));
    }

    #[test]
    fn flattened_sampling_extensions_keep_their_wire_shape_when_normalized() {
        let model: ModelConfig = serde_json::from_value(serde_json::json!({
            "provider": "nvidia",
            "model": "test-model",
            "top_p": 0.8,
            "max_tokens": 512.0
        }))
        .expect("existing flattened sampling config");

        assert_eq!(model.top_p, Some(0.8));
        assert_eq!(model.max_tokens, Some(512));
        assert!(!model.extensions.contains_key("top_p"));
        assert!(!model.extensions.contains_key("max_tokens"));

        let encoded = serde_json::to_value(model).expect("normalized model JSON");
        assert_eq!(encoded["top_p"], serde_json::json!(0.8));
        assert_eq!(encoded["max_tokens"], serde_json::json!(512));
        assert!(encoded.get("extensions").is_none());
    }

    #[test]
    fn negative_wire_max_tokens_reports_the_canonical_field() {
        let mut value = serde_json::to_value(config_with_model("nvidia.fabric.hermes", "nvidia"))
            .expect("serialize config");
        value["models"]["default"]["max_tokens"] = serde_json::json!(-5);

        let config: FabricConfig =
            serde_json::from_value(value).expect("preserve invalid value for validation");
        let error = resolve_run_plan_from_config(config, ResolveContext::new(repository_root()))
            .expect_err("negative max_tokens");

        assert!(matches!(
            error,
            FabricError::InvalidConfig { field, .. } if field == "models.default.max_tokens"
        ));
    }

    #[test]
    fn mcp_service_account_authentication_requires_adapter_support() {
        let mut config = typed_config("nvidia.fabric.codex");
        config.skills = None;
        config.mcp = Some(McpConfig {
            servers: BTreeMap::from([(
                "automation".to_string(),
                serde_json::from_value(serde_json::json!({
                    "transport": "streamable-http",
                    "url": "https://mcp.example/automation",
                    "exposure": "harness_native",
                    "authentication": {
                        "type": "service_account",
                        "client_id": "fabric-client",
                        "client_secret_env": "MCP_CLIENT_SECRET",
                        "token_url": "https://auth.example/token",
                        "scopes": ["mcp:invoke"],
                        "token_endpoint_auth_method": "client_secret_basic",
                        "token_cache_buffer_seconds": 60
                    }
                }))
                .expect("service-account MCP server"),
            )]),
            extensions: BTreeMap::new(),
        });

        let error = resolve_run_plan_from_config(config, ResolveContext::new(repository_root()))
            .expect_err("Codex does not support service-account MCP authentication");

        assert!(matches!(
            error,
            FabricError::AdapterCompatibility {
                adapter_id,
                field,
                ..
            } if adapter_id == "nvidia.fabric.codex"
                && field == "mcp.servers.automation.authentication"
        ));
    }

    #[test]
    fn mcp_oauth_allows_dynamic_registration_to_supply_client_secret() {
        let mut config = typed_config("nvidia.fabric.langchain.deepagents");
        config.mcp = Some(McpConfig {
            servers: BTreeMap::from([(
                "docs".to_string(),
                serde_json::from_value(serde_json::json!({
                    "transport": "streamable-http",
                    "url": "https://mcp.example/docs",
                    "exposure": "harness_native",
                    "authentication": {
                        "type": "oauth2",
                        "token_endpoint_auth_method": "client_secret_post"
                    }
                }))
                .expect("dynamically registered MCP server"),
            )]),
            extensions: BTreeMap::new(),
        });

        validate_config(&config).expect("dynamic registration supplies client credentials");
    }

    #[test]
    fn rejects_invalid_mcp_authentication_policy() {
        let cases = [
            (
                serde_json::json!({
                    "type": "oauth2",
                    "authorization_timeout_seconds": 0
                }),
                "authorization_timeout_seconds",
            ),
            (
                serde_json::json!({
                    "type": "oauth2",
                    "enable_dynamic_registration": false
                }),
                "client_id",
            ),
            (
                serde_json::json!({
                    "type": "service_account",
                    "client_id": "fabric-client",
                    "client_secret_env": "MCP_CLIENT_SECRET",
                    "token_url": "https://auth.example/token",
                    "token_endpoint_auth_method": "none"
                }),
                "token_endpoint_auth_method",
            ),
        ];

        for (authentication, expected) in cases {
            let mut config = typed_config("nvidia.fabric.langchain.deepagents");
            config.mcp = Some(McpConfig {
                servers: BTreeMap::from([(
                    "invalid".to_string(),
                    serde_json::from_value(serde_json::json!({
                        "transport": "streamable-http",
                        "url": "https://mcp.example/invalid",
                        "exposure": "harness_native",
                        "authentication": authentication,
                    }))
                    .expect("syntactically valid MCP server"),
                )]),
                extensions: BTreeMap::new(),
            });

            let error = validate_config(&config).expect_err("invalid MCP auth must fail");
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    #[test]
    fn resolves_complete_typed_config_with_explicit_base_dir() {
        let base_dir = repository_root();
        let plan = resolve_run_plan_from_config(
            typed_config("nvidia.fabric.hermes"),
            ResolveContext::new(&base_dir),
        )
        .expect("typed plan");
        let base_dir = std::path::absolute(base_dir).expect("absolute base directory");

        assert_eq!(plan.agent_name, "typed-agent");
        assert_eq!(plan.base_dir, base_dir);
        assert_eq!(
            plan.capability_plan.skill_paths,
            vec![plan.base_dir.join("skills/review")]
        );
        assert_eq!(
            plan.adapter_descriptor
                .as_ref()
                .map(|adapter| adapter.descriptor.adapter_id.as_str()),
            Some("nvidia.fabric.hermes")
        );
    }

    #[test]
    fn relative_base_dir_becomes_absolute_before_deriving_paths() {
        let plan = resolve_run_plan_from_config(
            typed_config("nvidia.fabric.hermes"),
            ResolveContext::new("."),
        )
        .expect("typed plan");
        let expected_base = std::env::current_dir().expect("current directory");

        assert_eq!(plan.base_dir, expected_base);
        assert_eq!(
            plan.environment_plan
                .as_ref()
                .and_then(|environment| environment.workspace.as_ref()),
            Some(&expected_base.join("workspace"))
        );
        assert_eq!(
            plan.capability_plan.skill_paths,
            vec![expected_base.join("skills/review")]
        );
    }

    #[test]
    fn typed_config_round_trip_has_no_file_provenance() {
        let plan = resolve_run_plan_from_config(
            typed_config("nvidia.fabric.hermes"),
            ResolveContext::new("/tmp/fabric-base"),
        )
        .expect("run plan");
        let value = serde_json::to_value(plan).expect("run plan JSON");

        assert_eq!(value["base_dir"], "/tmp/fabric-base");
        assert_eq!(value["config"]["metadata"]["name"], "typed-agent");
        assert!(value.get("effective_config").is_none());
    }

    #[test]
    fn resolved_descriptors_reject_empty_provenance() {
        let adapter_path =
            repository_root().join("adapters/python/hermes/hermes.fabric-adapter.json");
        let descriptor = load_adapter_descriptor(&adapter_path).expect("Hermes descriptor");
        let mut adapter = serde_json::to_value(resolved_adapter(adapter_path, descriptor))
            .expect("resolved adapter JSON");
        adapter["provenance"] = serde_json::json!([]);

        let adapter_error = serde_json::from_value::<ResolvedAdapterDescriptor>(adapter)
            .expect_err("empty adapter provenance must fail");
        assert!(
            adapter_error
                .to_string()
                .contains("provenance must not be empty")
        );

        let mut target = serde_json::to_value(resolved_workflow_target(
            PathBuf::from("workflow.fabric-target.json"),
            None,
        ))
        .expect("resolved target JSON");
        target["provenance"] = serde_json::json!([]);

        let target_error = serde_json::from_value::<ResolvedAdapterTargetDescriptor>(target)
            .expect_err("empty target provenance must fail");
        assert!(
            target_error
                .to_string()
                .contains("provenance must not be empty")
        );
    }

    #[test]
    fn discovery_rejects_whitespace_only_local_paths() {
        let mut config = typed_config("nvidia.fabric.hermes");
        config.discovery = Some(DiscoveryConfig {
            local_paths: vec![PathBuf::from(" \t ")],
            extensions: BTreeMap::new(),
        });

        let error = validate_config(&config).expect_err("blank discovery path must fail");

        assert!(matches!(
            error,
            FabricError::InvalidConfig { field, .. }
                if field == "discovery.local_paths.0"
        ));
    }

    #[cfg(unix)]
    #[test]
    fn descriptor_discovery_skips_symlinked_directory_cycles() {
        use std::os::unix::fs::symlink;

        struct RemoveDirOnDrop(PathBuf);

        impl Drop for RemoveDirOnDrop {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let root = std::env::temp_dir().join(format!(
            "nemo-fabric-adapter-symlink-cycle-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("create descriptor root");
        let _cleanup = RemoveDirOnDrop(root.clone());
        symlink(&root, root.join("cycle")).expect("create directory symlink");

        let mut config = typed_config("nvidia.fabric.hermes");
        config.discovery = Some(DiscoveryConfig {
            local_paths: vec![root.clone()],
            extensions: BTreeMap::new(),
        });

        DescriptorRegistry::from_config(&config, &root, &[])
            .expect("symlinked directories must not be traversed");
    }

    #[test]
    fn normalized_fields_survive_planning() {
        let mut config = typed_config("nvidia.fabric.hermes");
        config.instructions = Some(InstructionsConfig {
            system: Some(InstructionConfig {
                content: "Be concise.".to_string(),
                mode: InstructionMode::Replace,
                extensions: BTreeMap::new(),
            }),
            extensions: BTreeMap::new(),
        });
        config.runtime.max_turns = Some(7);
        config.runtime.timeout_seconds = Some(12.5);
        config.environment.as_mut().expect("environment").env =
            BTreeMap::from([("VISIBLE".to_string(), "yes".to_string())]);
        config.models.insert(
            "default".to_string(),
            ModelConfig {
                provider: "nvidia".to_string(),
                model: "nvidia/test".to_string(),
                temperature: Some(0.2),
                top_p: Some(0.8),
                max_tokens: Some(512),
                api_key_env: Some("NVIDIA_API_KEY".to_string()),
                base_url: Some("https://models.example/v1".to_string()),
                settings: serde_json::Map::new(),
                extensions: BTreeMap::new(),
            },
        );
        config.tools = Some(ToolsConfig {
            guard: None,
            definitions: BTreeMap::new(),
            enabled: Some(vec!["terminal".to_string()]),
            blocked: vec!["browser".to_string()],
            extensions: BTreeMap::new(),
        });

        let plan =
            resolve_run_plan_from_config(config, ResolveContext::new("/tmp/fabric-normalized"))
                .expect("normalized plan");

        assert_eq!(
            plan.config
                .instructions
                .as_ref()
                .and_then(|instructions| instructions.system.as_ref())
                .map(|instruction| instruction.content.as_str()),
            Some("Be concise.")
        );
        assert_eq!(plan.config.runtime.max_turns, Some(7));
        assert_eq!(plan.config.runtime.timeout_seconds, Some(12.5));
        assert_eq!(
            plan.environment_plan
                .as_ref()
                .and_then(|environment| environment.env.get("VISIBLE")),
            Some(&"yes".to_string())
        );
        assert_eq!(
            plan.capability_plan.tools.enabled.as_ref(),
            Some(&vec!["terminal".to_string()])
        );
        assert!(plan.capability_plan.routes.iter().any(|route| {
            route.name == "tools.enabled" && route.target == CapabilityTarget::HarnessNative
        }));
    }

    #[test]
    fn environment_env_names_reject_invalid_and_duplicate_names() {
        for (name, expected) in [
            ("NOT-A-NAME", "entries must be environment variable names"),
            ("1PASSWORD", "entries must be environment variable names"),
            ("VISIBLE", "`VISIBLE` is also set in environment.env"),
        ] {
            let mut config = typed_config("nvidia.fabric.hermes");
            let environment = config.environment.as_mut().expect("environment");
            environment.env = BTreeMap::from([("VISIBLE".to_string(), "yes".to_string())]);
            environment.env_names = vec![name.to_string()];

            let error = validate_config(&config).expect_err("invalid env_names");
            assert!(matches!(
                &error,
                FabricError::InvalidConfig { field, reason }
                    if field == "environment.env_names" && reason == expected
            ));
        }
    }

    #[test]
    fn append_system_instruction_survives_planning_for_supported_adapter() {
        let mut config = typed_config("nvidia.fabric.claude");
        config.instructions = Some(InstructionsConfig {
            system: Some(InstructionConfig {
                content: "Follow the repository review policy.".to_string(),
                mode: InstructionMode::Append,
                extensions: BTreeMap::new(),
            }),
            extensions: BTreeMap::new(),
        });

        let plan = resolve_run_plan_from_config(
            config,
            ResolveContext::new("/tmp/fabric-append-instruction"),
        )
        .expect("Claude supports append instructions");

        assert_eq!(
            plan.config
                .instructions
                .as_ref()
                .and_then(|instructions| instructions.system.as_ref())
                .map(|instruction| instruction.mode),
            Some(InstructionMode::Append)
        );
        assert_eq!(
            plan.agent_config
                .instructions
                .as_ref()
                .and_then(|instructions| instructions.system.as_ref())
                .map(|instruction| instruction.mode),
            Some(InstructionMode::Append)
        );
    }

    #[test]
    fn unsupported_system_instruction_mode_fails_planning_at_exact_field() {
        let mut config = typed_config("nvidia.fabric.codex");
        config.instructions = Some(InstructionsConfig {
            system: Some(InstructionConfig {
                content: "Follow the repository review policy.".to_string(),
                mode: InstructionMode::Append,
                extensions: BTreeMap::new(),
            }),
            extensions: BTreeMap::new(),
        });

        let error = resolve_run_plan_from_config(
            config,
            ResolveContext::new("/tmp/fabric-unsupported-instruction-mode"),
        )
        .expect_err("Codex advertises replace-only instructions");

        assert!(matches!(
            error,
            FabricError::AdapterCompatibility {
                adapter_id,
                field,
                ..
            } if adapter_id == "nvidia.fabric.codex"
                && field == "instructions.system.mode"
        ));
    }

    #[test]
    fn legacy_descriptor_instruction_claim_is_replace_only() {
        let path = repository_root().join("adapters/python/claude/claude.fabric-adapter.json");
        let mut descriptor = load_adapter_descriptor(&path).expect("Claude descriptor");
        descriptor.config.system_instruction_modes = None;
        let mut config = typed_config("nvidia.fabric.claude");
        config.instructions = Some(InstructionsConfig {
            system: Some(InstructionConfig {
                content: "Follow the repository review policy.".to_string(),
                mode: InstructionMode::Replace,
                extensions: BTreeMap::new(),
            }),
            extensions: BTreeMap::new(),
        });

        assert!(adapter_config_compatibility_issues(&config, Some(&descriptor)).is_empty());

        config
            .instructions
            .as_mut()
            .and_then(|instructions| instructions.system.as_mut())
            .expect("system instruction")
            .mode = InstructionMode::Append;
        let issues = adapter_config_compatibility_issues(&config, Some(&descriptor));

        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].field, "instructions.system.mode");
        assert!(issues[0].reason.contains("supported modes: replace"));
    }

    #[test]
    fn empty_system_instruction_is_rejected() {
        let mut config = typed_config("nvidia.fabric.hermes");
        config.instructions = Some(InstructionsConfig {
            system: Some(InstructionConfig {
                content: " ".to_string(),
                mode: InstructionMode::Replace,
                extensions: BTreeMap::new(),
            }),
            extensions: BTreeMap::new(),
        });

        let error = resolve_run_plan_from_config(
            config,
            ResolveContext::new("/tmp/fabric-empty-instruction"),
        )
        .expect_err("blank instruction must be rejected");

        assert!(matches!(
            error,
            FabricError::InvalidConfig { field, .. }
                if field == "instructions.system.content"
        ));
    }

    #[test]
    fn unsupported_normalized_scalar_reports_adapter_config_incompatibility() {
        let adapter_id = "nvidia.fabric.codex";
        let mut config = typed_config(adapter_id);
        config.runtime.max_turns = Some(3);

        let error =
            resolve_run_plan_from_config(config, ResolveContext::new("/tmp/fabric-incompatible"))
                .expect_err("adapter does not advertise max_turns");

        assert!(matches!(
            error,
            FabricError::AdapterCompatibility {
                adapter_id: actual,
                field,
                ..
            } if actual == adapter_id && field == "runtime.max_turns"
        ));
    }

    #[test]
    fn deepagents_max_turns_projects_to_agent_config() {
        let mut config = typed_config("nvidia.fabric.langchain.deepagents");
        config.runtime.max_turns = Some(3);

        let plan = resolve_run_plan_from_config(
            config,
            ResolveContext::new("/tmp/fabric-deepagents-max-turns"),
        )
        .expect("Deep Agents advertises max_turns");

        assert_eq!(
            plan.agent_config
                .runtime
                .expect("projected runtime config")
                .max_turns,
            Some(3)
        );
    }

    #[test]
    fn unsupported_model_temperature_on_non_default_role_reports_canonical_field() {
        for (adapter_id, provider) in [
            ("nvidia.fabric.claude", "anthropic"),
            ("nvidia.fabric.codex", "openai"),
        ] {
            let mut config = typed_config(adapter_id);
            config.models.insert(
                "default".to_string(),
                ModelConfig {
                    provider: provider.to_string(),
                    model: "default-model".to_string(),
                    temperature: None,
                    top_p: None,
                    max_tokens: None,
                    api_key_env: None,
                    base_url: None,
                    settings: serde_json::Map::new(),
                    extensions: BTreeMap::new(),
                },
            );
            config.models.insert(
                "review".to_string(),
                ModelConfig {
                    provider: provider.to_string(),
                    model: "test-model".to_string(),
                    temperature: Some(0.2),
                    top_p: None,
                    max_tokens: None,
                    api_key_env: None,
                    base_url: None,
                    settings: serde_json::Map::new(),
                    extensions: BTreeMap::new(),
                },
            );

            let error = resolve_run_plan_from_config(
                config,
                ResolveContext::new("/tmp/fabric-model-temperature"),
            )
            .expect_err("adapter does not advertise non-default model temperature");

            assert!(matches!(
                error,
                FabricError::AdapterCompatibility {
                    adapter_id: actual,
                    field,
                    ..
                } if actual == adapter_id && field == "models.review.temperature"
            ));
        }
    }

    #[test]
    fn unsupported_model_base_url_on_non_default_role_reports_canonical_field() {
        let mut config = typed_config("nvidia.fabric.claude");
        config.models.insert(
            "default".to_string(),
            ModelConfig {
                provider: "anthropic".to_string(),
                model: "default-model".to_string(),
                temperature: None,
                top_p: None,
                max_tokens: None,
                api_key_env: None,
                base_url: None,
                settings: serde_json::Map::new(),
                extensions: BTreeMap::new(),
            },
        );
        config.models.insert(
            "review".to_string(),
            ModelConfig {
                provider: "anthropic".to_string(),
                model: "review-model".to_string(),
                temperature: None,
                top_p: None,
                max_tokens: None,
                api_key_env: None,
                base_url: Some("https://example.test/v1".to_string()),
                settings: serde_json::Map::new(),
                extensions: BTreeMap::new(),
            },
        );
        let path = repository_root().join("adapters/python/claude/claude.fabric-adapter.json");
        let mut descriptor = load_adapter_descriptor(&path).expect("Claude descriptor");
        descriptor
            .config
            .accepts
            .retain(|field| *field != AdapterConfigField::ModelBaseUrl);

        let issues = adapter_config_compatibility_issues(&config, Some(&descriptor));

        assert!(issues.iter().any(|issue| {
            issue.adapter_id == "nvidia.fabric.claude" && issue.field == "models.review.base_url"
        }));
    }

    #[test]
    fn cline_rejects_openai_provider_alias_before_planning() {
        let mut config = config_with_model("nvidia.fabric.cline", "openai");
        config.models.get_mut("default").unwrap().api_key_env = Some("TEST_API_KEY".into());
        let error =
            resolve_run_plan_from_config(config, ResolveContext::new("/tmp/fabric-cline-provider"))
                .expect_err("Cline uses openai-native, not the openai provider alias");
        assert!(
            matches!(error, FabricError::AdapterCompatibility { field, .. } if field == "models.default.provider")
        );
    }

    #[test]
    fn nooa_requires_a_workflow_before_planning() {
        let error = resolve_run_plan_from_config(
            typed_config("nvidia.fabric.nooa"),
            ResolveContext::new("/tmp/fabric-workflow-required"),
        )
        .expect_err("NOOA needs a registered workflow before installation");
        assert!(matches!(
            error,
            FabricError::AdapterCompatibility { field, .. } if field == "workflow"
        ));
    }

    #[test]
    fn deepagents_local_shell_requires_explicit_tool_policy_before_planning() {
        for tools in [
            serde_json::Value::Null,
            serde_json::json!({}),
            serde_json::json!({"blocked": ["read_file"]}),
        ] {
            let mut config = typed_config("nvidia.fabric.langchain.deepagents");
            config.harness.as_mut().unwrap().settings = serde_json::from_value(
                serde_json::json!({"deepagents": {"backend": {"type": "local_shell"}}}),
            )
            .unwrap();
            config.tools = serde_json::from_value(tools).unwrap();
            let error = resolve_run_plan_from_config(
                config,
                ResolveContext::new("/tmp/fabric-local-shell-policy"),
            )
            .expect_err("local shell policy must be explicit before installation");
            assert!(matches!(error, FabricError::AdapterCompatibility { .. }));
        }
    }

    #[test]
    fn deepagents_local_shell_preserves_intentional_tool_policy() {
        for tools in [
            serde_json::json!({"enabled": []}),
            serde_json::json!({"enabled": ["execute", "read_file"]}),
            serde_json::json!({"blocked": ["execute"]}),
        ] {
            let mut config = typed_config("nvidia.fabric.langchain.deepagents");
            config.harness.as_mut().unwrap().settings = serde_json::from_value(
                serde_json::json!({"deepagents": {"backend": {"type": "local_shell"}}}),
            )
            .unwrap();
            config.tools = Some(serde_json::from_value(tools).unwrap());
            let expected = config.tools.clone();
            let plan = resolve_run_plan_from_config(
                config,
                ResolveContext::new("/tmp/fabric-local-shell-policy"),
            )
            .expect("an intentional tool policy is accepted");
            assert_eq!(plan.config.tools, expected);
            let projected = plan.agent_config.tools.expect("projected policy");
            let expected = expected.expect("configured policy");
            assert_eq!(projected.enabled, expected.enabled);
            assert_eq!(projected.blocked, expected.blocked);
        }
    }

    #[test]
    fn adapter_model_schemas_accept_native_and_explicit_custom_providers() {
        for (adapter_id, native_provider) in [
            ("nvidia.fabric.claude", "anthropic"),
            ("nvidia.fabric.codex", "openai"),
        ] {
            resolve_run_plan_from_config(
                config_with_model(adapter_id, native_provider),
                ResolveContext::new("/tmp/fabric-native-provider"),
            )
            .expect("adapter-native provider");

            let mut custom = config_with_model(adapter_id, "acme");
            let model = custom.models.get_mut("default").expect("default model");
            model.api_key_env = Some("ACME_API_KEY".to_string());
            model.base_url = Some("https://models.example/v1".to_string());
            resolve_run_plan_from_config(
                custom,
                ResolveContext::new("/tmp/fabric-custom-provider"),
            )
            .expect("explicit custom provider");
        }

        resolve_run_plan_from_config(
            config_with_model("nvidia.fabric.langchain.deepagents", "acme"),
            ResolveContext::new("/tmp/fabric-dynamic-provider"),
        )
        .expect("adapter without a model schema preserves dynamic providers");
    }

    #[test]
    fn adapter_model_schemas_validate_every_model_role() {
        for (adapter_id, native_provider) in [
            ("nvidia.fabric.claude", "anthropic"),
            ("nvidia.fabric.codex", "openai"),
        ] {
            let mut config = config_with_model(adapter_id, native_provider);
            config.models.insert(
                "review".to_string(),
                ModelConfig {
                    provider: "acme".to_string(),
                    model: "review-model".to_string(),
                    temperature: None,
                    top_p: None,
                    max_tokens: None,
                    api_key_env: None,
                    base_url: None,
                    settings: serde_json::Map::new(),
                    extensions: BTreeMap::new(),
                },
            );
            let path = repository_root().join(match adapter_id {
                "nvidia.fabric.claude" => "adapters/python/claude/claude.fabric-adapter.json",
                "nvidia.fabric.codex" => "adapters/python/codex/codex.fabric-adapter.json",
                _ => unreachable!("test adapter"),
            });
            let descriptor = load_adapter_descriptor(&path).expect("adapter descriptor");

            let fields = adapter_config_compatibility_issues(&config, Some(&descriptor))
                .into_iter()
                .map(|issue| issue.field)
                .collect::<BTreeSet<_>>();

            assert!(fields.contains("models.review.base_url"));
            assert!(fields.contains("models.review.api_key_env"));
        }
    }

    #[test]
    fn adapter_model_schema_rejects_undeclared_settings() {
        let mut config = config_with_model("nvidia.fabric.claude", "anthropic");
        config
            .models
            .get_mut("default")
            .expect("default model")
            .settings
            .insert("api_timeout".to_string(), serde_json::json!(30));

        let error =
            resolve_run_plan_from_config(config, ResolveContext::new("/tmp/fabric-model-settings"))
                .expect_err("undeclared model setting");

        assert!(matches!(
            error,
            FabricError::AdapterCompatibility {
                adapter_id,
                field,
                ..
            } if adapter_id == "nvidia.fabric.claude"
                && field == "models.default.settings.api_timeout"
        ));
    }

    #[test]
    fn supporting_adapters_project_normalized_model_sampling() {
        for adapter_id in [
            "nvidia.fabric.langchain.deepagents",
            "nvidia.fabric.hermes",
            "nvidia.fabric.mini-swe-agent",
            "nvidia.fabric.remote-agent",
        ] {
            let mut config = config_with_model(adapter_id, "nvidia");
            config.skills = None;
            let model = config.models.get_mut("default").expect("default model");
            model.top_p = Some(0.8);
            model.max_tokens = Some(256);

            if adapter_id == "nvidia.fabric.remote-agent" {
                config.harness.as_mut().expect("harness").settings.insert(
                    "base_url".to_string(),
                    serde_json::json!("https://agent.example/v1"),
                );
            }

            let plan = resolve_run_plan_from_config(
                config,
                ResolveContext::new("/tmp/fabric-model-sampling"),
            )
            .unwrap_or_else(|error| panic!("valid {adapter_id} model sampling: {error}"));
            let model = plan
                .agent_config
                .models
                .get("default")
                .expect("projected default model");

            assert_eq!(model.top_p, Some(0.8), "{adapter_id}");
            assert_eq!(model.max_tokens, Some(256), "{adapter_id}");
            assert!(!model.extensions.contains_key("top_p"), "{adapter_id}");
            assert!(!model.extensions.contains_key("max_tokens"), "{adapter_id}");
        }
    }

    #[test]
    fn legacy_model_sampling_extensions_are_validated_and_projected() {
        let path = repository_root().join("adapters/python/claude/claude.fabric-adapter.json");
        let mut descriptor = load_adapter_descriptor(&path).expect("Claude descriptor");
        descriptor.extension_schemas.insert(
            AdapterExtensionPoint::Model,
            serde_json::json!({
                "type": "object",
                "properties": {
                    "top_p": {"type": "number", "minimum": 0, "maximum": 1},
                    "max_tokens": {"type": "integer", "minimum": 1}
                },
                "required": ["top_p", "max_tokens"],
                "additionalProperties": false
            })
            .as_object()
            .expect("model extension schema")
            .clone(),
        );
        let resolved = resolved_adapter(path, descriptor);
        let mut config = config_with_model("nvidia.fabric.claude", "anthropic");
        let model = config.models.get_mut("default").expect("default model");
        model.top_p = Some(0.8);
        model.max_tokens = Some(256);

        assert!(
            adapter_config_compatibility_issues(&config, Some(&resolved.descriptor)).is_empty()
        );
        validate_agent_config_extensions(&config, Some(&resolved), None)
            .expect("legacy sampling extensions");
        let capability_plan = resolve_capability_plan(
            &config,
            Path::new("/tmp/fabric-legacy-sampling"),
            Some(&resolved),
        );
        let agent_config =
            project_agent_config(&config, &capability_plan, Some(&resolved.descriptor), None);
        let model = agent_config
            .models
            .get("default")
            .expect("projected default model");

        assert_eq!(model.top_p, None);
        assert_eq!(model.max_tokens, None);
        assert_eq!(model.extensions["top_p"], serde_json::json!(0.8));
        assert_eq!(model.extensions["max_tokens"], serde_json::json!(256));
    }

    #[test]
    fn unrelated_model_extension_schema_does_not_accept_normalized_sampling() {
        let path = repository_root().join("adapters/python/claude/claude.fabric-adapter.json");
        let mut descriptor = load_adapter_descriptor(&path).expect("Claude descriptor");
        descriptor.extension_schemas.insert(
            AdapterExtensionPoint::Model,
            serde_json::json!({
                "type": "object",
                "properties": {"profile": {"type": "string"}},
                "additionalProperties": false
            })
            .as_object()
            .expect("model extension schema")
            .clone(),
        );
        let mut config = config_with_model("nvidia.fabric.claude", "anthropic");
        config
            .models
            .get_mut("default")
            .expect("default model")
            .top_p = Some(0.8);

        let issues = adapter_config_compatibility_issues(&config, Some(&descriptor));

        assert!(
            !issues.is_empty()
                && issues
                    .iter()
                    .all(|issue| issue.field == "models.default.top_p")
        );
    }

    #[test]
    fn adapters_without_normalized_model_sampling_reject_it() {
        let mut config = config_with_model("nvidia.fabric.claude", "anthropic");
        let model = config.models.get_mut("default").expect("default model");
        model.top_p = Some(0.8);
        model.max_tokens = Some(256);

        let issues = adapter_config_compatibility_issues(
            &config,
            Some(
                &load_adapter_descriptor(
                    repository_root().join("adapters/python/claude/claude.fabric-adapter.json"),
                )
                .expect("Claude descriptor"),
            ),
        )
        .into_iter()
        .map(|issue| issue.field)
        .collect::<BTreeSet<_>>();

        assert!(issues.contains("models.default.top_p"));
        assert!(issues.contains("models.default.max_tokens"));
    }

    #[test]
    fn deepagents_model_schema_accepts_omitted_options_and_rejects_settings() {
        resolve_run_plan_from_config(
            config_with_model("nvidia.fabric.langchain.deepagents", "nvidia"),
            ResolveContext::new("/tmp/fabric-deepagents-omitted-model-options"),
        )
        .expect("omitted Deep Agents model options");

        let mut config = config_with_model("nvidia.fabric.langchain.deepagents", "nvidia");
        config
            .models
            .get_mut("default")
            .expect("default model")
            .settings
            .insert("top_p".to_string(), serde_json::json!(0.8));

        let error = resolve_run_plan_from_config(
            config,
            ResolveContext::new("/tmp/fabric-deepagents-model-settings"),
        )
        .expect_err("undeclared Deep Agents model setting");

        assert!(matches!(
            error,
            FabricError::AdapterCompatibility { field, .. }
                if field == "models.default.settings.top_p"
        ));
    }

    #[test]
    fn unsupported_enabled_tools_report_canonical_field() {
        let adapter_id = "nvidia.fabric.codex";
        let mut config = typed_config(adapter_id);
        config.tools = Some(ToolsConfig {
            guard: None,
            definitions: BTreeMap::new(),
            enabled: Some(vec!["terminal".to_string()]),
            blocked: Vec::new(),
            extensions: BTreeMap::new(),
        });

        let error =
            resolve_run_plan_from_config(config, ResolveContext::new("/tmp/fabric-enabled-tools"))
                .expect_err("adapter does not advertise enabled tools");

        assert!(matches!(
            error,
            FabricError::AdapterCompatibility {
                adapter_id: actual,
                field,
                ..
            } if actual == adapter_id && field == "tools.enabled"
        ));
    }

    #[test]
    fn sole_named_model_is_selected_without_forcing_default_role() {
        let mut config = typed_config("nvidia.fabric.claude");
        config.models.insert(
            "review".to_string(),
            ModelConfig {
                provider: "anthropic".to_string(),
                model: "claude-test".to_string(),
                temperature: None,
                top_p: None,
                max_tokens: None,
                api_key_env: None,
                base_url: None,
                settings: serde_json::Map::new(),
                extensions: BTreeMap::new(),
            },
        );

        resolve_run_plan_from_config(config, ResolveContext::new("/tmp/fabric-model-role"))
            .expect("sole named model");
    }

    #[test]
    fn multiple_models_require_an_explicit_default_role() {
        let mut config = typed_config("nvidia.fabric.claude");
        for role in ["fast", "slow"] {
            config.models.insert(
                role.to_string(),
                ModelConfig {
                    provider: "anthropic".to_string(),
                    model: format!("claude-{role}"),
                    temperature: None,
                    top_p: None,
                    max_tokens: None,
                    api_key_env: None,
                    base_url: None,
                    settings: serde_json::Map::new(),
                    extensions: BTreeMap::new(),
                },
            );
        }

        let error =
            resolve_run_plan_from_config(config, ResolveContext::new("/tmp/fabric-model-role"))
                .expect_err("ambiguous model roles");

        assert!(matches!(
            error,
            FabricError::AdapterCompatibility { field, reason, .. }
                if field == "models" && reason.contains("no default role")
        ));
    }

    #[test]
    fn enabled_and_blocked_tool_policies_are_routed_independently() {
        let mut config = typed_config("nvidia.fabric.hermes");
        config.tools = Some(ToolsConfig {
            guard: None,
            definitions: BTreeMap::new(),
            enabled: Some(Vec::new()),
            blocked: vec!["browser".to_string()],
            extensions: BTreeMap::new(),
        });

        let plan = resolve_run_plan_from_config(config, ResolveContext::new("/tmp/fabric-tools"))
            .expect("tool capability plan");

        assert!(plan.capability_plan.routes.iter().any(|route| {
            route.name == "tools.enabled" && route.target == CapabilityTarget::HarnessNative
        }));
        assert!(plan.capability_plan.routes.iter().any(|route| {
            route.name == "tools.blocked" && route.target == CapabilityTarget::HarnessNative
        }));
    }

    #[test]
    fn unsupported_tool_policy_fails_during_planning() {
        let mut config = typed_config("nvidia.fabric.codex");
        config.tools = Some(ToolsConfig {
            guard: None,
            definitions: BTreeMap::new(),
            enabled: None,
            blocked: vec!["Bash".to_string()],
            extensions: BTreeMap::new(),
        });

        let error = resolve_run_plan_from_config(
            config,
            ResolveContext::new("/tmp/fabric-unsupported-tools"),
        )
        .expect_err("Codex does not support per-tool blocking");

        assert!(matches!(
            error,
            FabricError::AdapterCompatibility {
                adapter_id,
                field,
                ..
            } if adapter_id == "nvidia.fabric.codex" && field == "tools.blocked"
        ));
    }

    #[test]
    fn unsupported_mcp_reports_canonical_config_path() {
        let mut config = typed_config("nvidia.fabric.claude");
        config.mcp = Some(McpConfig {
            servers: BTreeMap::from([(
                "docs".to_string(),
                McpServerConfig {
                    transport: McpTransport::StreamableHttp,
                    url: "https://mcp.example".to_string(),
                    args: Vec::new(),
                    env: BTreeMap::new(),
                    authentication: None,
                    custom_headers: BTreeMap::new(),
                    exposure: McpExposure::FabricManaged,
                    allowed_tools: None,
                    blocked_tools: Vec::new(),
                    extensions: BTreeMap::new(),
                },
            )]),
            extensions: BTreeMap::new(),
        });

        let error = resolve_run_plan_from_config(
            config,
            ResolveContext::new("/tmp/fabric-unsupported-mcp"),
        )
        .expect_err("Fabric-managed MCP is not implemented");

        assert!(matches!(
            error,
            FabricError::AdapterCompatibility {
                adapter_id,
                field,
                ..
            } if adapter_id == "nvidia.fabric.claude" && field == "mcp.servers.docs"
        ));
    }

    #[test]
    fn mcp_authentication_requires_an_explicit_adapter_claim() {
        for (authentication, capability) in [
            (serde_json::json!({"type": "oauth2"}), "mcp.auth.oauth2"),
            (
                serde_json::json!({
                    "type": "service_account",
                    "client_id": "fabric-client",
                    "client_secret_env": "MCP_CLIENT_SECRET",
                    "token_url": "https://auth.example/token",
                    "token_endpoint_auth_method": "client_secret_basic"
                }),
                "mcp.auth.service_account",
            ),
        ] {
            let mut config = typed_config("nvidia.fabric.claude");
            config.mcp = Some(McpConfig {
                servers: BTreeMap::from([(
                    "docs".to_string(),
                    serde_json::from_value(serde_json::json!({
                        "transport": "streamable-http",
                        "url": "https://mcp.example/docs",
                        "exposure": "harness_native",
                        "authentication": authentication,
                    }))
                    .expect("authenticated MCP server"),
                )]),
                extensions: BTreeMap::new(),
            });

            let error = resolve_run_plan_from_config(
                config,
                ResolveContext::new("/tmp/fabric-unsupported-mcp-authentication"),
            )
            .expect_err("Claude does not advertise MCP authentication support");

            match error {
                FabricError::AdapterCompatibility {
                    adapter_id,
                    field,
                    reason,
                } => {
                    assert_eq!(adapter_id, "nvidia.fabric.claude");
                    assert_eq!(field, "mcp.servers.docs.authentication");
                    assert!(reason.contains(capability), "{reason}");
                }
                error => panic!("unexpected error: {error}"),
            }
        }
    }

    #[test]
    fn mcp_tool_filters_survive_capability_planning() {
        let path = repository_root().join("adapters/python/claude/claude.fabric-adapter.json");
        let mut descriptor = load_adapter_descriptor(&path).expect("Claude descriptor");
        descriptor
            .config
            .accepts
            .push(AdapterConfigField::McpToolFilters);
        let resolved = resolved_adapter(path, descriptor);
        let mut config = typed_config("nvidia.fabric.claude");
        config.mcp = Some(McpConfig {
            servers: BTreeMap::from([(
                "docs".to_string(),
                McpServerConfig {
                    transport: McpTransport::StreamableHttp,
                    url: "https://mcp.example".to_string(),
                    args: Vec::new(),
                    env: BTreeMap::new(),
                    authentication: None,
                    custom_headers: BTreeMap::new(),
                    exposure: McpExposure::HarnessNative,
                    allowed_tools: Some(Vec::new()),
                    blocked_tools: vec!["delete".to_string()],
                    extensions: BTreeMap::new(),
                },
            )]),
            extensions: BTreeMap::new(),
        });

        let plan = resolve_capability_plan(
            &config,
            Path::new("/tmp/fabric-mcp-filters"),
            Some(&resolved),
        );
        let server = plan
            .native
            .mcp_servers
            .get("docs")
            .expect("native MCP server");

        assert_eq!(server.allowed_tools, Some(Vec::new()));
        assert_eq!(server.blocked_tools, vec!["delete".to_string()]);
        let value = serde_json::to_value(server).expect("MCP server plan JSON");
        assert_eq!(value["allowed_tools"], serde_json::json!([]));
        assert_eq!(value["blocked_tools"], serde_json::json!(["delete"]));
    }

    #[test]
    fn mcp_tool_filters_require_an_explicit_adapter_claim() {
        for (allowed_tools, blocked_tools, expected_field) in [
            (
                Some(vec!["search".to_string()]),
                Vec::new(),
                "mcp.servers.docs.allowed_tools",
            ),
            (
                None,
                vec!["delete".to_string()],
                "mcp.servers.docs.blocked_tools",
            ),
        ] {
            let mut config = typed_config("nvidia.fabric.claude");
            config.mcp = Some(McpConfig {
                servers: BTreeMap::from([(
                    "docs".to_string(),
                    McpServerConfig {
                        transport: McpTransport::StreamableHttp,
                        url: "https://mcp.example".to_string(),
                        args: Vec::new(),
                        env: BTreeMap::new(),
                        authentication: None,
                        custom_headers: BTreeMap::new(),
                        exposure: McpExposure::HarnessNative,
                        allowed_tools,
                        blocked_tools,
                        extensions: BTreeMap::new(),
                    },
                )]),
                extensions: BTreeMap::new(),
            });

            let error = resolve_run_plan_from_config(
                config,
                ResolveContext::new("/tmp/fabric-unsupported-mcp-filters"),
            )
            .expect_err("Claude does not advertise per-server MCP tool filters");

            assert!(matches!(
                error,
                FabricError::AdapterCompatibility {
                    adapter_id,
                    field,
                    ..
                } if adapter_id == "nvidia.fabric.claude" && field == expected_field
            ));
        }
    }

    #[test]
    fn overlapping_mcp_tool_policy_is_invalid() {
        let mut config = typed_config("nvidia.fabric.hermes");
        config.mcp = Some(McpConfig {
            servers: BTreeMap::from([(
                "docs".to_string(),
                McpServerConfig {
                    transport: McpTransport::StreamableHttp,
                    url: "https://mcp.example".to_string(),
                    args: Vec::new(),
                    env: BTreeMap::new(),
                    authentication: None,
                    custom_headers: BTreeMap::new(),
                    exposure: McpExposure::HarnessNative,
                    allowed_tools: Some(vec!["search".to_string()]),
                    blocked_tools: vec!["search".to_string()],
                    extensions: BTreeMap::new(),
                },
            )]),
            extensions: BTreeMap::new(),
        });

        let error = resolve_run_plan_from_config(
            config,
            ResolveContext::new("/tmp/fabric-invalid-mcp-filters"),
        )
        .expect_err("overlapping MCP tool policy");

        assert!(matches!(
            error,
            FabricError::InvalidConfig { field, .. } if field == "mcp.servers.docs"
        ));
    }

    #[test]
    fn empty_mcp_tool_names_are_invalid() {
        for (allowed_tools, blocked_tools, expected_field) in [
            (
                Some(vec!["".to_string()]),
                Vec::new(),
                "mcp.servers.docs.allowed_tools",
            ),
            (
                None,
                vec!["  ".to_string()],
                "mcp.servers.docs.blocked_tools",
            ),
        ] {
            let mut config = typed_config("nvidia.fabric.hermes");
            config.mcp = Some(McpConfig {
                servers: BTreeMap::from([(
                    "docs".to_string(),
                    McpServerConfig {
                        transport: McpTransport::StreamableHttp,
                        url: "https://mcp.example".to_string(),
                        args: Vec::new(),
                        env: BTreeMap::new(),
                        authentication: None,
                        custom_headers: BTreeMap::new(),
                        exposure: McpExposure::HarnessNative,
                        allowed_tools,
                        blocked_tools,
                        extensions: BTreeMap::new(),
                    },
                )]),
                extensions: BTreeMap::new(),
            });

            let error = resolve_run_plan_from_config(
                config,
                ResolveContext::new("/tmp/fabric-invalid-mcp-tool-name"),
            )
            .expect_err("empty MCP tool name");

            assert!(matches!(
                error,
                FabricError::InvalidConfig { field, .. } if field == expected_field
            ));
        }
    }

    #[test]
    fn overlapping_tool_policy_is_invalid() {
        let mut config = typed_config("nvidia.fabric.hermes");
        config.tools = Some(ToolsConfig {
            guard: None,
            definitions: BTreeMap::new(),
            enabled: Some(vec!["browser".to_string()]),
            blocked: vec!["browser".to_string()],
            extensions: BTreeMap::new(),
        });

        let error =
            resolve_run_plan_from_config(config, ResolveContext::new("/tmp/fabric-invalid-tools"))
                .expect_err("overlapping tool policy");

        assert!(matches!(
            error,
            FabricError::InvalidConfig { field, .. } if field == "tools"
        ));
    }

    #[test]
    fn loads_and_validates_json_adapter_descriptor() {
        let descriptor = load_adapter_descriptor(
            repository_root().join("adapters/python/hermes/hermes.fabric-adapter.json"),
        )
        .expect("adapter descriptor");

        assert_eq!(descriptor.contract_version, ADAPTER_CONTRACT_VERSION);
        assert_eq!(descriptor.adapter_kind, AdapterKind::Python);
    }

    #[test]
    fn rejects_removed_adapter_descriptor_fields() {
        let path = repository_root().join("adapters/python/hermes/hermes.fabric-adapter.json");
        let descriptor = load_adapter_descriptor(&path).expect("adapter descriptor");

        for field in ["harness", "workflow_schema"] {
            let mut invalid = descriptor.clone();
            invalid
                .extensions
                .insert(field.to_string(), serde_json::json!({}));
            let error = validate_adapter_descriptor_shape(&invalid, &path)
                .expect_err("removed field must fail");
            assert!(matches!(
                error,
                FabricError::InvalidAdapterDescriptor { message, .. }
                    if message.contains(field)
            ));
        }
    }

    #[test]
    fn rejects_invalid_system_instruction_mode_claims() {
        let path = repository_root().join("adapters/python/hermes/hermes.fabric-adapter.json");
        let descriptor = load_adapter_descriptor(&path).expect("Hermes descriptor");

        let mut without_acceptance = descriptor.clone();
        without_acceptance
            .config
            .accepts
            .retain(|field| *field != AdapterConfigField::SystemInstructions);
        let error = validate_adapter_descriptor_shape(&without_acceptance, &path)
            .expect_err("mode claims require system-instruction acceptance");
        assert!(matches!(
            error,
            FabricError::InvalidAdapterDescriptor { message, .. }
                if message.contains("requires config.accepts")
        ));

        let mut empty = descriptor.clone();
        empty.config.system_instruction_modes = Some(Vec::new());
        let error = validate_adapter_descriptor_shape(&empty, &path)
            .expect_err("mode claims must not be empty");
        assert!(matches!(
            error,
            FabricError::InvalidAdapterDescriptor { message, .. }
                if message.contains("at least one mode")
        ));

        let mut duplicate = descriptor;
        duplicate.config.system_instruction_modes =
            Some(vec![InstructionMode::Replace, InstructionMode::Replace]);
        let error = validate_adapter_descriptor_shape(&duplicate, &path)
            .expect_err("mode claims must be unique");
        assert!(matches!(
            error,
            FabricError::InvalidAdapterDescriptor { message, .. }
                if message.contains("duplicate modes")
        ));
    }

    #[test]
    fn validates_repository_claude_settings_without_applying_defaults() {
        let mut config = typed_config("nvidia.fabric.claude");
        config.harness.as_mut().expect("harness").settings = serde_json::Map::from_iter([
            (
                "setting_sources".to_string(),
                serde_json::json!(["user", "project", "local"]),
            ),
            ("max_budget_usd".to_string(), serde_json::json!(1.5)),
            ("permission_mode".to_string(), serde_json::json!("dontAsk")),
        ]);
        let expected = config.harness.as_ref().expect("harness").settings.clone();

        let plan = resolve_run_plan_from_config(
            config,
            ResolveContext::new("/tmp/nemo-fabric-claude-settings"),
        )
        .expect("valid Claude settings");

        assert_eq!(
            plan.config.harness.as_ref().expect("harness").settings,
            expected
        );
        let resolved = plan.adapter_descriptor.expect("resolved Claude descriptor");
        assert_eq!(resolved.primary().source, DescriptorSource::Bundled);
        assert_eq!(resolved.descriptor.adapter_id, "nvidia.fabric.claude");

        let mut config_without_default = typed_config("nvidia.fabric.claude");
        config_without_default
            .harness
            .as_mut()
            .expect("harness")
            .settings
            .insert("permission_mode".to_string(), serde_json::json!("default"));
        let plan = resolve_run_plan_from_config(
            config_without_default,
            ResolveContext::new("/tmp/nemo-fabric-claude-settings"),
        )
        .expect("valid Claude settings without optional default");
        assert!(
            !plan
                .config
                .harness
                .as_ref()
                .expect("harness")
                .settings
                .contains_key("setting_sources")
        );
    }

    #[test]
    fn validates_workflow_against_resolved_target_schema() {
        let path = repository_root().join("adapters/python/claude/claude.fabric-adapter.json");
        let resolved = resolved_workflow_target(path.clone(), Some(workflow_settings_schema()));
        let mut config = typed_config("nvidia.fabric.claude");
        config.workflow = Some(typed_workflow());

        validate_workflow(&config, Some(&resolved)).expect("valid workflow");

        config
            .workflow
            .as_mut()
            .expect("workflow")
            .settings
            .insert("llm_name".to_string(), serde_json::json!(7));
        let error = validate_workflow(&config, Some(&resolved))
            .expect_err("invalid workflow setting must fail");
        assert!(matches!(
            error,
            FabricError::InvalidWorkflow {
                adapter_id,
                descriptor_source: DescriptorSource::Bundled,
                descriptor_path,
                workflow_path,
                reason,
            } if adapter_id == "test.fabric.adapter"
                && descriptor_path == path
                && workflow_path == "workflow.settings.llm_name"
                && reason.contains("adapter target settings schema")
        ));
    }

    #[test]
    fn validates_and_projects_normalized_tool_definitions() {
        let path = repository_root().join("adapters/python/claude/claude.fabric-adapter.json");
        let mut descriptor = load_adapter_descriptor(&path).expect("Claude descriptor");
        descriptor
            .config
            .accepts
            .push(AdapterConfigField::ToolDefinitions);
        descriptor.tool_definition_schema = Some(tool_definition_schema());
        descriptor.extension_schemas.insert(
            AdapterExtensionPoint::ToolDefinition,
            serde_json::json!({
                "type": "object",
                "properties": {"profile": {"const": "strict"}},
                "required": ["profile"],
                "additionalProperties": false
            })
            .as_object()
            .expect("tool extension schema")
            .clone(),
        );
        let resolved = resolved_adapter(path, descriptor);
        let mut config = typed_config("nvidia.fabric.claude");
        config.skills = None;
        config.tools = Some(ToolsConfig {
            guard: None,
            definitions: BTreeMap::from([(
                "email_phishing_analyzer".to_string(),
                ToolDefinitionConfig {
                    kind: "function".to_string(),
                    r#ref: "email_phishing_analyzer".to_string(),
                    settings: serde_json::Map::from_iter([(
                        "llm".to_string(),
                        serde_json::json!("default"),
                    )]),
                    extensions: BTreeMap::from([(
                        "profile".to_string(),
                        serde_json::json!("strict"),
                    )]),
                },
            )]),
            enabled: Some(vec!["email_phishing_analyzer".to_string()]),
            blocked: vec!["browser".to_string()],
            extensions: BTreeMap::new(),
        });

        validate_tool_definitions(&config, Some(&resolved)).expect("valid definition");
        validate_agent_config_extensions(&config, Some(&resolved), None)
            .expect("valid definition extension");
        let capability_plan = resolve_capability_plan(
            &config,
            Path::new("/tmp/fabric-tool-definitions"),
            Some(&resolved),
        );
        let agent_config =
            project_agent_config(&config, &capability_plan, Some(&resolved.descriptor), None);
        let definition = agent_config
            .tools
            .as_ref()
            .and_then(|tools| tools.definitions.get("email_phishing_analyzer"))
            .expect("projected definition");
        assert_eq!(definition.kind, "function");
        assert_eq!(definition.r#ref, "email_phishing_analyzer");
        assert_eq!(definition.settings["llm"], "default");
        assert_eq!(definition.extensions["profile"], "strict");
        assert_eq!(
            capability_plan.tools.definitions,
            config.tools.as_ref().expect("tools").definitions
        );
        assert_eq!(
            agent_config.tools.as_ref().expect("agent tools").enabled,
            capability_plan.tools.enabled
        );
        assert_eq!(
            agent_config.tools.as_ref().expect("agent tools").blocked,
            capability_plan.tools.blocked
        );

        config
            .tools
            .as_mut()
            .expect("tools")
            .definitions
            .get_mut("email_phishing_analyzer")
            .expect("definition")
            .settings
            .insert("unknown".to_string(), serde_json::json!(true));
        let error = validate_tool_definitions(&config, Some(&resolved))
            .expect_err("unknown definition setting");
        assert!(matches!(
            error,
            FabricError::InvalidToolDefinition { definition_path, .. }
                if definition_path == "tools.definitions.email_phishing_analyzer.settings.unknown"
        ));
    }

    #[test]
    fn adapter_extensions_are_fail_closed_and_schema_validated() {
        let path = repository_root().join("adapters/python/claude/claude.fabric-adapter.json");
        let mut descriptor = load_adapter_descriptor(&path).expect("Claude descriptor");
        let resolved = resolved_adapter(path.clone(), descriptor.clone());
        let mut config = typed_config("nvidia.fabric.claude");
        config.skills = None;
        config.models.insert(
            "default".to_string(),
            serde_json::from_value(serde_json::json!({
                "provider": "nvidia",
                "model": "test-model",
                "profile": "fast"
            }))
            .expect("model extension"),
        );

        let error = validate_agent_config_extensions(&config, Some(&resolved), None)
            .expect_err("undeclared extension schema");
        assert!(matches!(
            error,
            FabricError::AdapterCompatibility { field, .. } if field == "models.default"
        ));

        descriptor.extension_schemas.insert(
            AdapterExtensionPoint::Model,
            serde_json::json!({
                "type": "object",
                "properties": {"profile": {"enum": ["fast", "accurate"]}},
                "required": ["profile"],
                "additionalProperties": false
            })
            .as_object()
            .expect("model extension schema")
            .clone(),
        );
        let resolved = resolved_adapter(path.clone(), descriptor);
        validate_agent_config_extensions(&config, Some(&resolved), None)
            .expect("declared extension is valid");

        config
            .models
            .get_mut("default")
            .expect("default model")
            .extensions
            .insert("profile".to_string(), serde_json::json!("slow"));
        let error = validate_agent_config_extensions(&config, Some(&resolved), None)
            .expect_err("invalid extension value");
        assert!(matches!(
            error,
            FabricError::InvalidAdapterExtension { extension_path, .. }
                if extension_path == "models.default.profile"
        ));
    }

    #[test]
    fn invocation_extensions_are_fail_closed_and_schema_validated() {
        let path = repository_root().join("adapters/python/claude/claude.fabric-adapter.json");
        let mut descriptor = load_adapter_descriptor(&path).expect("Claude descriptor");
        let request = AgentRunRequest {
            acknowledge_recovery: false,
            input: serde_json::json!("review"),
            relay_session_root: None,
            context: BTreeMap::new(),
            extensions: BTreeMap::from([("profile".to_string(), serde_json::json!("strict"))]),
        };

        let resolved = resolved_adapter(path.clone(), descriptor.clone());
        let error = validate_agent_run_request_extensions(&request, Some(&resolved))
            .expect_err("undeclared request extension schema");
        assert!(matches!(
            error,
            FabricError::AdapterCompatibility { field, .. } if field == "request.extensions"
        ));

        descriptor.extension_schemas.insert(
            AdapterExtensionPoint::RunRequest,
            serde_json::json!({
                "type": "object",
                "properties": {"profile": {"const": "strict"}},
                "required": ["profile"],
                "additionalProperties": false
            })
            .as_object()
            .expect("request extension schema")
            .clone(),
        );
        let resolved = resolved_adapter(path.clone(), descriptor.clone());
        validate_agent_run_request_extensions(&request, Some(&resolved))
            .expect("declared request extension");

        let result: AgentRunResult = serde_json::from_value(serde_json::json!({
            "status": "succeeded",
            "output": "done",
            "extensions": {"trace_id": "trace-1"}
        }))
        .expect("agent result");
        let error = validate_agent_run_result_extensions(&result, Some(&resolved))
            .expect_err("undeclared result extension schema");
        assert!(matches!(
            error,
            FabricError::AdapterCompatibility { field, .. } if field == "result.extensions"
        ));

        descriptor.extension_schemas.insert(
            AdapterExtensionPoint::RunResult,
            serde_json::json!({
                "type": "object",
                "properties": {"trace_id": {"type": "string"}},
                "required": ["trace_id"],
                "additionalProperties": false
            })
            .as_object()
            .expect("result extension schema")
            .clone(),
        );
        let resolved = resolved_adapter(path, descriptor);
        validate_agent_run_result_extensions(&result, Some(&resolved))
            .expect("declared result extension");
    }

    #[test]
    fn workflow_settings_are_fail_closed() {
        let path = repository_root().join("adapters/python/claude/claude.fabric-adapter.json");
        let resolved = resolved_workflow_target(path, None);
        let mut config = typed_config("nvidia.fabric.claude");
        config.workflow = Some(typed_workflow());

        let error = validate_workflow(&config, Some(&resolved))
            .expect_err("settings without a target schema must fail");
        assert!(matches!(
            error,
            FabricError::InvalidWorkflow { workflow_path, .. }
                if workflow_path == "workflow.settings.llm_name"
        ));

        config.workflow.as_mut().expect("workflow").settings.clear();
        validate_workflow(&config, Some(&resolved)).expect("empty settings need no schema");
    }

    #[test]
    fn rejects_blank_target_entrypoint_values() {
        for (field, value) in [("kind", " "), ("ref", "\t")] {
            let path = PathBuf::from("target.fabric-target.json");
            let mut resolved = resolved_workflow_target(path.clone(), None);
            let entrypoint = match &mut resolved.descriptor.target {
                AdapterTarget::Workflow(workflow) => &mut workflow.entrypoint,
            };
            if field == "kind" {
                entrypoint.kind = value.to_string();
            } else {
                entrypoint.r#ref = value.to_string();
            }

            let error = validate_adapter_target_descriptor_shape(&resolved.descriptor, &path)
                .expect_err("blank entrypoint must fail");
            assert!(matches!(
                error,
                FabricError::InvalidAdapterTargetDescriptor { message, .. }
                    if message.contains(&format!("spec.entrypoint.{field}"))
            ));
        }
    }

    #[test]
    fn validates_empty_settings_against_a_present_schema() {
        let path = repository_root().join("adapters/python/claude/claude.fabric-adapter.json");
        let mut descriptor = load_adapter_descriptor(&path).expect("Claude descriptor");
        descriptor.settings_schema = Some(
            serde_json::json!({
                "type": "object",
                "$defs": {
                    "token": {"type": "string"}
                },
                "properties": {
                    "token": {"$ref": "#/$defs/token"}
                },
                "required": ["token"],
                "additionalProperties": false
            })
            .as_object()
            .expect("object schema")
            .clone(),
        );
        let resolved = resolved_adapter(path.clone(), descriptor);

        let mut valid_config = typed_config("nvidia.fabric.claude");
        valid_config
            .harness
            .as_mut()
            .expect("harness")
            .settings
            .insert("token".to_string(), serde_json::json!("valid"));
        validate_harness_settings(&valid_config, Some(&resolved))
            .expect("self-contained schema reference");

        let error =
            validate_harness_settings(&typed_config("nvidia.fabric.claude"), Some(&resolved))
                .expect_err("required setting");

        assert!(matches!(
            error,
            FabricError::InvalidHarnessSettings {
                adapter_id,
                descriptor_source: DescriptorSource::Bundled,
                descriptor_path,
                settings_path,
                ..
            } if adapter_id == "nvidia.fabric.claude"
                && descriptor_path == path
                && settings_path == "harness.settings.token"
        ));
    }

    #[test]
    fn reports_item_path_after_prefix_items() {
        let path = repository_root().join("adapters/python/claude/claude.fabric-adapter.json");
        let mut descriptor = load_adapter_descriptor(&path).expect("Claude descriptor");
        descriptor.settings_schema = Some(
            serde_json::json!({
                "type": "object",
                "properties": {
                    "values": {
                        "type": "array",
                        "prefixItems": [
                            {"type": "string"},
                            {"type": "string"}
                        ],
                        "items": {"type": "boolean"}
                    }
                },
                "additionalProperties": false
            })
            .as_object()
            .expect("object schema")
            .clone(),
        );
        let resolved = resolved_adapter(path, descriptor);
        let mut config = typed_config("nvidia.fabric.claude");
        config.harness.as_mut().expect("harness").settings.insert(
            "values".to_string(),
            serde_json::json!(["first", "second", "invalid"]),
        );

        let error = validate_harness_settings(&config, Some(&resolved))
            .expect_err("item after prefixItems has the wrong type");

        assert!(matches!(
            error,
            FabricError::InvalidHarnessSettings { settings_path, .. }
                if settings_path == "harness.settings.values.2"
        ));
    }

    #[test]
    fn rejects_invalid_repository_claude_settings_with_descriptor_context() {
        let cases = [
            (
                "unknown",
                serde_json::json!(true),
                "harness.settings.unknown",
            ),
            (
                "permission_mode",
                serde_json::json!("invalid"),
                "harness.settings.permission_mode",
            ),
            (
                "permission_mode",
                serde_json::json!(false),
                "harness.settings.permission_mode",
            ),
            (
                "max_budget_usd",
                serde_json::json!(0),
                "harness.settings.max_budget_usd",
            ),
            (
                "setting_sources",
                serde_json::json!(["user", "invalid"]),
                "harness.settings.setting_sources.1",
            ),
        ];

        for (name, value, expected_path) in cases {
            let mut config = typed_config("nvidia.fabric.claude");
            config
                .harness
                .as_mut()
                .expect("harness")
                .settings
                .insert(name.to_string(), value);

            let error = resolve_run_plan_from_config(
                config,
                ResolveContext::new("/tmp/nemo-fabric-claude-settings"),
            )
            .expect_err("invalid Claude settings");

            assert!(matches!(
                error,
                FabricError::InvalidHarnessSettings {
                    adapter_id,
                    descriptor_source: DescriptorSource::Bundled,
                    descriptor_path,
                    settings_path,
                    ..
                } if adapter_id == "nvidia.fabric.claude"
                    && descriptor_path.ends_with("adapters/python/claude/claude.fabric-adapter.json")
                    && settings_path == expected_path
            ));
        }
    }

    #[test]
    fn unknown_adapter_precedes_harness_settings_validation() {
        let mut config = typed_config("test.fabric.missing");
        config
            .harness
            .as_mut()
            .expect("harness")
            .settings
            .insert("unknown".to_string(), serde_json::json!(true));

        let error = resolve_run_plan_from_config(config, ResolveContext::new(repository_root()))
            .expect_err("missing adapter");

        assert!(matches!(
            error,
            FabricError::UnknownAdapter { adapter_id, .. } if adapter_id == "test.fabric.missing"
        ));
    }

    #[test]
    fn malformed_adapter_settings_schema_fails_descriptor_loading() {
        struct RemoveFileOnDrop(PathBuf);

        impl Drop for RemoveFileOnDrop {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        let path = std::env::temp_dir().join(format!(
            "nemo-fabric-malformed-settings-schema-{}.json",
            std::process::id()
        ));
        let _cleanup = RemoveFileOnDrop(path.clone());
        std::fs::write(
            &path,
            serde_json::to_vec_pretty(&serde_json::json!({
                "contract_version": ADAPTER_CONTRACT_VERSION,
                "adapter_id": "test.fabric.malformed",
                "adapter_kind": "python",
                "settings_schema": {"type": 7}
            }))
            .expect("descriptor JSON"),
        )
        .expect("write malformed descriptor");

        let error = load_adapter_descriptor(&path).expect_err("malformed settings schema");

        assert!(matches!(
            error,
            FabricError::InvalidAdapterDescriptor {
                path: error_path,
                message,
            } if error_path == path && message.contains("settings_schema")
        ));
    }

    #[test]
    fn adapter_settings_schema_root_type_must_allow_objects() {
        let path = repository_root().join("adapters/python/claude/claude.fabric-adapter.json");
        let valid_descriptor = load_adapter_descriptor(&path).expect("Claude descriptor");

        for root_type in ["string", "array"] {
            let mut descriptor = valid_descriptor.clone();
            descriptor.settings_schema = Some(
                serde_json::json!({"type": root_type})
                    .as_object()
                    .expect("settings schema object")
                    .clone(),
            );

            let error = validate_adapter_descriptor_shape(&descriptor, &path)
                .expect_err("non-object settings schema");

            assert!(matches!(
                error,
                FabricError::InvalidAdapterDescriptor {
                    path: error_path,
                    message,
                } if error_path == path
                    && message.contains(
                        "settings_schema root type must allow object instances"
                    )
            ));
        }
    }

    #[test]
    fn adapter_model_schema_must_be_valid_and_allow_objects() {
        let path = repository_root().join("adapters/python/claude/claude.fabric-adapter.json");
        let valid_descriptor = load_adapter_descriptor(&path).expect("Claude descriptor");

        for (schema, expected) in [
            (
                serde_json::json!({"type": 7}),
                "model_schema is not valid JSON Schema",
            ),
            (
                serde_json::json!({"type": "string"}),
                "model_schema root type must allow object instances",
            ),
        ] {
            let mut descriptor = valid_descriptor.clone();
            descriptor.model_schema =
                Some(schema.as_object().expect("model schema object").clone());

            let error = validate_adapter_descriptor_shape(&descriptor, &path)
                .expect_err("invalid model schema");
            assert!(matches!(
                error,
                FabricError::InvalidAdapterDescriptor {
                    path: error_path,
                    message,
                } if error_path == path && message.contains(expected)
            ));
        }
    }

    #[test]
    fn adapter_target_settings_schema_must_be_valid_and_allow_objects() {
        let path = repository_root().join("adapters/python/claude/claude.fabric-adapter.json");

        for (schema, expected) in [
            (
                serde_json::json!({"type": 7}),
                "spec.settings_schema is not valid JSON Schema",
            ),
            (
                serde_json::json!({"type": "string"}),
                "spec.settings_schema root type must allow object instances",
            ),
        ] {
            let mut descriptor = resolved_workflow_target(path.clone(), None).descriptor;
            let AdapterTarget::Workflow(workflow) = &mut descriptor.target;
            workflow.settings_schema = Some(
                schema
                    .as_object()
                    .expect("workflow settings schema object")
                    .clone(),
            );

            let error = validate_adapter_target_descriptor_shape(&descriptor, &path)
                .expect_err("invalid workflow settings schema");
            assert!(matches!(
                error,
                FabricError::InvalidAdapterTargetDescriptor {
                    path: error_path,
                    message,
                } if error_path == path && message.contains(expected)
            ));
        }
    }

    #[test]
    fn external_settings_schema_reference_fails_descriptor_loading() {
        struct RemoveFileOnDrop(PathBuf);

        impl Drop for RemoveFileOnDrop {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        let path = std::env::temp_dir().join(format!(
            "nemo-fabric-external-settings-schema-{}.json",
            std::process::id()
        ));
        let _cleanup = RemoveFileOnDrop(path.clone());
        std::fs::write(
            &path,
            serde_json::to_vec_pretty(&serde_json::json!({
                "contract_version": ADAPTER_CONTRACT_VERSION,
                "adapter_id": "test.fabric.external-schema",
                "adapter_kind": "python",
                "settings_schema": {
                    "$ref": "https://schemas.example.test/settings.json"
                }
            }))
            .expect("descriptor JSON"),
        )
        .expect("write descriptor with external schema reference");

        let error = load_adapter_descriptor(&path).expect_err("external settings schema");

        assert!(matches!(
            error,
            FabricError::InvalidAdapterDescriptor {
                path: error_path,
                message,
            } if error_path == path && message.contains("settings_schema")
        ));
    }

    #[test]
    fn descriptor_registry_deduplicates_identical_records_and_rejects_conflicts() {
        struct RemoveDirOnDrop(PathBuf);

        impl Drop for RemoveDirOnDrop {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let root = std::env::temp_dir().join(format!(
            "nemo-fabric-adapter-discovery-{}",
            std::process::id()
        ));
        let _cleanup = RemoveDirOnDrop(root.clone());
        let installed_directory = root.join("installed");
        let base_dir = root.join("agent");
        let installed_descriptor =
            installed_directory.join("stopgap/installed.fabric-adapter.json");
        let local_descriptor = base_dir.join("metadata/local.fabric-adapter.json");
        let descriptor = |module: &str, setting: &str| {
            serde_json::json!({
                "contract_version": ADAPTER_CONTRACT_VERSION,
                "adapter_id": "test.fabric.installed",
                "adapter_kind": "python",
                "runner": {"module": module},
                "config": {"accepts": ["skills"]},
                "settings_schema": {
                    "type": "object",
                    "properties": {
                        (setting): {"type": "boolean"}
                    },
                    "additionalProperties": false
                }
            })
        };

        std::fs::create_dir_all(installed_descriptor.parent().expect("installed parent"))
            .expect("create installed adapter directory");
        std::fs::write(
            &installed_descriptor,
            serde_json::to_vec_pretty(&descriptor("installed.adapter", "installed_only"))
                .expect("descriptor JSON"),
        )
        .expect("write installed descriptor");

        let mut installed_config = typed_config("test.fabric.installed");
        installed_config
            .harness
            .as_mut()
            .expect("harness")
            .settings
            .insert("installed_only".to_string(), serde_json::json!(true));
        let plan = resolve_run_plan_from_config_with_adapter_directories(
            installed_config.clone(),
            ResolveContext::new(&base_dir),
            std::slice::from_ref(&installed_directory),
        )
        .expect("installed adapter plan");
        let expected_installed_descriptor = installed_descriptor
            .canonicalize()
            .expect("canonical installed descriptor");
        assert_eq!(
            plan.adapter_descriptor
                .as_ref()
                .map(|adapter| adapter.primary().path.as_path()),
            Some(expected_installed_descriptor.as_path())
        );

        std::fs::create_dir_all(local_descriptor.parent().expect("local parent"))
            .expect("create local adapter directory");
        std::fs::write(
            &local_descriptor,
            serde_json::to_vec_pretty(&descriptor("installed.adapter", "installed_only"))
                .expect("descriptor JSON"),
        )
        .expect("write local descriptor");

        let mut local_config = installed_config.clone();
        local_config.discovery = Some(DiscoveryConfig {
            local_paths: vec![local_descriptor.clone()],
            extensions: BTreeMap::new(),
        });
        let plan = resolve_run_plan_from_config_with_adapter_directories(
            local_config.clone(),
            ResolveContext::new(&base_dir),
            std::slice::from_ref(&installed_directory),
        )
        .expect("semantically identical records are deduplicated");
        let resolved = plan.adapter_descriptor.expect("resolved adapter");
        assert_eq!(resolved.provenance.len(), 2);

        std::fs::write(
            &local_descriptor,
            serde_json::to_vec_pretty(&descriptor("local.adapter", "local_only"))
                .expect("descriptor JSON"),
        )
        .expect("write conflicting local descriptor");

        let error = resolve_run_plan_from_config_with_adapter_directories(
            local_config,
            ResolveContext::new(&base_dir),
            &[installed_directory],
        )
        .expect_err("distinct records with one id are ambiguous");
        assert!(matches!(
            error,
            FabricError::AmbiguousDescriptor {
                descriptor_kind: "adapter",
                id,
                paths,
            } if id == "test.fabric.installed"
                && paths.len() == 2
        ));
    }
    #[test]
    fn remote_environment_paths_are_not_resolved_on_the_host() {
        let mut config = typed_config("nvidia.fabric.hermes");
        let environment = config.environment.as_mut().expect("environment");
        environment.provider = "openshell".to_string();
        environment.workspace = Some(PathBuf::from("/sandbox/workspace"));
        environment.artifacts = Some(PathBuf::from("/sandbox/artifacts"));
        let plan =
            resolve_environment_plan(&config, Path::new("host/base")).expect("environment plan");
        assert_eq!(plan.workspace, Some(PathBuf::from("/sandbox/workspace")));
        assert_eq!(plan.artifacts, Some(PathBuf::from("/sandbox/artifacts")));
        config.environment.as_mut().expect("environment").workspace =
            Some(PathBuf::from("relative/task/workspace"));
        let plan =
            resolve_environment_plan(&config, Path::new("host/base")).expect("environment plan");
        assert_eq!(
            plan.workspace,
            Some(PathBuf::from("relative/task/workspace"))
        );
    }
    #[test]
    fn remote_environment_does_not_use_the_host_artifact_destination() {
        let mut config = typed_config("nvidia.fabric.hermes");
        let environment = config.environment.as_mut().expect("environment");
        environment.provider = "openshell".to_string();
        environment.artifacts = None;
        config.runtime.artifacts = Some(PathBuf::from("host/review-results"));
        let plan =
            resolve_environment_plan(&config, Path::new("host/base")).expect("environment plan");
        assert_eq!(plan.artifacts, None);
    }
    #[test]
    fn openshell_paths_reject_host_syntax_and_parent_traversal() {
        for value in [
            "relative",
            "C:/workspace",
            "/sandbox/../host",
            "/sandbox\\workspace",
            "/sandbox\0workspace",
        ] {
            let mut config = typed_config("nvidia.fabric.hermes");
            let environment = config.environment.as_mut().expect("environment");
            environment.provider = "openshell".to_string();
            environment.workspace = Some(PathBuf::from(value));
            let error = validate_config(&config).expect_err("invalid task path");
            assert!(
                matches!(error, FabricError::InvalidConfig {field, ..} if field == "environment.workspace")
            );
        }
    }

    // Structured skills: `directories`, `bundled` and `duplicates`.

    fn config_with_skills(skills: Value) -> FabricConfig {
        let mut config = typed_config("nvidia.fabric.hermes");
        config.skills = Some(serde_json::from_value(skills).expect("typed skills config"));
        config
    }

    fn full_skills_support() -> AdapterSkillsSupport {
        serde_json::from_value(serde_json::json!({
            "directory_loading": {
                "supported_entries": ["skill", "folder"],
                "skill_file": "SKILL.md",
                "discovery": {
                    "traversal": "recursive",
                    "nested_skills": "include",
                    "depth_limit": {"kind": "no_fixed_limit"}
                },
                "parsing": {
                    "required_frontmatter_fields": [],
                    "name_fallback": "directory_name",
                    "frontmatter_errors": "recover_key_value"
                }
            },
            "bundled": {
                "default": "enabled",
                "supports_enable": true,
                "supports_disable": true,
                "supports_include": true,
                "supports_exclude": true
            },
            "duplicates": {
                "supported_policies": ["reject", "first_wins", "last_wins"]
            }
        }))
        .expect("full skills support")
    }

    fn hermes_with_skills(skills: Option<AdapterSkillsSupport>) -> ResolvedAdapterDescriptor {
        let path = repository_root().join("adapters/python/hermes/hermes.fabric-adapter.json");
        let mut descriptor = load_adapter_descriptor(&path).expect("Hermes descriptor");
        assert!(
            descriptor
                .config
                .accepts
                .contains(&AdapterConfigField::Skills)
        );
        descriptor.skills = skills;
        resolved_adapter(path, descriptor)
    }

    fn plan_with(
        config: FabricConfig,
        adapter: ResolvedAdapterDescriptor,
        enforce_compatibility: bool,
    ) -> Result<RunPlan> {
        resolve_selected_descriptors(
            config,
            PathBuf::from("/tmp/fabric-skills"),
            Some(adapter),
            None,
            enforce_compatibility,
        )
    }

    fn compatibility_field(error: FabricError) -> (String, String) {
        match error {
            FabricError::AdapterCompatibility { field, reason, .. } => (field, reason),
            other => panic!("expected an adapter compatibility error, found {other:?}"),
        }
    }

    fn invalid_config_field(error: FabricError) -> (String, String) {
        match error {
            FabricError::InvalidConfig { field, reason } => (field, reason),
            other => panic!("expected an invalid config error, found {other:?}"),
        }
    }

    #[test]
    fn skill_config_round_trips_structured_fields_without_leaking_into_extensions() {
        let value = serde_json::json!({
            "directories": [
                {"skill": "skills/review"},
                {"folder": "/sandbox/team-skills"}
            ],
            "bundled": {"enabled": true, "include": []},
            "duplicates": "last_wins",
            "profile": {"mode": "strict"}
        });
        let skills: SkillConfig = serde_json::from_value(value.clone()).expect("skills config");

        assert_eq!(
            skills.directories,
            Some(vec![
                SkillDirectory::Skill(PathBuf::from("skills/review")),
                SkillDirectory::Folder(PathBuf::from("/sandbox/team-skills")),
            ])
        );
        assert_eq!(
            skills.bundled,
            Some(BundledSkills {
                enabled: true,
                include: Some(Vec::new()),
                exclude: None,
            })
        );
        assert_eq!(skills.duplicates, Some(SkillDuplicatePolicy::LastWins));
        assert_eq!(
            skills.extensions.keys().collect::<Vec<_>>(),
            vec!["profile"],
            "named skill fields must not leak into extensions"
        );
        assert_eq!(serde_json::to_value(&skills).expect("skills JSON"), value);

        let defaults: SkillConfig = serde_json::from_value(serde_json::json!({
            "directories": null,
            "bundled": {},
            "duplicates": null
        }))
        .expect("null structured fields");
        assert_eq!(defaults.directories, None);
        assert_eq!(defaults.duplicates, None);
        assert_eq!(defaults.bundled, Some(BundledSkills::default()));
        assert!(defaults.extensions.is_empty());
        assert_eq!(
            serde_json::to_value(&defaults).expect("defaults JSON"),
            serde_json::json!({"bundled": {"enabled": true}})
        );
        let error = serde_json::from_value::<SkillConfig>(serde_json::json!({
            "bundled": {"exlude": ["a"]}
        }))
        .expect_err("bundled fields are closed");
        assert!(
            error.to_string().contains("unknown field `exlude`"),
            "{error}"
        );
    }

    #[test]
    fn skill_directory_entries_need_exactly_one_string_path() {
        for (entry, expected) in [
            (
                serde_json::json!({"skill": "/a", "folder": "/b"}),
                "skills.directories[1]: must contain exactly one of `skill` or `folder`, found both",
            ),
            (
                serde_json::json!({}),
                "skills.directories[1]: must contain exactly one of `skill` or `folder`, found neither",
            ),
            (
                serde_json::json!({"path": "/a"}),
                "skills.directories[1]: unknown key `path`; expected exactly one of `skill` or `folder`",
            ),
            (
                serde_json::json!({"skill": "/a", "extra": true}),
                "skills.directories[1]: unknown key `extra`; expected exactly one of `skill` or `folder`",
            ),
            (
                serde_json::json!({"skill": 3}),
                "skills.directories[1].skill: must be a string path",
            ),
            (
                serde_json::json!({"folder": null}),
                "skills.directories[1]: must contain exactly one of `skill` or `folder`, found neither",
            ),
            (
                serde_json::json!({"skill": null, "folder": null}),
                "skills.directories[1]: must contain exactly one of `skill` or `folder`, found neither",
            ),
            (
                serde_json::json!({"skill": "/a", "path": null}),
                "skills.directories[1]: unknown key `path`; expected exactly one of `skill` or `folder`",
            ),
            (
                serde_json::json!({"skill": ""}),
                "skills.directories[1].skill: must be a non-empty path",
            ),
            (
                serde_json::json!({"folder": " \t"}),
                "skills.directories[1].folder: must be a non-empty path",
            ),
            (
                serde_json::json!("/a"),
                "skills.directories[1]: must be an object with exactly one of `skill` or `folder`",
            ),
        ] {
            let mut value =
                serde_json::to_value(typed_config("nvidia.fabric.hermes")).expect("config JSON");
            value["skills"] = serde_json::json!({
                "directories": [{"folder": "/ok"}, entry]
            });
            let error =
                serde_json::from_value::<FabricConfig>(value).expect_err("invalid entry must fail");
            assert!(error.to_string().contains(expected), "{error}");
        }

        let error = serde_json::from_value::<SkillConfig>(serde_json::json!({
            "directories": {"skill": "/a"}
        }))
        .expect_err("directories must be a list");
        assert!(
            error
                .to_string()
                .contains("skills.directories: must be a list of skill directory entries"),
            "{error}"
        );

        let error = serde_json::from_value::<AgentSkillConfig>(serde_json::json!({
            "directories": [{"skill": "/a", "folder": "/b"}]
        }))
        .expect_err("southbound entries are checked too");
        assert!(
            error
                .to_string()
                .contains("agent_config.skills.directories[0]: must contain exactly one"),
            "{error}"
        );
        let single = serde_json::from_value::<SkillDirectory>(serde_json::json!({"folder": "/a"}))
            .expect("one entry");
        assert_eq!(single.kind(), SkillDirectoryKind::Folder);
        assert_eq!(single.path(), Path::new("/a"));

        // A key set to null is absent, northbound and southbound, as in the
        // Python bindings.
        for entry in [
            serde_json::json!({"skill": "/a", "folder": null}),
            serde_json::json!({"folder": null, "skill": "/a"}),
        ] {
            let parsed = serde_json::from_value::<SkillDirectory>(entry.clone())
                .unwrap_or_else(|error| panic!("{entry}: {error}"));
            assert_eq!(parsed, SkillDirectory::Skill(PathBuf::from("/a")));
            assert_eq!(
                serde_json::to_value(&parsed).expect("entry JSON"),
                serde_json::json!({"skill": "/a"})
            );
            let skills = serde_json::from_value::<SkillConfig>(
                serde_json::json!({"directories": [entry.clone()]}),
            )
            .expect("config entry");
            assert_eq!(skills.directories, Some(vec![parsed.clone()]));
            let agent = serde_json::from_value::<AgentSkillConfig>(
                serde_json::json!({"directories": [entry]}),
            )
            .expect("agent entry");
            assert_eq!(agent.directories, Some(vec![parsed]));
        }
    }

    #[test]
    fn skill_config_validation_names_the_failing_field() {
        for (skills, field, reason) in [
            (
                serde_json::json!({"paths": ["skills/review"], "directories": []}),
                "skills.directories",
                "cannot be combined with skills.paths",
            ),
            (
                serde_json::json!({"duplicates": "reject"}),
                "skills.duplicates",
                "requires skills.directories",
            ),
            (
                serde_json::json!({"paths": ["skills/review"], "duplicates": "first_wins"}),
                "skills.duplicates",
                "requires skills.directories",
            ),
            (
                serde_json::json!({"bundled": {"include": [], "exclude": []}}),
                "skills.bundled",
                "set at most one of include or exclude",
            ),
            (
                serde_json::json!({"bundled": {"enabled": false, "include": ["a"]}}),
                "skills.bundled.include",
                "cannot be set when skills.bundled.enabled is false",
            ),
            (
                serde_json::json!({"bundled": {"enabled": false, "exclude": []}}),
                "skills.bundled.exclude",
                "cannot be set when skills.bundled.enabled is false",
            ),
            (
                serde_json::json!({"bundled": {"include": ["a", " "]}}),
                "skills.bundled.include",
                "entries must be non-empty strings",
            ),
            (
                serde_json::json!({"bundled": {"exclude": [""]}}),
                "skills.bundled.exclude",
                "entries must be non-empty strings",
            ),
        ] {
            let error = validate_config(&config_with_skills(skills.clone()))
                .expect_err("invalid skills config must fail");
            let (actual_field, actual_reason) = invalid_config_field(error);
            assert_eq!(actual_field, field, "{skills}");
            assert!(actual_reason.contains(reason), "{actual_reason}");
        }

        for skills in [
            serde_json::json!({"paths": [], "directories": [{"skill": "a"}]}),
            serde_json::json!({"directories": []}),
            serde_json::json!({"directories": [], "duplicates": "reject"}),
            serde_json::json!({"paths": ["skills/review"], "bundled": {"exclude": []}}),
            serde_json::json!({"bundled": {"enabled": false}}),
            serde_json::json!({"bundled": {"include": []}}),
        ] {
            validate_config(&config_with_skills(skills.clone()))
                .unwrap_or_else(|error| panic!("{skills} must be valid: {error}"));
        }

        // Entries built in Rust bypass serde; validation still names the field.
        for (entry, field) in [
            (
                SkillDirectory::Skill(PathBuf::new()),
                "skills.directories[1].skill",
            ),
            (
                SkillDirectory::Folder(PathBuf::from("  ")),
                "skills.directories[1].folder",
            ),
        ] {
            let mut config = typed_config("nvidia.fabric.hermes");
            config.skills = Some(SkillConfig {
                directories: Some(vec![SkillDirectory::Folder(PathBuf::from("/ok")), entry]),
                ..SkillConfig::default()
            });
            let (actual_field, reason) =
                invalid_config_field(validate_config(&config).expect_err("blank path must fail"));
            assert_eq!(actual_field, field);
            assert_eq!(reason, "must be a non-empty path");
        }

        let error = resolve_run_plan_from_config(
            config_with_skills(serde_json::json!({"duplicates": "reject"})),
            ResolveContext::new("/tmp/fabric-skills"),
        )
        .expect_err("plan resolution validates skills");
        assert_eq!(invalid_config_field(error).0, "skills.duplicates");
    }

    #[test]
    fn structured_skills_resolve_relative_paths_and_reach_the_adapter() {
        let config = config_with_skills(serde_json::json!({
            "directories": [
                {"skill": "skills/review"},
                {"folder": "./team/../shared-skills"},
                {"folder": "/sandbox/team-skills"}
            ],
            "bundled": {"include": []},
            "duplicates": "last_wins",
            "profile": "strict"
        }));
        let mut adapter = hermes_with_skills(Some(full_skills_support()));
        adapter.descriptor.extension_schemas.insert(
            AdapterExtensionPoint::Skills,
            serde_json::json!({
                "type": "object",
                "properties": {"profile": {"type": "string"}},
                "additionalProperties": false
            })
            .as_object()
            .expect("skills extension schema")
            .clone(),
        );
        let plan = plan_with(config, adapter, true).expect("supported structured skills");
        let expected = vec![
            SkillDirectory::Skill(PathBuf::from("/tmp/fabric-skills/skills/review")),
            SkillDirectory::Folder(PathBuf::from("/tmp/fabric-skills/team/../shared-skills")),
            SkillDirectory::Folder(PathBuf::from("/sandbox/team-skills")),
        ];

        assert_eq!(
            plan.capability_plan.skill_directories,
            Some(expected.clone())
        );
        assert_eq!(
            plan.capability_plan.native.skill_directories,
            Some(expected)
        );
        assert_eq!(
            plan.capability_plan.unsupported,
            CapabilityTargetPlan::default()
        );
        assert!(plan.capability_plan.skill_paths.is_empty());
        assert_eq!(
            plan.capability_plan
                .routes
                .iter()
                .map(|route| (route.name.as_str(), route.target))
                .collect::<Vec<_>>(),
            vec![
                ("skills.directories", CapabilityTarget::HarnessNative),
                ("skills.bundled", CapabilityTarget::HarnessNative),
                ("skills.duplicates", CapabilityTarget::HarnessNative),
            ]
        );
        assert_eq!(
            serde_json::to_value(plan.agent_config.skills).expect("agent skills JSON"),
            serde_json::json!({
                "directories": [
                    {"skill": "/tmp/fabric-skills/skills/review"},
                    {"folder": "/tmp/fabric-skills/team/../shared-skills"},
                    {"folder": "/sandbox/team-skills"}
                ],
                "bundled": {"enabled": true, "include": []},
                "duplicates": "last_wins",
                "extensions": {"profile": "strict"}
            })
        );
    }

    #[test]
    fn skills_block_reaches_the_adapter_for_each_structured_field_alone() {
        let support = Some(full_skills_support());
        for (skills, expected) in [
            (
                serde_json::json!({"directories": []}),
                serde_json::json!({"directories": []}),
            ),
            (
                serde_json::json!({"bundled": {"enabled": false}}),
                serde_json::json!({"bundled": {"enabled": false}}),
            ),
            (
                serde_json::json!({"directories": [], "duplicates": "reject"}),
                serde_json::json!({"directories": [], "duplicates": "reject"}),
            ),
            (
                serde_json::json!({"paths": ["skills/review"], "bundled": {"exclude": ["a"]}}),
                serde_json::json!({
                    "paths": ["/tmp/fabric-skills/skills/review"],
                    "bundled": {"enabled": true, "exclude": ["a"]}
                }),
            ),
        ] {
            let plan = plan_with(
                config_with_skills(skills.clone()),
                hermes_with_skills(support.clone()),
                true,
            )
            .unwrap_or_else(|error| panic!("{skills}: {error}"));
            assert_eq!(
                serde_json::to_value(plan.agent_config.skills).expect("agent skills JSON"),
                expected,
                "{skills}"
            );
        }

        // An empty list asks for no external skills: it needs no capability and
        // is not sent to adapters without directory loading.
        let mut support = full_skills_support();
        support.directory_loading = None;
        for adapter in [hermes_with_skills(Some(support)), hermes_with_skills(None)] {
            let plan = plan_with(
                config_with_skills(serde_json::json!({"directories": []})),
                adapter,
                true,
            )
            .expect("empty directories never fail");
            assert_eq!(plan.agent_config.skills, None);
            assert!(plan.capability_plan.routes.is_empty());
            assert_eq!(plan.capability_plan.skill_directories, Some(Vec::new()));
            assert_eq!(plan.capability_plan.native.skill_directories, None);
        }
    }

    #[test]
    fn duplicates_are_sent_only_with_directories() {
        // Descriptors cannot declare a duplicate policy without directory
        // loading.
        let path = repository_root().join("adapters/python/hermes/hermes.fabric-adapter.json");
        let mut descriptor = load_adapter_descriptor(&path).expect("Hermes descriptor");
        let mut support = full_skills_support();
        support.directory_loading = None;
        descriptor.skills = Some(support.clone());
        let error = validate_adapter_descriptor_shape(&descriptor, &path)
            .expect_err("duplicates without directory loading");
        assert!(
            matches!(
                &error,
                FabricError::InvalidAdapterDescriptor { message, .. }
                    if message == "skills.duplicates requires skills.directory_loading"
            ),
            "{error:?}"
        );
        support.duplicates = None;
        descriptor.skills = Some(support);
        validate_adapter_descriptor_shape(&descriptor, &path)
            .expect("bundled support alone stays valid");

        // The projection never sends a policy without the entries it governs.
        let config = config_with_skills(serde_json::json!({
            "directories": [], "duplicates": "reject"
        }));
        let adapter = hermes_with_skills(Some(full_skills_support()));
        let mut capability_plan = plan_with(config.clone(), adapter.clone(), true)
            .expect("supported plan")
            .capability_plan;
        assert_eq!(
            capability_plan.native.skill_duplicates,
            Some(SkillDuplicatePolicy::Reject)
        );
        capability_plan.native.skill_directories = None;
        let projected =
            project_agent_config(&config, &capability_plan, Some(&adapter.descriptor), None);
        assert_eq!(projected.skills, None);
        capability_plan.native.bundled_skills = Some(BundledSkills::default());
        let projected =
            project_agent_config(&config, &capability_plan, Some(&adapter.descriptor), None);
        let skills = projected.skills.expect("bundled skills are sent");
        assert_eq!((skills.directories, skills.duplicates), (None, None));
    }

    #[test]
    fn structured_skills_require_the_matching_descriptor_capability() {
        let without = |edit: fn(&mut AdapterSkillsSupport)| {
            let mut support = full_skills_support();
            edit(&mut support);
            Some(support)
        };
        let cases: Vec<(Value, Option<AdapterSkillsSupport>, &str, &str)> = vec![
            // Missing blocks.
            (
                serde_json::json!({"directories": [{"folder": "/a"}]}),
                None,
                "skills.directories",
                "does not declare `skills.directory_loading` support",
            ),
            (
                serde_json::json!({"directories": [{"folder": "/a"}]}),
                without(|support| support.directory_loading = None),
                "skills.directories",
                "does not declare `skills.directory_loading` support",
            ),
            (
                serde_json::json!({"bundled": {}}),
                without(|support| support.bundled = None),
                "skills.bundled",
                "does not declare `skills.bundled` support",
            ),
            (
                serde_json::json!({"directories": [], "duplicates": "reject"}),
                without(|support| support.duplicates = None),
                "skills.duplicates",
                "does not declare `skills.duplicates` support",
            ),
            // Unsupported entry kinds.
            (
                serde_json::json!({"directories": [{"folder": "/a"}, {"skill": "/b"}]}),
                without(|support| {
                    support
                        .directory_loading
                        .as_mut()
                        .expect("directory loading")
                        .supported_entries = vec![SkillDirectoryKind::Folder];
                }),
                "skills.directories[1].skill",
                "does not support `skill` entries; supported entries: folder",
            ),
            (
                serde_json::json!({"directories": [{"skill": "/b"}, {"folder": "/a"}]}),
                without(|support| {
                    support
                        .directory_loading
                        .as_mut()
                        .expect("directory loading")
                        .supported_entries = vec![SkillDirectoryKind::Skill];
                }),
                "skills.directories[1].folder",
                "does not support `folder` entries; supported entries: skill",
            ),
            // Unsupported bundled operations.
            (
                serde_json::json!({"bundled": {}}),
                without(|support| {
                    support.bundled.as_mut().expect("bundled").supports_enable = false;
                }),
                "skills.bundled",
                "does not support enabling all bundled skills (`supports_enable`)",
            ),
            (
                serde_json::json!({"bundled": {"enabled": false}}),
                without(|support| {
                    support.bundled.as_mut().expect("bundled").supports_disable = false;
                }),
                "skills.bundled.enabled",
                "does not support disabling bundled skills (`supports_disable`)",
            ),
            (
                serde_json::json!({"bundled": {"include": []}}),
                without(|support| {
                    support.bundled.as_mut().expect("bundled").supports_include = false;
                }),
                "skills.bundled.include",
                "(`supports_include`)",
            ),
            (
                serde_json::json!({"bundled": {"exclude": []}}),
                without(|support| {
                    support.bundled.as_mut().expect("bundled").supports_exclude = false;
                }),
                "skills.bundled.exclude",
                "(`supports_exclude`)",
            ),
            // A policy without directory loading, from a descriptor built in
            // code; loaded descriptors reject this shape.
            (
                serde_json::json!({"directories": [], "duplicates": "reject"}),
                without(|support| support.directory_loading = None),
                "skills.duplicates",
                "which `skills.duplicates` requires",
            ),
            // Unsupported duplicate policies.
            (
                serde_json::json!({"directories": [], "duplicates": "last_wins"}),
                without(|support| {
                    support
                        .duplicates
                        .as_mut()
                        .expect("duplicates")
                        .supported_policies = vec![
                        SkillDuplicatePolicy::Reject,
                        SkillDuplicatePolicy::FirstWins,
                    ];
                }),
                "skills.duplicates",
                "policy `last_wins` is not supported; supported policies: reject, first_wins",
            ),
        ];
        for (skills, support, field, reason) in cases {
            let config = config_with_skills(skills.clone());
            let adapter = hermes_with_skills(support);
            let issues = adapter_config_compatibility_issues(&config, Some(&adapter.descriptor));
            assert_eq!(issues.len(), 1, "{skills}: {issues:?}");
            assert_eq!(issues[0].field, field, "{skills}");
            assert!(issues[0].reason.contains(reason), "{}", issues[0].reason);

            let (actual_field, actual_reason) = compatibility_field(
                plan_with(config.clone(), adapter.clone(), true)
                    .expect_err("unsupported skills must fail planning"),
            );
            assert_eq!(actual_field, field, "{skills}");
            assert!(actual_reason.contains(reason), "{actual_reason}");

            // Diagnostic plans keep the unsupported request out of the adapter.
            let plan = plan_with(config, adapter, false).expect("diagnostic plan");
            assert!(
                plan.capability_plan
                    .routes
                    .iter()
                    .any(|route| route.target == CapabilityTarget::Unsupported
                        && field.starts_with(&route.config_field())),
                "{skills}: {:?}",
                plan.capability_plan.routes
            );
            assert!(
                plan.agent_config.skills.as_ref().is_none_or(|skills| {
                    skills.directories.as_ref().is_none_or(Vec::is_empty)
                        && skills.bundled.is_none()
                        && skills.duplicates.is_none()
                }),
                "{skills}: {:?}",
                plan.agent_config.skills
            );
        }
    }

    #[test]
    fn structured_skills_require_the_adapter_to_accept_skills() {
        let mut adapter = hermes_with_skills(Some(full_skills_support()));
        adapter
            .descriptor
            .config
            .accepts
            .retain(|field| *field != AdapterConfigField::Skills);
        let config = config_with_skills(serde_json::json!({
            "directories": [{"skill": "/a"}],
            "bundled": {},
            "duplicates": "reject"
        }));
        let issues = adapter_config_compatibility_issues(&config, Some(&adapter.descriptor));
        assert_eq!(
            issues
                .iter()
                .map(|issue| issue.field.as_str())
                .collect::<Vec<_>>(),
            vec!["skills.directories", "skills.bundled", "skills.duplicates"]
        );
        assert!(
            issues
                .iter()
                .all(|issue| issue.reason.contains("does not declare `skills` support"))
        );
        let (field, _) =
            compatibility_field(plan_with(config, adapter, true).expect_err("must fail"));
        assert_eq!(field, "skills.directories");
    }

    #[test]
    fn paths_only_skills_plan_is_unchanged_by_structured_support() {
        let without_block = plan_with(
            typed_config("nvidia.fabric.hermes"),
            hermes_with_skills(None),
            true,
        )
        .expect("paths-only plan");
        let with_block = plan_with(
            typed_config("nvidia.fabric.hermes"),
            hermes_with_skills(Some(full_skills_support())),
            true,
        )
        .expect("paths-only plan with structured support");

        let expected_capability_plan = serde_json::json!({
            "tools": {},
            "tools_configured": false,
            "skill_paths": ["/tmp/fabric-skills/skills/review"],
            "native": {
                "tools_configured": false,
                "skill_paths": ["/tmp/fabric-skills/skills/review"]
            },
            "managed": {"tools_configured": false},
            "unsupported": {"tools_configured": false},
            "routes": [{
                "kind": "skills",
                "name": "skills",
                "target": "harness_native",
                "reason": "selected adapter accepts NeMo Fabric skills config"
            }]
        });
        for plan in [&without_block, &with_block] {
            assert_eq!(
                serde_json::to_value(&plan.capability_plan).expect("capability plan JSON"),
                expected_capability_plan
            );
            assert_eq!(
                serde_json::to_value(&plan.agent_config.skills).expect("agent skills JSON"),
                serde_json::json!({"paths": ["/tmp/fabric-skills/skills/review"]})
            );
            assert_eq!(
                serde_json::to_value(&plan.config.skills).expect("config skills JSON"),
                serde_json::json!({"paths": ["skills/review"]})
            );
        }
        assert_eq!(without_block.agent_config, with_block.agent_config);
        assert_eq!(without_block.capability_plan, with_block.capability_plan);

        // Unsupported paths keep the existing route and field.
        let mut adapter = hermes_with_skills(None);
        adapter
            .descriptor
            .config
            .accepts
            .retain(|field| *field != AdapterConfigField::Skills);
        let (field, reason) = compatibility_field(
            plan_with(typed_config("nvidia.fabric.hermes"), adapter, true)
                .expect_err("paths need skills support"),
        );
        assert_eq!(field, "skills");
        assert!(reason.contains("does not declare native skills support"));
    }

    fn descriptor_with_skills(skills: Value) -> Value {
        let path = repository_root().join("adapters/python/hermes/hermes.fabric-adapter.json");
        let mut descriptor: Value =
            serde_json::from_str(&std::fs::read_to_string(path).expect("descriptor JSON"))
                .expect("descriptor value");
        descriptor["skills"] = skills;
        descriptor
    }

    #[test]
    fn descriptor_skills_block_parses_and_round_trips() {
        let skills = serde_json::json!({
            "directory_loading": {
                "supported_entries": ["folder", "skill"],
                "skill_file": "SKILL.md",
                "discovery": {
                    "traversal": "immediate_children",
                    "nested_skills": "stop_at_skill",
                    "depth_limit": {"kind": "fixed", "levels": 1}
                },
                "parsing": {
                    "required_frontmatter_fields": ["description"],
                    "name_fallback": "none",
                    "frontmatter_errors": "reject"
                }
            },
            "bundled": {
                "default": "none",
                "supports_enable": true,
                "supports_disable": false,
                "supports_include": false,
                "supports_exclude": false
            },
            "duplicates": {
                "supported_policies": ["reject"],
                "native": "the later root wins",
                "name_source": "frontmatter",
                "x_note": "additive"
            }
        });
        let descriptor: AdapterDescriptor =
            serde_json::from_value(descriptor_with_skills(skills.clone())).expect("descriptor");
        let support = descriptor.skills.as_ref().expect("skills block");
        let loading = support
            .directory_loading
            .as_ref()
            .expect("directory loading");
        assert_eq!(
            loading.supported_entries,
            vec![SkillDirectoryKind::Folder, SkillDirectoryKind::Skill]
        );
        assert_eq!(
            loading.discovery.depth_limit,
            SkillDepthLimit::Fixed { levels: 1 }
        );
        assert_eq!(loading.parsing.name_fallback, SkillNameFallback::None);
        let duplicates = support.duplicates.as_ref().expect("duplicates");
        assert_eq!(duplicates.name_source, Some(SkillNameSource::Frontmatter));
        assert_eq!(duplicates.extensions["x_note"], "additive");
        assert!(!descriptor.extensions.contains_key("skills"));
        assert_eq!(
            serde_json::to_value(&descriptor).expect("descriptor JSON")["skills"],
            skills
        );

        for depth_limit in [
            serde_json::json!({"kind": "no_fixed_limit"}),
            serde_json::json!({"kind": "adapter_defined"}),
        ] {
            let mut value = skills.clone();
            value["directory_loading"]["discovery"]["depth_limit"] = depth_limit.clone();
            let descriptor: AdapterDescriptor =
                serde_json::from_value(descriptor_with_skills(value)).expect("depth limit");
            assert_eq!(
                serde_json::to_value(descriptor.skills).expect("skills JSON")["directory_loading"]
                    ["discovery"]["depth_limit"],
                depth_limit
            );
        }

        let only_bundled: AdapterDescriptor = serde_json::from_value(descriptor_with_skills(
            serde_json::json!({"bundled": skills["bundled"].clone()}),
        ))
        .expect("each sub-block is optional");
        assert!(only_bundled.skills.as_ref().is_some_and(
            |skills| skills.directory_loading.is_none() && skills.duplicates.is_none()
        ));
    }

    #[test]
    fn descriptor_skills_block_rejects_invalid_capabilities() {
        let valid = serde_json::to_value(full_skills_support()).expect("support JSON");
        let edit = |pointer: &str, replacement: Option<Value>| {
            let mut value = valid.clone();
            let (parent, key) = pointer.rsplit_once('/').expect("pointer has a parent");
            let parent = value
                .pointer_mut(parent)
                .and_then(Value::as_object_mut)
                .expect("parent object");
            match replacement {
                Some(replacement) => {
                    parent.insert(key.to_string(), replacement);
                }
                None => {
                    parent.remove(key);
                }
            }
            value
        };
        for (skills, expected) in [
            (
                edit(
                    "/directory_loading/supported_entries",
                    Some(serde_json::json!([])),
                ),
                "supported_entries must contain at least one entry kind",
            ),
            (
                edit(
                    "/directory_loading/supported_entries",
                    Some(serde_json::json!(["skill", "skill"])),
                ),
                "supported_entries must not contain duplicate entry kinds",
            ),
            (
                edit(
                    "/directory_loading/supported_entries",
                    Some(serde_json::json!(["file"])),
                ),
                "unknown variant `file`",
            ),
            (
                edit("/directory_loading/supported_entries", None),
                "missing field `supported_entries`",
            ),
            (
                edit("/directory_loading/skill_file", None),
                "missing field `skill_file`",
            ),
            (
                edit(
                    "/directory_loading/skill_file",
                    Some(serde_json::json!("skill.md")),
                ),
                "skill_file must be `SKILL.md`, found `skill.md`",
            ),
            (
                edit("/directory_loading/discovery", None),
                "missing field `discovery`",
            ),
            (
                edit("/directory_loading/parsing", None),
                "missing field `parsing`",
            ),
            (
                edit("/directory_loading/discovery/depth_limit", None),
                "missing field `depth_limit`",
            ),
            (
                edit("/directory_loading/discovery/traversal", None),
                "missing field `traversal`",
            ),
            (
                edit("/directory_loading/discovery/nested_skills", None),
                "missing field `nested_skills`",
            ),
            (
                edit(
                    "/directory_loading/discovery/depth_limit",
                    Some(serde_json::json!({"kind": "fixed", "levels": 0})),
                ),
                "depth_limit.levels must be at least 1",
            ),
            (
                edit(
                    "/directory_loading/discovery/depth_limit",
                    Some(serde_json::json!({"kind": "fixed"})),
                ),
                "missing field `levels`",
            ),
            (
                edit(
                    "/directory_loading/discovery/depth_limit",
                    Some(serde_json::json!({"kind": "unlimited"})),
                ),
                "unknown variant `unlimited`",
            ),
            (
                edit(
                    "/directory_loading/discovery/depth_limit",
                    Some(serde_json::json!({"kind": "no_fixed_limit", "levels": 2})),
                ),
                "unknown field `levels`",
            ),
            (
                edit(
                    "/directory_loading/discovery/depth_limit",
                    Some(serde_json::json!("no_fixed_limit")),
                ),
                "depth_limit must be an object with a `kind`",
            ),
            (
                edit(
                    "/directory_loading/parsing/required_frontmatter_fields",
                    None,
                ),
                "missing field `required_frontmatter_fields`",
            ),
            (
                edit(
                    "/directory_loading/parsing/required_frontmatter_fields",
                    Some(serde_json::json!(["description", "description"])),
                ),
                "required_frontmatter_fields must not contain duplicates",
            ),
            (
                edit(
                    "/directory_loading/parsing/required_frontmatter_fields",
                    Some(serde_json::json!([" "])),
                ),
                "required_frontmatter_fields entries must be non-empty strings",
            ),
            (
                edit("/directory_loading/parsing/name_fallback", None),
                "missing field `name_fallback`",
            ),
            (
                edit("/directory_loading/parsing/frontmatter_errors", None),
                "missing field `frontmatter_errors`",
            ),
            (edit("/bundled/default", None), "missing field `default`"),
            (
                edit("/bundled/supports_include", None),
                "missing field `supports_include`",
            ),
            (
                edit("/bundled/default", Some(serde_json::json!("on"))),
                "unknown variant `on`",
            ),
            (
                edit("/duplicates/supported_policies", None),
                "missing field `supported_policies`",
            ),
            (
                edit(
                    "/duplicates/supported_policies",
                    Some(serde_json::json!([])),
                ),
                "supported_policies must contain at least one policy",
            ),
            (
                edit(
                    "/duplicates/supported_policies",
                    Some(serde_json::json!(["reject", "reject"])),
                ),
                "supported_policies must not contain duplicate policies",
            ),
            (
                edit(
                    "/duplicates/supported_policies",
                    Some(serde_json::json!(["newest_wins"])),
                ),
                "unknown variant `newest_wins`",
            ),
            (
                edit("/duplicates/name_source", Some(serde_json::json!("path"))),
                "unknown variant `path`",
            ),
        ] {
            let Err(error) =
                serde_json::from_value::<AdapterDescriptor>(descriptor_with_skills(skills.clone()))
            else {
                panic!("invalid skills block must fail: {expected}");
            };
            assert!(error.to_string().contains(expected), "{expected}: {error}");
        }

        // Invalid blocks surface as descriptor load failures.
        let path = std::env::temp_dir().join(format!(
            "fabric-skills-{}-{}.fabric-adapter.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("time")
                .as_nanos()
        ));
        std::fs::write(
            &path,
            serde_json::to_vec(&descriptor_with_skills(edit(
                "/directory_loading/discovery/depth_limit",
                None,
            )))
            .expect("descriptor JSON"),
        )
        .expect("write descriptor");
        let result = load_adapter_descriptor(&path);
        std::fs::remove_file(&path).expect("remove descriptor");
        let error = result.expect_err("invalid descriptor must not load");
        assert!(
            error.to_string().contains("missing field `depth_limit`"),
            "{error}"
        );
    }
}
