// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Configuration projected southbound to an adapter target.

use std::collections::BTreeMap;
use std::path::PathBuf;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::{
    AdapterConfigField, AdapterDescriptor, BundledSkills, CapabilityPlan, FabricConfig,
    InstructionMode, McpAuthenticationConfig, ResolvedAdapterTargetDescriptor, SkillDirectory,
    SkillDuplicatePolicy, deserialize_agent_skill_directories, legacy_model_sampling_extensions,
};
use crate::error::{FabricError, Result};

/// Configuration projected southbound to one adapter target.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentConfig {
    /// Adapter-owned target settings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harness: Option<AgentHarnessConfig>,
    /// Named model roles applied by the adapter target.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub models: BTreeMap<String, AgentModelConfig>,
    /// Normalized instructions applied by the adapter target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<AgentInstructionsConfig>,
    /// Adapter-applied runtime behavior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime: Option<AgentRuntimeConfig>,
    /// Skills made available to the adapter target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skills: Option<AgentSkillConfig>,
    /// MCP servers routed to the adapter target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mcp: Option<AgentMcpConfig>,
    /// Named tool definitions and effective tool policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<AgentToolsConfig>,
    /// Custom agent or workflow selection and construction settings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workflow: Option<AgentWorkflowConfig>,
    /// Adapter-owned fields validated against the selected adapter descriptor.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extensions: BTreeMap<String, Value>,
}

/// Adapter-owned target settings projected from `FabricConfig.harness`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentHarnessConfig {
    /// Target-specific settings validated by the selected adapter descriptor.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub settings: serde_json::Map<String, Value>,
    /// Adapter-owned harness fields.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extensions: BTreeMap<String, Value>,
}

/// Configuration for one named model role projected to an adapter target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentModelConfig {
    /// Model provider identifier.
    #[schemars(length(min = 1), regex(pattern = r"\S"))]
    pub provider: String,
    /// Provider model identifier.
    #[schemars(length(min = 1), regex(pattern = r"\S"))]
    pub model: String,
    /// Environment variable containing the provider credential.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    /// Optional model temperature.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// Optional nucleus sampling probability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0))]
    pub top_p: Option<f64>,
    /// Optional maximum number of response tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1, max = u64::MAX))]
    pub max_tokens: Option<u64>,
    /// Optional provider API base URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    /// Provider-specific model settings.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub settings: serde_json::Map<String, Value>,
    /// Adapter-owned model fields.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extensions: BTreeMap<String, Value>,
}

/// One normalized instruction value projected to an adapter target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentInstructionConfig {
    /// Instruction text.
    #[schemars(length(min = 1), regex(pattern = r"\S"))]
    pub content: String,
    /// How the instruction is applied.
    #[serde(default)]
    pub mode: InstructionMode,
    /// Adapter-owned instruction fields.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extensions: BTreeMap<String, Value>,
}

/// Normalized instructions projected to an adapter target.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentInstructionsConfig {
    /// System instructions for the selected adapter target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<AgentInstructionConfig>,
    /// Adapter-owned instruction categories.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extensions: BTreeMap<String, Value>,
}

/// Runtime behavior applied by an adapter target.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentRuntimeConfig {
    /// Maximum number of agent turns allowed for one invocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1, max = u32::MAX))]
    pub max_turns: Option<u32>,
    /// Adapter-owned runtime fields.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extensions: BTreeMap<String, Value>,
}

/// Skills made available to an adapter target.
///
/// A non-null `directories` requires an empty `paths`, and a non-null
/// `duplicates` requires a non-null `directories`; `null` reads as omitted.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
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
pub struct AgentSkillConfig {
    /// Skill paths resolved for the task environment.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paths: Vec<PathBuf>,
    /// Structured skill entries with paths resolved by NeMo Fabric. Sent only
    /// to adapters that declare `skills.directory_loading`; an empty list
    /// loads no external skills.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_agent_skill_directories"
    )]
    pub directories: Option<Vec<SkillDirectory>>,
    /// Bundled-skill selection. Sent only to adapters that declare the
    /// requested `skills.bundled` operation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundled: Option<BundledSkills>,
    /// Duplicate-name policy between `directories` entries. Sent only to
    /// adapters that declare the policy in `skills.duplicates`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duplicates: Option<SkillDuplicatePolicy>,
    /// Adapter-owned skill fields.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extensions: BTreeMap<String, Value>,
}

/// Named MCP servers routed to an adapter target.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentMcpConfig {
    /// MCP servers keyed by normalized server name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub servers: BTreeMap<String, AgentMcpServerConfig>,
    /// Adapter-owned MCP fields.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extensions: BTreeMap<String, Value>,
}

/// One MCP server routed to an adapter target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentMcpServerConfig {
    /// MCP transport identifier.
    #[schemars(length(min = 1), regex(pattern = r"\S"))]
    pub transport: String,
    /// MCP server URL for network transports or executable for stdio.
    #[schemars(length(min = 1), regex(pattern = r"\S"))]
    pub url: String,
    /// Command-line arguments passed to an MCP stdio process.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    /// Environment variables passed to an MCP stdio process.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    /// Authentication used by an HTTP MCP server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authentication: Option<McpAuthenticationConfig>,
    /// HTTP headers passed to an MCP server.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub custom_headers: BTreeMap<String, String>,
    /// MCP tool names to expose. `None` exposes every discovered tool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_tools: Option<Vec<String>>,
    /// MCP tool names blocked after applying the optional allowlist.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocked_tools: Vec<String>,
    /// Adapter-owned MCP server fields.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extensions: BTreeMap<String, Value>,
}

/// One named tool or tool-group definition resolved by an adapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentToolDefinition {
    /// Resolution semantics declared by the selected adapter descriptor.
    #[schemars(length(min = 1), regex(pattern = r"\S"))]
    pub kind: String,
    /// Executable or factory reference interpreted under `kind`.
    #[schemars(length(min = 1), regex(pattern = r"\S"))]
    pub r#ref: String,
    /// Definition-specific construction settings.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub settings: serde_json::Map<String, Value>,
    /// Adapter-owned tool-definition fields.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extensions: BTreeMap<String, Value>,
}

/// Named tool definitions and effective adapter-target tool policy.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentToolsConfig {
    /// Tool and tool-group definitions keyed by normalized name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub definitions: BTreeMap<String, AgentToolDefinition>,
    /// Named tools to expose. `None` preserves the adapter-target default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<Vec<String>>,
    /// Named tools to block.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocked: Vec<String>,
    /// Compiled trusted guard; host policy paths never cross this boundary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guard: Option<crate::tool_guard::AgentToolGuardConfig>,
    /// Adapter-owned tool fields.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extensions: BTreeMap<String, Value>,
}

/// Adapter-declared resolution semantics for one custom agent or workflow.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentWorkflowEntrypointConfig {
    /// Resolution semantics declared by the selected adapter descriptor.
    #[schemars(length(min = 1), regex(pattern = r"\S"))]
    pub kind: String,
    /// Executable or factory reference interpreted under `kind`.
    #[schemars(length(min = 1), regex(pattern = r"\S"))]
    pub r#ref: String,
    /// Adapter-owned entry-point fields.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extensions: BTreeMap<String, Value>,
}

/// Custom agent or workflow selection and construction settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentWorkflowConfig {
    /// Entry point resolved by the selected adapter.
    pub entrypoint: AgentWorkflowEntrypointConfig,
    /// Agent-specific construction settings.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub settings: serde_json::Map<String, Value>,
    /// Adapter-owned workflow fields.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extensions: BTreeMap<String, Value>,
}

/// Validate a projected adapter configuration before runtime handoff.
pub(crate) fn validate_agent_config(config: &AgentConfig) -> Result<()> {
    for (role, model) in &config.models {
        require_non_blank(
            format!("agent_config.models.{role}.provider"),
            &model.provider,
        )?;
        require_non_blank(format!("agent_config.models.{role}.model"), &model.model)?;
    }
    if let Some(system) = config
        .instructions
        .as_ref()
        .and_then(|instructions| instructions.system.as_ref())
    {
        require_non_blank("agent_config.instructions.system.content", &system.content)?;
    }
    if config
        .runtime
        .as_ref()
        .is_some_and(|runtime| runtime.max_turns == Some(0))
    {
        return invalid_agent_config(
            "agent_config.runtime.max_turns",
            "must be greater than zero",
        );
    }
    if let Some(mcp) = &config.mcp {
        for (name, server) in &mcp.servers {
            require_non_blank(
                format!("agent_config.mcp.servers.{name}.transport"),
                &server.transport,
            )?;
            require_non_blank(format!("agent_config.mcp.servers.{name}.url"), &server.url)?;
        }
    }
    if let Some(tools) = &config.tools {
        for (name, definition) in &tools.definitions {
            require_non_blank(
                format!("agent_config.tools.definitions.{name}.kind"),
                &definition.kind,
            )?;
            require_non_blank(
                format!("agent_config.tools.definitions.{name}.ref"),
                &definition.r#ref,
            )?;
        }
    }
    if let Some(workflow) = &config.workflow {
        require_non_blank(
            "agent_config.workflow.entrypoint.kind",
            &workflow.entrypoint.kind,
        )?;
        require_non_blank(
            "agent_config.workflow.entrypoint.ref",
            &workflow.entrypoint.r#ref,
        )?;
    }
    Ok(())
}

fn require_non_blank(field: impl Into<String>, value: &str) -> Result<()> {
    if value.trim().is_empty() {
        return invalid_agent_config(field, "must contain a non-whitespace character");
    }
    Ok(())
}

fn invalid_agent_config<T>(field: impl Into<String>, reason: impl Into<String>) -> Result<T> {
    Err(FabricError::InvalidConfig {
        field: field.into(),
        reason: reason.into(),
    })
}

/// Project a resolved northbound config into the selected adapter target contract.
pub(crate) fn project_agent_config(
    config: &FabricConfig,
    capability_plan: &CapabilityPlan,
    descriptor: Option<&AdapterDescriptor>,
    target: Option<&ResolvedAdapterTargetDescriptor>,
) -> AgentConfig {
    let accepts = |field: AdapterConfigField| {
        descriptor.is_some_and(|descriptor| descriptor.config.accepts.contains(&field))
    };

    let models = if accepts(AdapterConfigField::Models) {
        config
            .models
            .iter()
            .map(|(name, model)| {
                let legacy_extensions = descriptor
                    .map(|descriptor| legacy_model_sampling_extensions(model, descriptor))
                    .unwrap_or_default();
                let mut extensions = model.extensions.clone();
                extensions.extend(legacy_extensions.clone());
                (
                    name.clone(),
                    AgentModelConfig {
                        provider: model.provider.clone(),
                        model: model.model.clone(),
                        api_key_env: model.api_key_env.clone(),
                        temperature: model.temperature,
                        top_p: (!legacy_extensions.contains_key("top_p"))
                            .then_some(model.top_p)
                            .flatten(),
                        max_tokens: (!legacy_extensions.contains_key("max_tokens"))
                            .then_some(model.max_tokens)
                            .flatten(),
                        base_url: model.base_url.clone(),
                        settings: model.settings.clone(),
                        extensions,
                    },
                )
            })
            .collect()
    } else {
        BTreeMap::new()
    };

    let instructions = config.instructions.as_ref().and_then(|instructions| {
        let system = instructions.system.as_ref().and_then(|system| {
            accepts(AdapterConfigField::SystemInstructions).then(|| AgentInstructionConfig {
                content: system.content.clone(),
                mode: system.mode,
                extensions: system.extensions.clone(),
            })
        });
        (system.is_some() || !instructions.extensions.is_empty()).then(|| AgentInstructionsConfig {
            system,
            extensions: instructions.extensions.clone(),
        })
    });

    let max_turns = accepts(AdapterConfigField::MaxTurns)
        .then_some(config.runtime.max_turns)
        .flatten();
    let runtime = (max_turns.is_some() || !config.runtime.extensions.is_empty()).then(|| {
        AgentRuntimeConfig {
            max_turns,
            extensions: config.runtime.extensions.clone(),
        }
    });

    let skills = config.skills.as_ref().and_then(|skills| {
        let native = &capability_plan.native;
        // The contract requires `directories` with `duplicates`, so the policy
        // is sent only alongside the entries it governs.
        let duplicates = native
            .skill_directories
            .as_ref()
            .and(native.skill_duplicates);
        (!native.skill_paths.is_empty()
            || native.skill_directories.is_some()
            || native.bundled_skills.is_some()
            || !skills.extensions.is_empty())
        .then(|| AgentSkillConfig {
            paths: native.skill_paths.clone(),
            directories: native.skill_directories.clone(),
            bundled: native.bundled_skills.clone(),
            duplicates,
            extensions: skills.extensions.clone(),
        })
    });

    let mcp = config.mcp.as_ref().and_then(|mcp| {
        let servers = capability_plan
            .native
            .mcp_servers
            .iter()
            .map(|(name, server)| {
                (
                    name.clone(),
                    AgentMcpServerConfig {
                        transport: server.transport.as_str().to_string(),
                        url: server.url.clone(),
                        args: server.args.clone(),
                        env: server.env.clone(),
                        authentication: server.authentication.clone(),
                        custom_headers: server.custom_headers.clone(),
                        allowed_tools: server.allowed_tools.clone(),
                        blocked_tools: server.blocked_tools.clone(),
                        extensions: server.extensions.clone(),
                    },
                )
            })
            .collect::<BTreeMap<_, _>>();
        (!servers.is_empty() || !mcp.extensions.is_empty()).then(|| AgentMcpConfig {
            servers,
            extensions: mcp.extensions.clone(),
        })
    });

    let tools = config.tools.as_ref().and_then(|tools| {
        let definitions = if accepts(AdapterConfigField::ToolDefinitions) {
            tools
                .definitions
                .iter()
                .map(|(name, definition)| {
                    (
                        name.clone(),
                        AgentToolDefinition {
                            kind: definition.kind.clone(),
                            r#ref: definition.r#ref.clone(),
                            settings: definition.settings.clone(),
                            extensions: definition.extensions.clone(),
                        },
                    )
                })
                .collect()
        } else {
            BTreeMap::new()
        };
        let enabled = accepts(AdapterConfigField::EnabledTools)
            .then(|| tools.enabled.clone())
            .flatten();
        let blocked = if accepts(AdapterConfigField::BlockedTools) {
            tools.blocked.clone()
        } else {
            Vec::new()
        };
        (enabled.is_some()
            || tools.guard.is_some()
            || !blocked.is_empty()
            || !definitions.is_empty()
            || !tools.extensions.is_empty())
        .then(|| AgentToolsConfig {
            definitions,
            enabled,
            blocked,
            guard: None,
            extensions: tools.extensions.clone(),
        })
    });

    let workflow = config
        .workflow
        .as_ref()
        .zip(target)
        .map(|(workflow, target)| {
            let entrypoint = &target.descriptor.target.workflow().entrypoint;
            AgentWorkflowConfig {
                entrypoint: AgentWorkflowEntrypointConfig {
                    kind: entrypoint.kind.clone(),
                    r#ref: entrypoint.r#ref.clone(),
                    extensions: entrypoint.extensions.clone(),
                },
                settings: workflow.settings.clone(),
                extensions: workflow.extensions.clone(),
            }
        });

    let harness = config.harness.as_ref().and_then(|harness| {
        (!harness.settings.is_empty() || !harness.extensions.is_empty()).then(|| {
            AgentHarnessConfig {
                settings: harness.settings.clone(),
                extensions: harness.extensions.clone(),
            }
        })
    });

    AgentConfig {
        harness,
        models,
        instructions,
        runtime,
        skills,
        mcp,
        tools,
        workflow,
        extensions: config.extensions.clone(),
    }
}
