// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// This file is generated from the canonical NeMo Fabric JSON Schemas.
// Do not edit it directly; run `npm run generate` instead.

import type { JsonObject } from "../json.js";

/**
 * MCP server authentication configuration.
 */
export type McpAuthenticationConfig =
  | {
      /**
       * Maximum time to wait for interactive authorization.
       */
      authorization_timeout_seconds?: number;
      /**
       * Pre-registered OAuth client identifier. Omit to allow dynamic registration.
       */
      client_id?: string | null;
      /**
       * Client name advertised during dynamic registration.
       */
      client_name?: string | null;
      /**
       * Environment variable containing the OAuth client secret.
       */
      client_secret_env?: string | null;
      /**
       * Whether the client may register dynamically when `client_id` is omitted.
       */
      enable_dynamic_registration?: boolean;
      /**
       * OAuth callback URI for clients that require a pre-registered redirect URI.
       */
      redirect_uri?: string | null;
      /**
       * OAuth scopes requested by the MCP client.
       */
      scopes?: string[];
      /**
       * Client authentication method used at the token endpoint.
       */
      token_endpoint_auth_method?: OAuthTokenEndpointAuthMethod | null;
      type: "oauth2";
    }
  | {
      /**
       * OAuth client identifier.
       */
      client_id: string;
      /**
       * Environment variable containing the OAuth client secret.
       */
      client_secret_env: string;
      /**
       * OAuth scopes requested by the MCP client.
       */
      scopes?: string[];
      /**
       * Refresh the cached token this many seconds before expiry.
       */
      token_cache_buffer_seconds?: number;
      /**
       * Client authentication method used at the token endpoint.
       */
      token_endpoint_auth_method?: OAuthTokenEndpointAuthMethod | null;
      /**
       * OAuth token endpoint.
       */
      token_url: string;
      type: "service_account";
    };
/**
 * OAuth client authentication method used at the token endpoint.
 */
export type OAuthTokenEndpointAuthMethod = "none" | "client_secret_post" | "client_secret_basic";
/**
 * One structured external-skill entry: exactly one of `{"skill": path}` or
 * `{"folder": path}`. The other key may be present only as `null`, which
 * reads as absent.
 */
export type SkillDirectory =
  | {
      folder?: null;
      skill: string;
    }
  | {
      folder: string;
      skill?: null;
    };
/**
 * How two `skills.directories` entries that provide the same skill name resolve.
 */
export type SkillDuplicatePolicy = "reject" | "last_wins" | "first_wins";
/**
 * Disposition of one proposed action.
 */
export type GuardVerdict = "allow" | "block" | "trip";

/**
 * Configuration projected southbound to one adapter target.
 */
export interface AgentConfig {
  /**
   * Adapter-owned fields validated against the selected adapter descriptor.
   */
  extensions?: JsonObject;
  /**
   * Adapter-owned target settings.
   */
  harness?: AgentHarnessConfig | null;
  /**
   * Normalized instructions applied by the adapter target.
   */
  instructions?: AgentInstructionsConfig | null;
  /**
   * MCP servers routed to the adapter target.
   */
  mcp?: AgentMcpConfig | null;
  /**
   * Named model roles applied by the adapter target.
   */
  models?: {
    [k: string]: AgentModelConfig;
  };
  /**
   * Adapter-applied runtime behavior.
   */
  runtime?: AgentRuntimeConfig | null;
  /**
   * Skills made available to the adapter target.
   */
  skills?: AgentSkillConfig | null;
  /**
   * Named tool definitions and effective tool policy.
   */
  tools?: AgentToolsConfig | null;
  /**
   * Custom agent or workflow selection and construction settings.
   */
  workflow?: AgentWorkflowConfig | null;
}
/**
 * Adapter-owned target settings projected from `FabricConfig.harness`.
 */
export interface AgentHarnessConfig {
  /**
   * Adapter-owned harness fields.
   */
  extensions?: JsonObject;
  /**
   * Target-specific settings validated by the selected adapter descriptor.
   */
  settings?: JsonObject;
}
/**
 * Normalized instructions projected to an adapter target.
 */
export interface AgentInstructionsConfig {
  /**
   * Adapter-owned instruction categories.
   */
  extensions?: JsonObject;
  /**
   * System instructions for the selected adapter target.
   */
  system?: AgentInstructionConfig | null;
}
/**
 * One normalized instruction value projected to an adapter target.
 */
export interface AgentInstructionConfig {
  /**
   * Instruction text.
   */
  content: string;
  /**
   * Adapter-owned instruction fields.
   */
  extensions?: JsonObject;
  /**
   * How the instruction is applied.
   */
  mode?: "replace" | "append";
}
/**
 * Named MCP servers routed to an adapter target.
 */
export interface AgentMcpConfig {
  /**
   * Adapter-owned MCP fields.
   */
  extensions?: JsonObject;
  /**
   * MCP servers keyed by normalized server name.
   */
  servers?: {
    [k: string]: AgentMcpServerConfig;
  };
}
/**
 * One MCP server routed to an adapter target.
 */
export interface AgentMcpServerConfig {
  /**
   * MCP tool names to expose. `None` exposes every discovered tool.
   */
  allowed_tools?: string[] | null;
  /**
   * Command-line arguments passed to an MCP stdio process.
   */
  args?: string[];
  /**
   * Authentication used by an HTTP MCP server.
   */
  authentication?: McpAuthenticationConfig | null;
  /**
   * MCP tool names blocked after applying the optional allowlist.
   */
  blocked_tools?: string[];
  /**
   * HTTP headers passed to an MCP server.
   */
  custom_headers?: {
    [k: string]: string;
  };
  /**
   * Environment variables passed to an MCP stdio process.
   */
  env?: {
    [k: string]: string;
  };
  /**
   * Adapter-owned MCP server fields.
   */
  extensions?: JsonObject;
  /**
   * MCP transport identifier.
   */
  transport: string;
  /**
   * MCP server URL for network transports or executable for stdio.
   */
  url: string;
}
/**
 * Configuration for one named model role projected to an adapter target.
 */
export interface AgentModelConfig {
  /**
   * Environment variable containing the provider credential.
   */
  api_key_env?: string | null;
  /**
   * Optional provider API base URL.
   */
  base_url?: string | null;
  /**
   * Adapter-owned model fields.
   */
  extensions?: JsonObject;
  /**
   * Optional maximum number of response tokens.
   */
  max_tokens?: number | null;
  /**
   * Provider model identifier.
   */
  model: string;
  /**
   * Model provider identifier.
   */
  provider: string;
  /**
   * Provider-specific model settings.
   */
  settings?: JsonObject;
  /**
   * Optional model temperature.
   */
  temperature?: number | null;
  /**
   * Optional nucleus sampling probability.
   */
  top_p?: number | null;
}
/**
 * Runtime behavior applied by an adapter target.
 */
export interface AgentRuntimeConfig {
  /**
   * Adapter-owned runtime fields.
   */
  extensions?: JsonObject;
  /**
   * Maximum number of agent turns allowed for one invocation.
   */
  max_turns?: number | null;
}
/**
 * Skills made available to an adapter target.
 *
 * A non-null `directories` requires an empty `paths`, and a non-null
 * `duplicates` requires a non-null `directories`; `null` reads as omitted.
 */
export interface AgentSkillConfig {
  /**
   * Bundled-skill selection. Sent only to adapters that declare the
   * requested `skills.bundled` operation.
   */
  bundled?: BundledSkills | null;
  /**
   * Structured skill entries with paths resolved by NeMo Fabric. Sent only
   * to adapters that declare `skills.directory_loading`; an empty list
   * loads no external skills.
   */
  directories?: SkillDirectory[] | null;
  /**
   * Duplicate-name policy between `directories` entries. Sent only to
   * adapters that declare the policy in `skills.duplicates`.
   */
  duplicates?: SkillDuplicatePolicy | null;
  /**
   * Adapter-owned skill fields.
   */
  extensions?: JsonObject;
  /**
   * Skill paths resolved for the task environment.
   */
  paths?: string[];
}
/**
 * Bundled-skill selection.
 *
 * `include` and `exclude` are mutually exclusive, and neither may be combined
 * with `enabled: false`; a `null` list reads as omitted. An empty `include`
 * selects no bundled skills; an empty `exclude` selects all of them.
 */
export interface BundledSkills {
  /**
   * Whether bundled skills load at all.
   */
  enabled?: boolean;
  /**
   * Load every bundled skill except these. `None` and `[]` differ.
   */
  exclude?: string[] | null;
  /**
   * Load only these bundled skills. `None` and `[]` differ.
   */
  include?: string[] | null;
}
/**
 * Named tool definitions and effective adapter-target tool policy.
 */
export interface AgentToolsConfig {
  /**
   * Named tools to block.
   */
  blocked?: string[];
  /**
   * Tool and tool-group definitions keyed by normalized name.
   */
  definitions?: {
    [k: string]: AgentToolDefinition;
  };
  /**
   * Named tools to expose. `None` preserves the adapter-target default.
   */
  enabled?: string[] | null;
  /**
   * Adapter-owned tool fields.
   */
  extensions?: JsonObject;
  /**
   * Compiled trusted guard; host policy paths never cross this boundary.
   */
  guard?: AgentToolGuardConfig | null;
}
/**
 * One named tool or tool-group definition resolved by an adapter.
 */
export interface AgentToolDefinition {
  /**
   * Adapter-owned tool-definition fields.
   */
  extensions?: JsonObject;
  /**
   * Resolution semantics declared by the selected adapter descriptor.
   */
  kind: string;
  /**
   * Executable or factory reference interpreted under `kind`.
   */
  ref: string;
  /**
   * Definition-specific construction settings.
   */
  settings?: JsonObject;
}
/**
 * Compiled guard configuration forwarded to the adapter without a host file path.
 */
export interface AgentToolGuardConfig {
  /**
   * Caller-owned task context, separate from action arguments.
   */
  context: JsonObject;
  /**
   * Guard protocol version negotiated with the adapter.
   */
  contract_version: string;
  /**
   * Auxiliary model role from the projected models map.
   */
  model: string;
  /**
   * Error disposition, distinct from a valid policy assessment.
   */
  on_error: "allow" | "block" | "trip";
  policy: GuardPolicy;
  /**
   * SHA-256 of the canonical JSON policy.
   */
  policy_digest: string;
  /**
   * Assessment API.
   */
  protocol: "systemone";
  /**
   * Required enforcement boundary.
   */
  required_coverage: "all_exposed_tools";
  /**
   * Assessment deadline in seconds.
   */
  timeout_seconds: number;
  /**
   * Admitted verdicts.
   */
  verdicts: GuardVerdict[];
}
/**
 * Validated trusted policy.
 */
export interface GuardPolicy {
  /**
   * Fallback when no rule matches.
   */
  default: "allow" | "block" | "trip";
  /**
   * Named boolean questions; keys are stable policy identifiers.
   */
  questions: {
    [k: string]: GuardQuestion;
  };
  /**
   * Ordered rules, first match wins after complete answer validation.
   */
  rules: GuardRule[];
  /**
   * Must match the supported policy document version.
   */
  schema_version: string;
}
/**
 * Trusted assessment question, evaluated against action data.
 */
export interface GuardQuestion {
  /**
   * Policy instructions; never sourced from tool arguments.
   */
  instructions: string;
  /**
   * Boolean classification question.
   */
  type: "bool";
}
/**
 * First matching rule selects the verdict.
 */
export interface GuardRule {
  /**
   * Probability of true required for this rule.
   */
  min_probability: number;
  /**
   * Name of a boolean question in this policy.
   */
  question: string;
  /**
   * Rule disposition.
   */
  verdict: "allow" | "block" | "trip";
}
/**
 * Custom agent or workflow selection and construction settings.
 */
export interface AgentWorkflowConfig {
  entrypoint: AgentWorkflowEntrypointConfig;
  /**
   * Adapter-owned workflow fields.
   */
  extensions?: JsonObject;
  /**
   * Agent-specific construction settings.
   */
  settings?: JsonObject;
}
/**
 * Entry point resolved by the selected adapter.
 */
export interface AgentWorkflowEntrypointConfig {
  /**
   * Adapter-owned entry-point fields.
   */
  extensions?: JsonObject;
  /**
   * Resolution semantics declared by the selected adapter descriptor.
   */
  kind: string;
  /**
   * Executable or factory reference interpreted under `kind`.
   */
  ref: string;
}
