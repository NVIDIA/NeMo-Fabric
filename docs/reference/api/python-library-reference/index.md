---
title: "Python SDK Reference"
slug: "/reference/api/python-library-reference"
description: "Complete reference for the public NeMo Fabric Python SDK."
---
<!-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0 -->

# API Overview

## Modules

- [`nemo_fabric.client`](./nemo_fabric.client.md#module-nemo_fabricclient): Native Python client for resolving and running NVIDIA NeMo Fabric agents.
- [`nemo_fabric.capabilities`](./nemo_fabric.capabilities.md#module-nemo_fabriccapabilities): Metadata-only adapter inspection for host-side admission.
- [`nemo_fabric.check`](./nemo_fabric.check.md#module-nemo_fabriccheck): Health requests and immutable health reports.
- [`nemo_fabric.cancel`](./nemo_fabric.cancel.md#module-nemo_fabriccancel): Typed request and report for controlling one original invocation.
- [`nemo_fabric.steer`](./nemo_fabric.steer.md#module-nemo_fabricsteer): Typed request and report for controlling one original invocation.
- [`nemo_fabric.runtime`](./nemo_fabric.runtime.md#module-nemo_fabricruntime): Runtime lifecycle support for the NVIDIA NeMo Fabric Python SDK.
- [`nemo_fabric.service`](./nemo_fabric.service.md#module-nemo_fabricservice): Long-lived service lifecycle support for the NeMo Fabric Python SDK.
- [`nemo_fabric.streaming`](./nemo_fabric.streaming.md#module-nemo_fabricstreaming): NVIDIA NeMo Relay streaming support for the NVIDIA NeMo Fabric Python SDK.
- [`nemo_fabric.openai_streaming`](./nemo_fabric.openai_streaming.md#module-nemo_fabricopenai_streaming): Adapter-native OpenAI streaming for the NVIDIA NeMo Fabric Python SDK.
- [`nemo_fabric.models`](./nemo_fabric.models.md#module-nemo_fabricmodels): Pydantic SDK models for NVIDIA NeMo Fabric configuration and requests.
- [`nemo_fabric.types`](./nemo_fabric.types.md#module-nemo_fabrictypes): Public data contracts for the NeMo Fabric Python SDK.
- [`nemo_fabric.errors`](./nemo_fabric.errors.md#module-nemo_fabricerrors): Public exception hierarchy for the NeMo Fabric Python SDK.
- [`nemo_fabric.integrations.harbor.eval_scram`](./nemo_fabric.integrations.harbor.eval_scram.md#module-nemo_fabricintegrationsharboreval_scram): Structured guard failures and an opt-in consumer that stops a Harbor job.

## Classes

- [`client.Fabric`](./nemo_fabric.client.md#class-fabric): Primary Python entrypoint for NeMo Fabric.
- [`capabilities.AdapterCapabilityProfile`](./nemo_fabric.capabilities.md#class-adaptercapabilityprofile): Declared runtime support, not observed execution provenance.
- [`capabilities.AdapterCompatibilityIssue`](./nemo_fabric.capabilities.md#class-adaptercompatibilityissue): A value-free incompatibility at a NeMo Fabric configuration field.
- [`capabilities.AdapterInspection`](./nemo_fabric.capabilities.md#class-adapterinspection): Metadata compatibility report; a profile is available only without issues.
- [`check.CheckReport`](./nemo_fabric.check.md#class-checkreport): Immutable health check report.
- [`check.CheckRequest`](./nemo_fabric.check.md#class-checkrequest): Select server, runtime, or registered service health.
- [`cancel.CancelReport`](./nemo_fabric.cancel.md#class-cancelreport): Cancellation evidence for the selected invocation and its session.
- [`cancel.CancelRequest`](./nemo_fabric.cancel.md#class-cancelrequest): Select the original request and bound the control operation's wait.
- [`steer.SteerReport`](./nemo_fabric.steer.md#class-steerreport): Outcome for the selected invocation.
- [`steer.SteerRequest`](./nemo_fabric.steer.md#class-steerrequest): Select the original request and bound the control operation's wait.
- [`runtime.Runtime`](./nemo_fabric.runtime.md#class-runtime): One logical, stateful harness execution.
- [`runtime.RuntimeStatus`](./nemo_fabric.runtime.md#class-runtimestatus): Lifecycle state of a runtime.
- [`service.Service`](./nemo_fabric.service.md#class-service): One prepared or attached long-lived adapter service.
- [`service.ServiceStatus`](./nemo_fabric.service.md#class-servicestatus): Lifecycle state of a prepared or attached service.
- [`streaming.InvokeStream`](./nemo_fabric.streaming.md#class-invokestream): Async iterator of raw ATOF records for one runtime invocation.
- [`openai_streaming.OpenAIInvokeStream`](./nemo_fabric.openai_streaming.md#class-openaiinvokestream): Async iterator of OpenAI chat-completion chunks for one invocation.
- [`models.BundledSkills`](./nemo_fabric.models.md#class-bundledskills): Selection of the skills shipped with the harness.
- [`models.DiscoveryConfig`](./nemo_fabric.models.md#class-discoveryconfig): Explicit local descriptor discovery paths.
- [`models.EnvironmentConfig`](./nemo_fabric.models.md#class-environmentconfig): Execution environment configuration supplied by the consumer.
- [`models.FabricBaseModel`](./nemo_fabric.models.md#class-fabricbasemodel): Base class for SDK-facing Pydantic models.
- [`models.FabricConfig`](./nemo_fabric.models.md#class-fabricconfig): SDK-facing typed NeMo Fabric agent configuration.
- [`models.HarnessConfig`](./nemo_fabric.models.md#class-harnessconfig): Harness adapter selection plus adapter-owned settings.
- [`models.InstructionConfig`](./nemo_fabric.models.md#class-instructionconfig): One portable instruction value.
- [`models.InstructionsConfig`](./nemo_fabric.models.md#class-instructionsconfig): Harness-neutral agent instructions.
- [`models.McpAuthenticationConfig`](./nemo_fabric.models.md#class-mcpauthenticationconfig): MCP server authentication configuration.
- [`models.McpConfig`](./nemo_fabric.models.md#class-mcpconfig): MCP capability configuration.
- [`models.McpServerConfig`](./nemo_fabric.models.md#class-mcpserverconfig): MCP server configuration.
- [`models.MetadataConfig`](./nemo_fabric.models.md#class-metadataconfig): Human-readable agent identity.
- [`models.ModelConfig`](./nemo_fabric.models.md#class-modelconfig): Configuration for one model role.
- [`models.ProvenanceConfig`](./nemo_fabric.models.md#class-provenanceconfig): Default-on software collection and explicitly forwarded owner reports.
- [`models.RelayAtifConfig`](./nemo_fabric.models.md#class-relayatifconfig): NeMo Relay ATIF export configuration.
- [`models.RelayAtofConfig`](./nemo_fabric.models.md#class-relayatofconfig): NeMo Relay ATOF export configuration.
- [`models.RelayAtofFileSinkConfig`](./nemo_fabric.models.md#class-relayatoffilesinkconfig): NeMo Relay ATOF file sink configuration.
- [`models.RelayAtofStreamSinkConfig`](./nemo_fabric.models.md#class-relayatofstreamsinkconfig): NeMo Relay ATOF stream sink configuration.
- [`models.RelayComponentConfig`](./nemo_fabric.models.md#class-relaycomponentconfig): Generic NeMo Relay plugin component configuration.
- [`models.RelayConfig`](./nemo_fabric.models.md#class-relayconfig): First-class NeMo Relay integration configuration.
- [`models.RelayConfigPolicy`](./nemo_fabric.models.md#class-relayconfigpolicy): NeMo Relay config validation policy.
- [`models.RelayHttpStorageConfig`](./nemo_fabric.models.md#class-relayhttpstorageconfig): NeMo Relay ATIF HTTP storage configuration.
- [`models.RelayObservabilityConfig`](./nemo_fabric.models.md#class-relayobservabilityconfig): NeMo Relay observability component configuration.
- [`models.RelayOpenTelemetryConfig`](./nemo_fabric.models.md#class-relayopentelemetryconfig): NeMo Relay typed OpenTelemetry destination configuration.
- [`models.RelayOpenTelemetryEndpointConfig`](./nemo_fabric.models.md#class-relayopentelemetryendpointconfig): One typed NeMo Relay OpenTelemetry destination.
- [`models.RelayS3StorageConfig`](./nemo_fabric.models.md#class-relays3storageconfig): NeMo Relay ATIF S3 storage configuration.
- [`models.ResponseLimits`](./nemo_fabric.models.md#class-responselimits): Inclusive byte and file budgets, enforced by the SDK in every environment.
- [`models.RunRequest`](./nemo_fabric.models.md#class-runrequest): One validated NeMo Fabric invocation request.
- [`models.RuntimeConfig`](./nemo_fabric.models.md#class-runtimeconfig): Invocation runtime contract.
- [`models.SkillConfig`](./nemo_fabric.models.md#class-skillconfig): Skill capability configuration.
- [`models.SkillDirectory`](./nemo_fabric.models.md#class-skilldirectory): One structured skill entry: a single skill or a folder of skills.
- [`models.SystemStatsConfig`](./nemo_fabric.models.md#class-systemstatsconfig): Native invocation stats selection, independent of Relay and recording.
- [`models.SystemStatsSamplingConfig`](./nemo_fabric.models.md#class-systemstatssamplingconfig): Opt-in periodic collection; bounds include both endpoint samples.
- [`models.TelemetryConfig`](./nemo_fabric.models.md#class-telemetryconfig): Telemetry configuration.
- [`models.TelemetryProviderConfig`](./nemo_fabric.models.md#class-telemetryproviderconfig): Provider-specific telemetry configuration.
- [`models.ToolDefinitionConfig`](./nemo_fabric.models.md#class-tooldefinitionconfig): One named normalized tool or tool-group definition.
- [`models.ToolGuardConfig`](./nemo_fabric.models.md#class-toolguardconfig): Versioned pre-tool assessment; unsupported enforcement is rejected at planning.
- [`models.ToolsConfig`](./nemo_fabric.models.md#class-toolsconfig): Harness-neutral tool capability configuration.
- [`models.WorkflowConfig`](./nemo_fabric.models.md#class-workflowconfig): Registered workflow target and immutable construction settings.
- [`types.AdapterInfo`](./nemo_fabric.types.md#class-adapterinfo): Resolved adapter identity attached to a run plan.
- [`types.ArtifactManifest`](./nemo_fabric.types.md#class-artifactmanifest): Normalized collection of artifacts produced by a run.
- [`types.ArtifactRef`](./nemo_fabric.types.md#class-artifactref): Reference to one artifact produced by a run.
- [`types.CgroupObservation`](./nemo_fabric.types.md#class-cgroupobservation): Native cgroup snapshot or explicit unavailable/unsupported reason.
- [`types.CgroupSnapshot`](./nemo_fabric.types.md#class-cgroupsnapshot): Native adapter-host cgroup measurements, separate from process RSS.
- [`types.CgroupStats`](./nemo_fabric.types.md#class-cgroupstats): Cgroup endpoint observations and counter deltas over an invocation.
- [`types.DoctorCheck`](./nemo_fabric.types.md#class-doctorcheck): One diagnostic check in a ``DoctorReport``.
- [`types.DoctorReport`](./nemo_fabric.types.md#class-doctorreport): Aggregate preflight diagnostics for a resolved run plan.
- [`types.EnvironmentHandle`](./nemo_fabric.types.md#class-environmenthandle): Durable identity and provider binding for a prepared or attached environment.
- [`types.EnvironmentReference`](./nemo_fabric.types.md#class-environmentreference): Provider-specific identity for an existing execution environment.
- [`types.ErrorInfo`](./nemo_fabric.types.md#class-errorinfo): Structured failure returned inside a normalized ``RunResult``.
- [`types.ExecutionEvidence`](./nemo_fabric.types.md#class-executionevidence): Selected software evidence; malformed reports become explicit coverage gaps.
- [`types.FabricEvent`](./nemo_fabric.types.md#class-fabricevent): One normalized lifecycle or invocation event.
- [`types.GaugeSummary`](./nemo_fabric.types.md#class-gaugesummary): Sampled gauge extrema, hold-last-value mean, and covered time.
- [`types.InvocationSystemStats`](./nemo_fabric.types.md#class-invocationsystemstats): System measurements for one invocation in its executing runner.
- [`types.Measurement`](./nemo_fabric.types.md#class-measurement): Measured numeric value, an unlimited limit, or explicit missing evidence.
- [`types.ResourceObservation`](./nemo_fabric.types.md#class-resourceobservation): Adapter host process-tree reading, or an explicit collection failure.
- [`types.RunOutput`](./nemo_fabric.types.md#class-runoutput): Normalized adapter output.
- [`types.RunPlan`](./nemo_fabric.types.md#class-runplan): Immutable execution plan produced before a runtime is started.
- [`types.RunResult`](./nemo_fabric.types.md#class-runresult): Normalized terminal result from one NeMo Fabric invocation.
- [`types.RunUsage`](./nemo_fabric.types.md#class-runusage): Normalized invocation-local usage reported by an adapter target.
- [`types.RuntimeCapabilities`](./nemo_fabric.types.md#class-runtimecapabilities): Operations declared by the resolved runtime and adapter.
- [`types.RuntimeHandle`](./nemo_fabric.types.md#class-runtimehandle): Opaque identity and binding for one started runtime.
- [`types.RuntimeResourceSnapshot`](./nemo_fabric.types.md#class-runtimeresourcesnapshot): Timestamped resource usage of one runtime's local adapter host process tree.
- [`types.RuntimeStatusReport`](./nemo_fabric.types.md#class-runtimestatusreport): Recorded lifecycle state and a safe handle snapshot for discovery.
- [`types.SampleSummary`](./nemo_fabric.types.md#class-samplesummary): Retained native series, reductions, and collection-quality diagnostics.
- [`types.ServiceHandle`](./nemo_fabric.types.md#class-servicehandle): Opaque identity and binding for one prepared or attached service.
- [`types.ServiceReference`](./nemo_fabric.types.md#class-servicereference): Reference to an already-running caller-owned service.
- [`types.SessionRef`](./nemo_fabric.types.md#class-sessionref): Portable native session identity, resolved within supplied retained storage.
- [`types.SoftwareEntry`](./nemo_fabric.types.md#class-softwareentry): One selected software component.
- [`types.SoftwareEnvironment`](./nemo_fabric.types.md#class-softwareenvironment): Observed installation context and selected coverage.
- [`types.TelemetryRef`](./nemo_fabric.types.md#class-telemetryref): Reference to external or persisted telemetry for a run.
- [`types.VersionObservation`](./nemo_fabric.types.md#class-versionobservation): Read-only version observation with source, origin and original capture time.
- [`errors.FabricCapabilityError`](./nemo_fabric.errors.md#class-fabriccapabilityerror): Operation rejected by resolved runtime capabilities or implementation status.
- [`errors.FabricConfigError`](./nemo_fabric.errors.md#class-fabricconfigerror): Invalid SDK input, request shape, factory, or resolved config.
- [`errors.FabricError`](./nemo_fabric.errors.md#class-fabricerror): Base class for structured SDK-level NeMo Fabric errors.
- [`errors.FabricNativeUnavailableError`](./nemo_fabric.errors.md#class-fabricnativeunavailableerror): SDK call requires the PyO3 extension, but it is not installed or importable.
- [`errors.FabricRuntimeError`](./nemo_fabric.errors.md#class-fabricruntimeerror): Failure while starting, invoking, stopping, or otherwise driving a runtime.
- [`errors.FabricStateError`](./nemo_fabric.errors.md#class-fabricstateerror): Operation rejected because a local runtime is in the wrong state.
- [`errors.ResourceObservationUnavailableError`](./nemo_fabric.errors.md#class-resourceobservationunavailableerror): Runtime resources cannot be read now.
- [`errors.ResourceObservationUnsupportedError`](./nemo_fabric.errors.md#class-resourceobservationunsupportederror): Runtime resources have no reader.
- [`eval_scram.EvalScram`](./nemo_fabric.integrations.harbor.eval_scram.md#class-evalscram): Consumer-owned fail-fast controller for a fresh Harbor job.
- [`eval_scram.EvalScramError`](./nemo_fabric.integrations.harbor.eval_scram.md#class-evalscramerror): A latched guard failure, available without parsing an exception message.
- [`eval_scram.EvalScramFailure`](./nemo_fabric.integrations.harbor.eval_scram.md#class-evalscramfailure): Consumer-facing execution error; never a verifier reward.

## Functions

- [`capabilities.inspect_adapter`](./nemo_fabric.capabilities.md#function-inspect_adapter): Inspect supplied adapter and optional workflow metadata without loading its SDK.
- [`eval_scram.configure_eval_scram`](./nemo_fabric.integrations.harbor.eval_scram.md#function-configure_eval_scram): Copy a Harbor JobConfig with nonretryable, ungraded bridge execution errors.


---

_This file was automatically generated via [lazydocs](https://github.com/ml-tooling/lazydocs)._
