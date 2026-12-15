# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Buffered start/invoke/stop for one isolated Freehand session."""

from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import shlex
import sys
import time
from contextlib import suppress
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from typing import Any

from nemo_fabric_adapter_contract import models as contract
from nemo_fabric_adapters.common import instructions as common_instructions
from nemo_fabric_adapters.common import lifecycle
from nemo_fabric_adapters.common.utils import normalize_user_input
from nemo_fabric_adapters.freehand.artifacts import (
    DEFAULT_MAX_BYTES,
    DEFAULT_TIMEOUT_SECONDS,
    export_evidence,
)
from nemo_fabric_adapters.freehand.configuration import (
    bash_enabled,
    harness_settings,
    model_settings,
)
from nemo_fabric_adapters.freehand.skills import skill_context
from nemo_fabric_adapters.freehand.mcp import native_servers
from nemo_fabric_adapters.freehand.transport import endpoint, resolve_endpoint


PROVENANCE_PACKAGES = (
    ("adapter", "nemo-fabric-adapters-freehand", None),
    ("harness", "freehand-ai", "freehand"),
)
_PROVIDERS = {
    "openai-responses": "https://api.openai.com/v1",
    "openai-chat": None,
    "anthropic": "https://api.anthropic.com",
}
_CLEANUP_SECONDS = 5
_SUPPORTED_HARNESS_VERSION = "0.1.2"


class FreehandRuntime:
    def __init__(self):
        self._agent = None
        self._directory = None
        self._task = None
        self._worker_finished = Event()
        self._worker_finished.set()
        self._cleanup_thread = None
        self._failed = False
        self._capture_artifacts = False
        self._capture_max_bytes = DEFAULT_MAX_BYTES
        self._capture_timeout_seconds = DEFAULT_TIMEOUT_SECONDS
        self._capture_task = None
        self._capture_cancel = None

    async def start(self, payload: dict[str, Any]) -> None:
        if os.name != "posix":
            raise lifecycle.LifecycleError(
                "freehand_platform_unsupported",
                "Freehand requires POSIX bash on Linux or macOS",
            )
        if self._directory is not None:
            raise lifecycle.LifecycleError(
                "freehand_already_started", "This Freehand runtime has already started"
            )
        if shutil.which("bash") is None:
            raise lifecycle.LifecycleError(
                "freehand_bash_missing", "Install POSIX bash in the adapter environment"
            )
        try:
            installed_version = version("freehand-ai")
        except PackageNotFoundError:
            raise lifecycle.LifecycleError(
                "freehand_not_installed",
                "Install freehand-ai==0.1.2 separately in the adapter environment",
            ) from None
        if installed_version != _SUPPORTED_HARNESS_VERSION:
            raise lifecycle.LifecycleError(
                "freehand_unsupported_version",
                "This adapter supports FreeHand 0.1.2; install freehand-ai==0.1.2 separately",
                metadata={
                    "installed_version": installed_version,
                    "supported_version": _SUPPORTED_HARNESS_VERSION,
                },
            )
        config: contract.AgentConfig = payload["config"]
        context = contract.RuntimeContext.from_mapping(payload["runtime_context"])
        if len(config.models) != 1:
            raise lifecycle.LifecycleError(
                "freehand_model_required", "Freehand requires exactly one model"
            )
        model = next(iter(config.models.values()))
        if model.provider not in _PROVIDERS:
            raise lifecycle.LifecycleError(
                "freehand_invalid_provider", "Unsupported Freehand model provider"
            )
        native_model = model_settings(model)
        if native_model["auth"] == "api_key" and (
            not model.api_key_env or not os.environ.get(model.api_key_env)
        ):
            raise lifecycle.LifecycleError(
                "freehand_missing_credential",
                "Set the model's api_key_env to an available environment variable",
            )
        if model.temperature is not None and (
            model.provider != "openai-chat"
            or not math.isfinite(model.temperature)
            or not 0 <= model.temperature <= 2
        ):
            raise lifecycle.LifecycleError(
                "freehand_invalid_sampling_config",
                "temperature requires openai-chat and a finite value between 0 and 2",
            )
        if model.top_p is not None and model.provider != "openai-chat":
            raise lifecycle.LifecycleError(
                "freehand_invalid_sampling_config", "top_p requires openai-chat"
            )
        allow_bash = bash_enabled(config)
        settings = harness_settings(config)
        self._capture_artifacts = settings.pop("capture_native_artifacts", False)
        self._capture_max_bytes = settings.pop(
            "native_artifact_max_bytes", DEFAULT_MAX_BYTES
        )
        self._capture_timeout_seconds = settings.pop(
            "native_artifact_timeout_s", DEFAULT_TIMEOUT_SECONDS
        )
        if self._capture_artifacts and context.artifacts.root is None:
            raise lifecycle.LifecycleError(
                "freehand_artifacts_required",
                "Native artifact capture requires an artifact output directory",
            )
        instruction = common_instructions.system_instruction(
            config, adapter="Freehand", supported_modes={"replace", "append"}
        )
        if (
            config.extensions
            or (config.harness and config.harness.extensions)
            or (config.instructions and config.instructions.extensions)
            or (instruction and instruction.extensions)
            or config.workflow
            or (config.runtime and config.runtime.extensions)
            or context.session_ref
            or (context.telemetry and context.telemetry.relay_enabled)
        ):
            raise lifecycle.LifecycleError(
                "freehand_unsupported_config",
                "Freehand does not support the supplied configuration block",
            )
        if native_model["auth"] == "none" and not model.base_url:
            raise lifecycle.LifecycleError(
                "freehand_endpoint_required",
                "No-auth mode requires an explicit models.base_url",
            )
        base_url = model.base_url or _PROVIDERS[model.provider]
        if base_url:
            base_url = resolve_endpoint(base_url)
        if not base_url:
            raise lifecycle.LifecycleError(
                "freehand_endpoint_required",
                "The selected provider/authentication requires models.base_url",
            )
        endpoint(
            base_url,
            credentialed=native_model["auth"] == "api_key",
            code="freehand_invalid_endpoint",
        )
        workspace = Path(context.environment.workspace or Path.cwd()).resolve()
        if not workspace.is_dir():
            raise lifecycle.LifecycleError(
                "freehand_workspace_missing",
                "The workspace must be an existing directory",
            )
        try:
            from nemo_fabric_adapters.freehand.native import FabricAgent
        except ImportError:
            raise lifecycle.LifecycleError(
                "freehand_not_installed",
                "Install freehand-ai==0.1.2 separately in the adapter environment",
            ) from None

        servers = native_servers(config, workspace)
        discovery_context = skill_context(config, payload.get("base_dir") or Path.cwd())

        # Both the editable transcript and Freehand's sibling call trace belong
        # to this temporary root. Neither survives stop; cold resume is deferred.
        self._directory = TemporaryDirectory(prefix="fabric-freehand-")
        root = Path(self._directory.name) / "session"
        root.mkdir(mode=0o700)
        home = root.parent / "home"
        home.mkdir(mode=0o700)
        (home / "config.json").write_text(
            json.dumps({"mcp_servers": servers}), encoding="utf-8"
        )
        if servers and allow_bash:
            from freehand.mcp import note

            command = shlex.join(
                [sys.executable, "-m", "nemo_fabric_adapters.freehand.mcp_cli"]
            )
            discovery_context += "\n" + note(list(servers), command)
        native_config = {
            "provider": model.provider,
            "model": model.model,
            "api_base": base_url,
            "api_key_env": model.api_key_env,
            **native_model,
            "workdir": str(workspace),
        }
        native_config.update(settings)
        shell_policy = settings.get("shell_environment_policy") or {}
        native_config["shell_environment_policy"] = {
            **shell_policy,
            "set": {**shell_policy.get("set", {}), "FREEHAND_HOME": str(home)},
        }
        if native_model["auth"] == "api_key":
            # The provider keeps its credential in the adapter environment;
            # shell commands must not inherit it or reintroduce it through set.
            policy = native_config["shell_environment_policy"]
            policy["exclude"] = [*shell_policy.get("exclude", []), model.api_key_env]
            policy["set"] = {
                key: value
                for key, value in policy["set"].items()
                if key.upper() != model.api_key_env.upper()
            }
        if config.runtime and config.runtime.max_turns is not None:
            native_config["max_turns"] = config.runtime.max_turns
        sampling = {
            key: value
            for key, value in {
                "temperature": model.temperature,
                "top_p": model.top_p,
            }.items()
            if value is not None
        }
        if sampling:
            native_config["request_extra"] = {
                **(native_model.get("request_extra") or {}),
                **sampling,
            }
        if model.max_tokens is not None:
            native_config["max_output_tokens"] = model.max_tokens
        (root / "config.json").write_text(json.dumps(native_config), encoding="utf-8")
        (root / "prompt.md").write_text(
            files("freehand").joinpath("prompt.md").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        self._agent = FabricAgent(root)
        self._agent.bash_enabled = allow_bash
        self._agent.start()
        if instruction is not None:
            # Native startup expands its own {transcript_path}/{image_part}
            # placeholders. Compose afterward so user text stays literal.
            self._agent.prompt = (
                self._agent.prompt + "\n\n" + instruction.content
                if instruction.mode == "append"
                else instruction.content
            )
        # Discovery belongs to the persistent prompt, outside compactable user
        # history, including when the caller replaces the native instructions.
        if discovery_context.strip():
            self._agent.prompt += "\n\n" + discovery_context.strip()
        (root / "prompt.md").write_text(self._agent.prompt, encoding="utf-8")

    async def invoke(
        self,
        request: contract.AgentRunRequest,
        context: contract.RuntimeContext,
    ) -> contract.AgentRunResult:
        started = Event()
        result = await self._invoke(request, context, started)
        if self._capture_artifacts and started.is_set():
            if self._capture_task is not None and not self._capture_task.done():
                result.extensions["native_artifact_errors"] = [
                    "previous_capture_pending"
                ]
                return result
            budget = self._capture_timeout_seconds
            if context.deadline_millis is not None:
                budget = min(
                    budget, max(0, context.deadline_millis / 1000 - time.time())
                )
            if budget <= 0:
                result.extensions["native_artifact_errors"] = [
                    "capture_time_budget_exceeded"
                ]
                return result
            cancelled = Event()
            self._capture_cancel = cancelled
            task = asyncio.create_task(
                asyncio.to_thread(
                    export_evidence,
                    self._agent,
                    context,
                    max_bytes=self._capture_max_bytes,
                    timeout_seconds=budget,
                    cancelled=cancelled,
                )
            )
            self._capture_task = task
            task.add_done_callback(
                lambda done: None if done.cancelled() else done.exception()
            )
            try:
                async with asyncio.timeout(budget):
                    result.artifacts, errors = await asyncio.shield(task)
            except TimeoutError:
                cancelled.set()
                errors = ["capture_time_budget_exceeded"]
            except asyncio.CancelledError:
                cancelled.set()
                raise
            except Exception:
                errors = ["artifact_export_failed"]
            if errors:
                result.extensions["native_artifact_errors"] = errors
        return result

    async def _invoke(
        self,
        request: contract.AgentRunRequest,
        context: contract.RuntimeContext,
        started: Event,
    ) -> contract.AgentRunResult:
        if self._agent is None or self._failed:
            raise lifecycle.LifecycleError(
                "freehand_not_active", "Start a new Freehand runtime before invoking"
            )
        if self._task is not None:
            raise lifecycle.LifecycleError(
                "runtime_busy", "Freehand permits one active invocation per runtime"
            )
        self._agent.reset_usage()
        invocation_deadline = lifecycle.invocation_deadline(context)
        if invocation_deadline <= asyncio.get_running_loop().time():
            self._failed = True
            return self._result(
                "timeout", "The Fabric invocation deadline expired", context=context
            )
        self._agent.reset_cancel()
        user_input = normalize_user_input(request.input)

        def submit():
            started.set()
            try:
                return self._agent.submit(user_input, clear_cancel=False)
            finally:
                self._worker_finished.set()

        self._worker_finished.clear()
        task = asyncio.create_task(asyncio.to_thread(submit))
        self._task = task
        deadline = asyncio.timeout_at(invocation_deadline)
        try:
            async with deadline:
                status, answer = await asyncio.shield(task)
        except TimeoutError:
            self._failed = True
            await self._abort()
            if not deadline.expired():
                return self._result(
                    "freehand_execution_failed", "Freehand execution failed"
                )
            return self._result(
                "timeout", "The Fabric invocation deadline expired", context=context
            )
        except asyncio.CancelledError:
            self._failed = True
            await self._abort()
            raise
        except Exception:
            self._failed = True
            return self._result(
                "freehand_execution_failed", "Freehand execution failed"
            )
        finally:
            if task.done():
                self._task = None
        if status in {"done", "replied"}:
            return contract.AgentRunResult(
                status=contract.AgentRunStatus.SUCCEEDED,
                output={"response": answer},
                usage=self._usage(),
            )
        return self._result(
            "freehand_incomplete",
            "Freehand stopped before completing the invocation",
            native_status=status,
        )

    def _usage(self) -> contract.AgentUsage | None:
        agent = self._agent
        if not agent.observed_calls:
            return None
        values = {
            name: value if agent.usage_known[name] else None
            for name, value in agent.usage_totals.items()
        }
        maximum = (1 << 64) - 1
        for name, value in values.items():
            if name == "cost_usd":
                if value is not None and (not math.isfinite(value) or value < 0):
                    values[name] = None
            elif value is not None and (
                type(value) is not int or not 0 <= value <= maximum
            ):
                values[name] = None
        inp, out = values["input_tokens"], values["output_tokens"]
        total = inp + out if inp is not None and out is not None else None
        return contract.AgentUsage(
            **values,
            input_tokens_include_cache=True if inp is not None else None,
            total_tokens=total if total is not None and total <= maximum else None,
        )

    def _result(self, code, message, *, native_status=None, context=None):
        details = {"native_status": native_status} if native_status else {}
        if context is not None:
            details.update(
                owner="fabric_runtime", deadline_millis=context.deadline_millis
            )
        return contract.AgentRunResult(
            status=contract.AgentRunStatus.FAILED,
            output={"response": ""},
            error=contract.AgentRunError(
                code=code, message=message, extensions=details
            ),
            usage=self._usage(),
        )

    async def _abort(self) -> None:
        self._agent.cancel()
        if self._task is not None:
            if self._task.done():
                with suppress(Exception):
                    self._task.result()
                self._task = None
                return
            try:
                await asyncio.wait_for(asyncio.shield(self._task), _CLEANUP_SECONDS)
            except TimeoutError:
                raise lifecycle.LifecycleError(
                    "cleanup_unconfirmed",
                    "Freehand did not stop within the cleanup budget",
                ) from None
            except Exception:
                # Native cancellation is expected to raise Cancelled in submit.
                pass
            self._task = None

    async def stop(self) -> None:
        self._failed = True
        if self._capture_cancel is not None:
            self._capture_cancel.set()
        try:
            if self._agent is not None:
                await self._abort()
        finally:
            if not self._worker_finished.is_set():
                # A timed-out native call still owns its provider and files.
                # Keep a cleanup owner even after the lifecycle host drops us;
                # use thread completion rather than a cancellable asyncio task.
                if self._cleanup_thread is None:
                    self._cleanup_thread = Thread(
                        target=self._cleanup_after_worker, daemon=True
                    )
                    self._cleanup_thread.start()
            elif self._cleanup_thread is None:
                self._cleanup()

    def _cleanup_after_worker(self):
        self._worker_finished.wait()
        self._cleanup()

    def _cleanup(self):
        try:
            if self._agent is not None:
                close = getattr(self._agent.provider, "close", None)
                if close is not None:
                    close()
        finally:
            self._agent = None
            if self._directory is not None:
                self._directory.cleanup()
                self._directory = None


def main() -> None:
    lifecycle.serve(FreehandRuntime, config_loader=contract.AgentConfig.from_mapping)


if __name__ == "__main__":
    main()
