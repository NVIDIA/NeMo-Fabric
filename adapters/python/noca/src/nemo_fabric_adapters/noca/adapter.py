# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the standalone NOCA task CLI against an existing desktop."""

from __future__ import annotations

import asyncio
from contextlib import suppress
import json
import os
from pathlib import Path
import re
import shutil
import signal
import tempfile
from typing import Any
from uuid import uuid4

from nemo_fabric_adapter_contract import models as contract
from nemo_fabric_adapters.common import lifecycle
from nemo_fabric_adapters.common.utils import signal_process_group

PROVENANCE_PACKAGES = (("adapter", "nemo-fabric-adapters-noca", None),)
PROVENANCE_HARNESS = "noca-agent"
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_SERVICE_FIELDS = {
    "base_host",
    "computer_use_port",
    "browser_port",
    "terminal_use_port",
    "ca_file",
}


def _credential(name: str | None, field: str) -> str | None:
    if name is None:
        return None
    value = os.getenv(name)
    if not value:
        raise lifecycle.LifecycleError(
            "noca_missing_credential",
            f"Set the environment variable named by {field}.",
            metadata={"field": field},
        )
    return value


def _environment(config: contract.AgentConfig) -> dict[str, str]:
    if len(config.models) != 1:
        raise lifecycle.LifecycleError(
            "noca_invalid_model", "Configure exactly one model."
        )
    model = next(iter(config.models.values()))
    if model.provider != "openai" or not model.base_url:
        raise lifecycle.LifecycleError(
            "noca_invalid_model", "Set provider to openai and supply base_url."
        )
    settings = config.harness.settings if config.harness else {}
    if not settings.get("base_host") or settings.keys() - _SERVICE_FIELDS - {
        "auth_token_env",
        "model_ca_file",
    }:
        raise lifecycle.LifecycleError(
            "noca_invalid_services",
            "Specify harness.settings.base_host and supported NOCA service settings.",
        )
    # No ambient NOCA_AGENT_CONFIG, role overrides, credentials or MCP registries.
    env = {
        key: value
        for key, value in os.environ.items()
        if key.upper()
        in {
            "HOME",
            "PATH",
            "TMPDIR",
            "SYSTEMROOT",
            "LANG",
            "SSL_CERT_FILE",
            "SSL_CERT_DIR",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "NO_PROXY",
        }
    }
    model_values = {
        "model": model.model,
        "base_url": model.base_url,
        "temperature": model.temperature,
        "max_output_tokens": model.max_tokens,
        "ca_file": settings.get("model_ca_file"),
        "api_key": _credential(model.api_key_env, "models.<role>.api_key_env"),
    }
    services = {key: settings[key] for key in _SERVICE_FIELDS & settings.keys()}
    services["auth_token"] = _credential(
        settings.get("auth_token_env"), "harness.settings.auth_token_env"
    )
    for prefix, values in (("MODELS__DEFAULT", model_values), ("SERVICES", services)):
        for key, value in values.items():
            if value is not None:
                env[f"NOCA_AGENT_{prefix}__{key.upper()}"] = str(value)
    return env


def _command(value: Any) -> tuple[str, str, list[str]]:
    if isinstance(value, str):
        value = {"command": "run", "task_id": uuid4().hex, "query": value}
    if isinstance(value, dict):
        task = value.get("task_id")
        cmd = value.get("command")
        fields = value.keys() - {"command", "task_id"}
        if isinstance(task, str) and _ID.fullmatch(task):
            if cmd in ("status", "result", "stop", "resume") and not fields:
                return cmd, task, []
            if cmd == "run" and fields == {"query"}:
                query = value["query"]
                if isinstance(query, str) and query.strip() and "\0" not in query:
                    return cmd, task, ["--mode", "sequential", "--query=" + query]
            request = value.get("request_id")
            if cmd == "respond" and isinstance(request, str) and _ID.fullmatch(request):
                args = ["--request-id", request]
                if fields == {"request_id", "decision"} and value["decision"] in (
                    "approve",
                    "deny",
                ):
                    return cmd, task, [*args, "--decision", value["decision"]]
                answer = value.get("answer")
                if (
                    fields == {"request_id", "answer"}
                    and isinstance(answer, str)
                    and answer.strip()
                    and "\0" not in answer
                ):
                    return cmd, task, [*args, "--answer=" + answer]
    raise lifecycle.LifecycleError(
        "noca_invalid_input",
        "Supply a nonempty task or a NOCA command with task_id. Respond requires request_id and either decision (approve or deny) or answer.",
    )


def _artifacts(
    data: dict, state: Path, task: str, context: contract.RuntimeContext
) -> list[contract.AgentArtifact]:
    if not context.artifacts.root:
        return []
    source = state / "workspace" / task / "artifacts"
    root = Path(context.artifacts.root)
    artifacts = []
    folder = None
    for step in data.get("steps", []):
        for observation in step.get("observations", []):
            for path in observation.get("artifacts", []):
                original = Path(path).resolve()
                if not original.is_relative_to(source) or not original.is_file():
                    continue
                if folder is None:
                    folder = Path(tempfile.mkdtemp(prefix="noca-", dir=root))
                copy = folder / f"{len(artifacts)}-{original.name}"
                shutil.copyfile(original, copy)
                artifacts.append(
                    contract.AgentArtifact(
                        name=original.name,
                        kind="observation",
                        path=str(copy.relative_to(root)),
                    )
                )
    return artifacts


def _pending_inputs(data: dict) -> list[dict]:
    pending = []
    for request in data.get("requests", []):
        if request["kind"] != "input" or request["status"] != "pending":
            continue
        if not _ID.fullmatch(request["id"]) or not isinstance(request["payload"], dict):
            raise ValueError("Invalid NOCA input request")
        pending.append(request)
    return pending


class NocaRuntime:
    def __init__(self):
        self._temporary = None
        self._env = {}
        self._runtime_id = None

    async def start(self, payload: dict[str, Any]) -> None:
        context = contract.RuntimeContext.from_mapping(payload["runtime_context"])
        self._env = _environment(payload["config"])
        self._binary = shutil.which("noca-agent")
        if not self._binary:
            raise lifecycle.LifecycleError(
                "noca_missing_binary",
                "Install the standalone noca-agent executable on PATH.",
            )
        if context.state_dir:
            self._state = Path(context.state_dir).resolve() / "noca"
            self._state.mkdir(mode=0o700, parents=True, exist_ok=True)
        else:
            self._temporary = tempfile.TemporaryDirectory(prefix="fabric-noca-")
            self._state = Path(self._temporary.name).resolve()
        try:
            async with asyncio.timeout(30):
                await self._call("config", None, ["--check"])
        except (TimeoutError, lifecycle.LifecycleError):
            raise lifecycle.LifecycleError(
                "noca_invalid_configuration",
                "noca-agent config --check failed. Check the model, service host, CA files and writable task directory.",
            ) from None
        self._runtime_id = context.runtime_id

    async def _call(self, cmd: str, task: str | None, args: list[str]) -> dict:
        process = await asyncio.create_subprocess_exec(
            self._binary,
            "--state-dir",
            str(self._state),
            cmd,
            *(["--task-id", task] if task else []),
            *args,
            env=self._env,
            start_new_session=os.name == "posix",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            output, _ = await process.communicate()
        except asyncio.CancelledError:
            # A helper may still hold stdout after the CLI exits.
            if os.name == "posix":
                signal_process_group(
                    process.pid,
                    signal.SIGKILL,
                    fallback_to_pid=process.returncode is None,
                )
            elif process.returncode is None:
                process.kill()
            with suppress(TimeoutError):
                await asyncio.wait_for(process.wait(), timeout=0.5)
            raise
        try:
            result = json.loads(output)
        except (ValueError, UnicodeError):
            result = None
        if (
            isinstance(result, dict)
            and result.get("task_id") == task
            and result.get("command") == cmd
        ):
            if (
                result.get("ok") is True
                and process.returncode == 0
                and isinstance(result.get("data"), dict)
            ):
                return result["data"]
            error = result.get("error")
            code = error.get("code") if isinstance(error, dict) else None
            if code in (
                "task_not_found",
                "task_exists",
                "terminal_task",
                "unanswered_input",
                "request_not_found",
                "stale_request",
                "response_conflict",
                "response_type_mismatch",
                "recovery_required",
                "configuration_changed",
                "missing_artifact",
                "target_revalidation_failed",
                "operation_settlement_failed",
                "runner_active",
                "storage_busy",
            ):
                raise lifecycle.LifecycleError(
                    f"noca_{code}", f"NOCA rejected {cmd}: {code}."
                )
        raise lifecycle.LifecycleError(
            "noca_command_failed", f"NOCA could not complete {cmd}."
        )

    async def invoke(
        self, request: contract.AgentRunRequest, context: contract.RuntimeContext
    ) -> contract.AgentRunResult:
        if self._runtime_id != context.runtime_id:
            raise lifecycle.LifecycleError(
                "noca_not_started", "Start the NOCA runtime before invoking it."
            )
        cmd, task, args = _command(request.input)
        output = {"task_id": task}
        try:
            deadline = lifecycle.invocation_deadline(context)
            if deadline <= asyncio.get_running_loop().time():
                raise TimeoutError
            async with asyncio.timeout_at(deadline):
                data = await self._call(cmd, task, args)
                if cmd in ("respond", "stop"):
                    # NOCA returns a control acknowledgement. Only the task owns its status.
                    data = await self._call("status", task, [])
        except TimeoutError:
            error = contract.AgentRunError(
                code="timeout",
                message="The Fabric invocation deadline expired. Inspect NOCA task status before resuming.",
                extensions={
                    "owner": "fabric_runtime",
                    "deadline_millis": context.deadline_millis,
                },
            )
            return contract.AgentRunResult(
                status=contract.AgentRunStatus.FAILED, error=error, output=output
            )
        except lifecycle.LifecycleError as error:
            return contract.AgentRunResult(
                status=contract.AgentRunStatus.FAILED,
                error=contract.AgentRunError(code=error.code, message=str(error)),
                output=output,
            )
        try:
            status = data["status"]
            requests = _pending_inputs(data)
            artifacts = _artifacts(data, self._state, task, context)
        except (KeyError, TypeError, ValueError, AttributeError):
            return contract.AgentRunResult(
                status=contract.AgentRunStatus.FAILED,
                error=contract.AgentRunError(
                    code="noca_command_failed", message="NOCA returned an invalid task."
                ),
                output=output,
            )
        output.update(status=status, final=data.get("final"), requests=requests)
        result = contract.AgentRunStatus.SUCCEEDED
        error = None
        if status == "stopped":
            result = contract.AgentRunStatus.CANCELLED
        elif status not in (
            "succeeded",
            "awaiting_input",
            "paused",
            "planning",
            "running",
            "pausing",
        ):
            result = contract.AgentRunStatus.FAILED
            error = contract.AgentRunError(
                code="noca_task_failed",
                message="NOCA did not complete the task. Inspect its status and final assessment.",
            )
        return contract.AgentRunResult(
            status=result,
            output=output,
            error=error,
            artifacts=artifacts,
        )

    async def stop(self) -> None:
        self._runtime_id = None
        self._env.clear()
        if self._temporary:
            self._temporary.cleanup()
            self._temporary = None


def main() -> None:
    lifecycle.serve(NocaRuntime, config_loader=contract.AgentConfig.from_mapping)


if __name__ == "__main__":
    main()
