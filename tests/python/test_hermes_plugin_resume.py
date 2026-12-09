# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Automatic replacement uses the ordinary stop/start session contract."""

import copy
import json
from unittest.mock import MagicMock

import pytest


@pytest.fixture(name="plugin_lifecycle")
def plugin_lifecycle_fixture():
    reference = {
        "schema_version": "fabric.session_ref/v1alpha1",
        "adapter_id": "nvidia.fabric.hermes",
        "session_id": "native-session",
    }
    plan = {
        "agent_name": "agent",
        "config": {
            "runtime": {"keep_state": True, "artifacts": "/state"},
            "harness": {"settings": {}},
        },
        "capabilities": {"session_resume": True},
        "adapter_descriptor": {"descriptor": {"adapter_id": "nvidia.fabric.hermes"}},
    }
    runtime = {
        "runtime_id": "runtime-1",
        "adapter_id": "nvidia.fabric.hermes",
        "session_ref": reference,
        "environment": {"provider": "local"},
    }
    pause = {
        "adapter_id": "nvidia.fabric.hermes",
        "runtime_id": "runtime-1",
        "session_ref": reference,
        "request_id": "request-1",
        "status": "failed",
        "error": {"code": "hermes_plugin_restart_required"},
        "output": {
            "plugin_restart": {"fingerprint": "a" * 64, "before_invocation": False}
        },
    }
    replacement = {**runtime, "runtime_id": "runtime-2"}
    completed = {
        "status": "succeeded",
        "runtime_id": "runtime-2",
        "session_ref": reference,
        "output": {"response": "done"},
    }
    native = MagicMock()
    native.invoke_runtime.side_effect = [json.dumps(pause), json.dumps(completed)]
    native.stop_runtime.return_value = "[]"
    native.start_runtime.return_value = json.dumps(replacement)
    request = {
        "request_id": "request-1",
        "input": "Install a plugin and perform an external action once",
        "context": {"task": "example"},
    }
    return native, plan, runtime, request, pause


def test_plugin_pause_uses_cold_resume_without_replaying_original_work(
    plugin_lifecycle,
):
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, _ = plugin_lifecycle
    adopted = MagicMock()
    result = invoke_with_resume(native, plan, runtime, request, on_replacement=adopted)
    assert result["status"] == "succeeded"
    native.stop_runtime.assert_called_once()
    started = json.loads(native.start_runtime.call_args.args[0])
    assert started["session_ref"] == runtime["session_ref"]
    continuation = json.loads(native.invoke_runtime.call_args.args[2])
    assert continuation["input"] != request["input"]
    assert continuation["request_id"] == request["request_id"]
    assert continuation["acknowledge_recovery"] is True
    assert continuation["context"] == request["context"]
    adopted.assert_called_once()
    assert adopted.call_args.args[1]["runtime_id"] == "runtime-2"


def test_change_detected_before_invocation_preserves_the_unsubmitted_request(
    plugin_lifecycle,
):
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, pause = plugin_lifecycle
    pause["output"]["plugin_restart"]["before_invocation"] = True
    native.invoke_runtime.side_effect = [
        json.dumps(pause),
        json.dumps({"status": "succeeded"}),
    ]
    invoke_with_resume(native, plan, runtime, request, on_replacement=MagicMock())
    assert json.loads(native.invoke_runtime.call_args.args[2]) == request


@pytest.mark.parametrize(
    "unsafe",
    [
        "keep_state",
        "session_ref",
        "capability",
        "disabled",
        "other_adapter",
        "unverified",
    ],
)
def test_missing_restart_prerequisites_never_stop_a_running_runtime(
    plugin_lifecycle, unsafe
):
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, pause = plugin_lifecycle
    if unsafe == "keep_state":
        plan["config"]["runtime"]["keep_state"] = False
    elif unsafe == "session_ref":
        runtime.pop("session_ref")
    elif unsafe == "capability":
        plan["capabilities"]["session_resume"] = False
    elif unsafe == "disabled":
        plan["config"]["harness"]["settings"] = {"plugins": {"auto_inspect": False}}
    elif unsafe == "other_adapter":
        runtime["adapter_id"] = "other.adapter"
    else:
        pause["output"]["plugin_restart"].pop("fingerprint")
    native.invoke_runtime.side_effect = [json.dumps(pause)]
    result = invoke_with_resume(
        native, plan, runtime, request, on_replacement=MagicMock()
    )
    assert result == pause
    native.stop_runtime.assert_not_called()
    native.start_runtime.assert_not_called()


def test_same_environment_change_is_not_restarted_twice(plugin_lifecycle):
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, pause = plugin_lifecycle
    again = copy.deepcopy(pause)
    again["runtime_id"] = "runtime-2"
    native.invoke_runtime.side_effect = [json.dumps(pause), json.dumps(again)]
    result = invoke_with_resume(
        native, plan, runtime, request, on_replacement=MagicMock()
    )
    assert result["error"]["code"] == "hermes_plugin_restart_loop"
    native.stop_runtime.assert_called_once()


def test_unconfirmed_stop_prevents_replacement_start(plugin_lifecycle):
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, _ = plugin_lifecycle
    native.stop_runtime.side_effect = RuntimeError("cleanup unconfirmed")
    with pytest.raises(RuntimeError, match="cleanup unconfirmed"):
        invoke_with_resume(native, plan, runtime, request, on_replacement=MagicMock())
    native.start_runtime.assert_not_called()


async def test_one_shot_run_cleans_up_the_replacement_runtime(plugin_lifecycle):
    from nemo_fabric.runtime import _run_native_lifecycle

    native, plan, runtime, request, pause = plugin_lifecycle
    new_runtime = {**runtime, "runtime_id": "runtime-2"}
    native.start_runtime.side_effect = [json.dumps(runtime), json.dumps(new_runtime)]
    result = await _run_native_lifecycle(native, plan, request)
    assert result["status"] == "succeeded"
    assert result["runtime_id"] == "runtime-2"
    assert native.stop_runtime.call_count == 2
    assert (
        json.loads(native.stop_runtime.call_args.args[1])["runtime_id"] == "runtime-2"
    )


def test_openshell_replacement_reuses_the_same_prepared_sandbox(plugin_lifecycle):
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, _ = plugin_lifecycle
    runtime["environment"] = {
        "provider": "openshell",
        "environment_id": "sandbox-identity",
    }
    native.start_runtime_in.return_value = json.dumps(
        {**runtime, "runtime_id": "runtime-2"}
    )
    result = invoke_with_resume(
        native, plan, runtime, request, on_replacement=MagicMock()
    )
    assert result["status"] == "succeeded"
    native.start_runtime.assert_not_called()
    assert (
        json.loads(native.start_runtime_in.call_args.args[1]) == runtime["environment"]
    )


def test_a_concurrent_shutdown_prevents_a_new_runtime_start(plugin_lifecycle):
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, pause = plugin_lifecycle
    permitted = [True]
    native.stop_runtime.side_effect = lambda *args: permitted.__setitem__(0, False)
    result = invoke_with_resume(
        native,
        plan,
        runtime,
        request,
        on_replacement=MagicMock(),
        should_resume=lambda: permitted[0],
    )
    assert result == pause
    native.start_runtime.assert_not_called()


def test_replacement_and_public_stop_use_a_shared_lock(plugin_lifecycle):
    import threading
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, pause = plugin_lifecycle
    lock = threading.Lock()
    replacement = native.start_runtime.return_value

    def start(*args):
        assert lock.locked()
        return replacement

    native.start_runtime.side_effect = start
    assert (
        invoke_with_resume(
            native,
            plan,
            runtime,
            request,
            on_replacement=MagicMock(),
            replacement_lock=lock,
        )["status"]
        == "succeeded"
    )
    assert not lock.locked()


@pytest.mark.parametrize("output", ["truncated", ["partial"], 42])
def test_unrelated_valid_result_output_is_not_interpreted_as_a_restart(
    plugin_lifecycle, output
):
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, _ = plugin_lifecycle
    expected = {
        "status": "failed",
        "output": output,
        "error": {"code": "response_limit_exceeded"},
    }
    native.invoke_runtime.side_effect = [json.dumps(expected)]
    assert (
        invoke_with_resume(native, plan, runtime, request, on_replacement=MagicMock())
        == expected
    )
    native.stop_runtime.assert_not_called()


def test_original_request_retry_uses_the_reserved_continuation(plugin_lifecycle):
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, pause = plugin_lifecycle
    reservations = {}
    replacement = json.loads(native.start_runtime.return_value)

    def invoke(plan_json, runtime_json, request_json):
        handle, payload = json.loads(runtime_json), json.loads(request_json)
        if handle["runtime_id"] == "runtime-1":
            return json.dumps(pause)
        key = payload["request_id"]
        if key in reservations and reservations[key] != payload:
            raise RuntimeError("request_conflict")
        reservations[key] = payload
        return json.dumps({"status": "succeeded", "runtime_id": "runtime-2"})

    native.invoke_runtime.side_effect = invoke
    logical_requests = {}
    first = invoke_with_resume(
        native,
        plan,
        runtime,
        request,
        on_replacement=MagicMock(),
        logical_requests=logical_requests,
    )
    second = invoke_with_resume(
        native,
        plan,
        replacement,
        request,
        on_replacement=MagicMock(),
        logical_requests=logical_requests,
    )
    assert second == first
    changed = {**request, "input": "a different task"}
    from nemo_fabric import FabricRuntimeError

    with pytest.raises(FabricRuntimeError) as caught:
        invoke_with_resume(
            native,
            plan,
            replacement,
            changed,
            on_replacement=MagicMock(),
            logical_requests=logical_requests,
        )
    assert caught.value.code == "request_conflict"


def test_failed_replacement_adopts_its_cleanup_owner_and_resumed_plan(plugin_lifecycle):
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, _ = plugin_lifecycle
    cleanup = {**runtime, "runtime_id": "runtime-2"}
    failure = RuntimeError("cleanup unconfirmed")
    failure._fabric_cleanup_runtime_handle = cleanup
    native.start_runtime.side_effect = failure
    adopt = MagicMock()
    with pytest.raises(RuntimeError):
        invoke_with_resume(native, plan, runtime, request, on_replacement=adopt)
    adopt.assert_called_once()
    assert adopt.call_args.args[0]["session_ref"] == runtime["session_ref"]
    assert adopt.call_args.args[1] == cleanup


def test_completed_request_is_not_replayed_after_a_later_replacement(plugin_lifecycle):
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, pause = plugin_lifecycle
    charge = {**request, "request_id": "charge-card", "input": "charge once"}
    charged = {
        "status": "succeeded",
        "runtime_id": "runtime-1",
        "request_id": "charge-card",
    }
    native.invocation_result.return_value = json.dumps(charged)
    native.invoke_runtime.side_effect = [
        json.dumps(charged),
        json.dumps(pause),
        json.dumps({"status": "succeeded", "runtime_id": "runtime-2"}),
    ]
    history = {}
    first = invoke_with_resume(
        native,
        plan,
        runtime,
        charge,
        on_replacement=MagicMock(),
        logical_requests=history,
    )
    invoke_with_resume(
        native,
        plan,
        runtime,
        request,
        on_replacement=MagicMock(),
        logical_requests=history,
    )
    replacement = json.loads(native.start_runtime.return_value)
    result = invoke_with_resume(
        native,
        plan,
        replacement,
        charge,
        on_replacement=MagicMock(),
        logical_requests=history,
    )
    assert result == first
    assert native.invoke_runtime.call_count == 3
    changed = {**charge, "input": "charge a different amount"}
    from nemo_fabric import FabricRuntimeError

    with pytest.raises(FabricRuntimeError) as caught:
        invoke_with_resume(
            native,
            plan,
            replacement,
            changed,
            on_replacement=MagicMock(),
            logical_requests=history,
        )
    assert caught.value.code == "request_conflict"
    assert native.invoke_runtime.call_count == 3


async def test_one_shot_cleanup_error_carries_the_resumed_plan(plugin_lifecycle):
    from nemo_fabric.runtime import _run_native_lifecycle
    from nemo_fabric import FabricRuntimeError

    native, plan, runtime, request, pause = plugin_lifecycle
    replacement = json.loads(native.start_runtime.return_value)
    native.start_runtime.side_effect = [json.dumps(runtime), json.dumps(replacement)]
    failure = RuntimeError("cleanup unconfirmed")
    failure.code = "cleanup_unconfirmed"
    native.stop_runtime.side_effect = ["[]", failure]
    with pytest.raises(FabricRuntimeError) as caught:
        await _run_native_lifecycle(native, plan, request)
    assert caught.value._fabric_cleanup_runtime_handle["runtime_id"] == "runtime-2"
    assert (
        caught.value._fabric_cleanup_runtime_plan["session_ref"]
        == runtime["session_ref"]
    )


async def test_successful_one_shot_cleanup_drops_failed_start_recovery_handle(
    plugin_lifecycle,
):
    from nemo_fabric.runtime import _run_native_lifecycle
    from nemo_fabric import FabricRuntimeError

    native, plan, runtime, request, _ = plugin_lifecycle
    replacement = {**runtime, "runtime_id": "runtime-2"}
    failure = RuntimeError("unconfirmed startup cleanup")
    failure.code = "cleanup_unconfirmed"
    failure._fabric_cleanup_runtime_handle = replacement
    native.start_runtime.side_effect = [json.dumps(runtime), failure]
    with pytest.raises(FabricRuntimeError) as caught:
        await _run_native_lifecycle(native, plan, request)
    assert not hasattr(caught.value, "_fabric_cleanup_runtime_handle")
    assert (
        json.loads(native.stop_runtime.call_args.args[1])["runtime_id"] == "runtime-2"
    )


@pytest.mark.parametrize("resumed", [False, True])
def test_request_history_does_not_retain_full_conversations(plugin_lifecycle, resumed):
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, _ = plugin_lifecycle
    history = {}
    request["context"]["history"] = "large-conversation-marker" * 1000
    if not resumed:
        native.invoke_runtime.side_effect = [
            json.dumps(
                {
                    "status": "succeeded",
                    "runtime_id": "runtime-1",
                    "output": {"messages": ["large-conversation-marker" * 1000]},
                }
            )
        ]
    invoke_with_resume(
        native,
        plan,
        runtime,
        request,
        on_replacement=MagicMock(),
        logical_requests=history,
    )
    assert "large-conversation-marker" not in repr(history)


@pytest.mark.parametrize("provider", ["local", "openshell"])
@pytest.mark.parametrize("outcome", ["saved", "missing", "wrong_target"])
def test_earlier_generation_result_lookup_never_dispatches_work(
    plugin_lifecycle, tmp_path, provider, outcome
):
    from nemo_fabric import FabricRuntimeError
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, _ = plugin_lifecycle
    plan["base_dir"] = str(tmp_path)
    plan["config"]["runtime"]["artifacts"] = "artifacts"
    runtime["environment"] = {"provider": provider, "environment_id": "env-1"}
    completed = {
        "status": "succeeded",
        "runtime_id": "runtime-1",
        "request_id": request["request_id"],
    }
    native.invoke_runtime.side_effect = [json.dumps(completed)]
    history = {}
    invoke_with_resume(
        native,
        plan,
        runtime,
        request,
        on_replacement=MagicMock(),
        logical_requests=history,
    )
    lookup = (
        native.invocation_result_environment
        if provider == "openshell"
        else native.invocation_result
    )
    saved = (
        None
        if outcome == "missing"
        else {**completed, "runtime_id": "wrong"}
        if outcome == "wrong_target"
        else completed
    )
    lookup.return_value = json.dumps(saved)
    replacement = {**runtime, "runtime_id": "runtime-2"}
    if outcome == "saved":
        assert (
            invoke_with_resume(
                native,
                plan,
                replacement,
                request,
                on_replacement=MagicMock(),
                logical_requests=history,
            )
            == completed
        )
    else:
        with pytest.raises(FabricRuntimeError) as caught:
            invoke_with_resume(
                native,
                plan,
                replacement,
                request,
                on_replacement=MagicMock(),
                logical_requests=history,
            )
        assert caught.value.code == (
            "result_unavailable" if outcome == "missing" else "invalid_result_target"
        )
    lookup.assert_called_once_with(
        json.dumps(runtime["environment"])
        if provider == "openshell"
        else str(tmp_path / "artifacts"),
        "agent",
        "runtime-1",
        request["request_id"],
    )
    native.invoke_runtime.assert_called_once()
    native.stop_runtime.assert_not_called()
    native.start_runtime.assert_not_called()
