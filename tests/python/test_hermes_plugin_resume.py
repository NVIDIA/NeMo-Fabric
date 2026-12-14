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
        "invocation_id": "invocation-1",
        "status": "failed",
        "error": {"code": "hermes_plugin_restart_required"},
        "output": {
            "plugin_restart": {"fingerprint": "a" * 64, "before_invocation": False}
        },
    }
    replacement = {
        **runtime,
        "runtime_id": "runtime-2",
        "recovery_warnings": [
            {
                "stage": "start",
                "code": "session_recovery_required",
                "message": "Restore the saved turn",
                "metadata": {
                    "request_id": "request-1",
                    "invocation_id": "invocation-1",
                    "pending_tool_call_ids": [],
                },
            }
        ],
    }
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
    native.start_runtime_in.side_effect = lambda plan, environment: (
        native.start_runtime(plan)
    )
    request = {
        "request_id": "request-1",
        "input": "Install a plugin and perform an external action once",
        "context": {"task": "example"},
    }
    return native, plan, runtime, request, pause


def test_last_dispatch_slot_does_not_stop_the_current_runtime(
    plugin_lifecycle, monkeypatch
):
    from nemo_fabric import _plugin_resume

    native, plan, runtime, request, pause = plugin_lifecycle
    monkeypatch.setattr(_plugin_resume, "MAX_PLUGIN_INVOCATIONS", 1, raising=False)
    adopt = MagicMock()
    attempted, history = set(), {}
    parameters = dict(
        on_replacement=adopt, attempted=attempted, logical_requests=history
    )
    result = _plugin_resume.invoke_with_resume(
        native, plan, runtime, request, **parameters
    )
    assert result["runtime_id"] == runtime["runtime_id"]
    native.invoke_runtime.side_effect = None
    native.invoke_runtime.return_value = json.dumps(pause)
    native.invocation_result.return_value = json.dumps(pause)
    monkeypatch.setattr(_plugin_resume, "MAX_PLUGIN_INVOCATIONS", 32)
    retry = _plugin_resume.invoke_with_resume(
        native, plan, runtime, request, **parameters
    )
    assert retry == result
    assert result["error"]["code"] == "hermes_plugin_restart_loop"
    native.stop_runtime.assert_not_called()
    native.start_runtime_in.assert_not_called()
    adopt.assert_not_called()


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
    assert continuation["request_id"] != request["request_id"]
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
    replacement = json.loads(native.start_runtime.return_value)
    replacement.pop("recovery_warnings")
    native.start_runtime.return_value = json.dumps(replacement)
    native.invoke_runtime.side_effect = [
        json.dumps(pause),
        json.dumps({"status": "succeeded"}),
    ]
    invoke_with_resume(native, plan, runtime, request, on_replacement=MagicMock())
    submitted = json.loads(native.invoke_runtime.call_args.args[2])
    assert submitted.pop("request_id") != request["request_id"]
    assert submitted == {
        key: value for key, value in request.items() if key != "request_id"
    }


@pytest.mark.parametrize(
    "wrong_field, bad_value",
    [
        ("invocation_id", "unrelated-turn"),
        ("pending_tool_call_ids", ["pending-tool"]),
    ],
)
def test_replacement_does_not_acknowledge_unverified_recovery(
    plugin_lifecycle, wrong_field, bad_value
):
    from nemo_fabric import FabricRuntimeError
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, _ = plugin_lifecycle
    replacement = json.loads(native.start_runtime.return_value)
    replacement["recovery_warnings"][0]["metadata"][wrong_field] = bad_value
    native.start_runtime.return_value = json.dumps(replacement)
    with pytest.raises(FabricRuntimeError) as caught:
        invoke_with_resume(native, plan, runtime, request, on_replacement=MagicMock())
    assert caught.value.code == "session_recovery_required"
    native.invoke_runtime.assert_called_once()


def test_explicit_deadline_before_first_plugin_dispatch_has_no_effects(
    plugin_lifecycle, monkeypatch
):
    from nemo_fabric import FabricRuntimeError
    from nemo_fabric import _plugin_resume

    native, plan, runtime, request, _ = plugin_lifecycle
    time_reads = iter([10.0, 12.0])
    monkeypatch.setattr(_plugin_resume, "monotonic", lambda: next(time_reads))

    with pytest.raises(FabricRuntimeError) as caught:
        _plugin_resume.invoke_with_resume(
            native,
            plan,
            runtime,
            request,
            on_replacement=MagicMock(),
            timeout_seconds=1.0,
        )

    assert caught.value.code == "invocation_deadline_elapsed"
    native.invoke_runtime.assert_not_called()


@pytest.mark.parametrize("start_ends", [18.0, 22.0])
def test_replacement_shares_the_original_invocation_deadline(
    plugin_lifecycle, monkeypatch, start_ends
):
    from nemo_fabric import FabricRuntimeError
    from nemo_fabric import _plugin_resume

    native, plan, runtime, request, _ = plugin_lifecycle
    clock = [12.0]
    monkeypatch.setattr(_plugin_resume, "monotonic", lambda: clock[0], raising=False)
    plan["config"]["runtime"]["timeout_seconds"] = 9.0
    replacement = native.start_runtime.return_value

    def start(*_args):
        clock[0] = start_ends
        return replacement

    native.start_runtime_in.side_effect = start
    if start_ends > 21.0:
        with pytest.raises(FabricRuntimeError) as caught:
            _plugin_resume.invoke_with_resume(
                native, plan, runtime, request, on_replacement=MagicMock()
            )
        assert caught.value.code == "timeout"
        native.invoke_runtime.assert_called_once()
    else:
        _plugin_resume.invoke_with_resume(
            native, plan, runtime, request, on_replacement=MagicMock()
        )
        assert native.invoke_runtime.call_args.kwargs == {"timeout_seconds": 3.0}
        assert (
            json.loads(native.invoke_runtime.call_args.args[0])["config"]["runtime"][
                "timeout_seconds"
            ]
            == 9.0
        )


def test_deadline_before_any_turn_dispatch_keeps_the_replacement_usable(
    plugin_lifecycle, monkeypatch
):
    from nemo_fabric import FabricRuntimeError
    from nemo_fabric import _plugin_resume

    native, plan, runtime, request, pause = plugin_lifecycle
    pause["output"]["plugin_restart"]["before_invocation"] = True
    native.invoke_runtime.side_effect = [json.dumps(pause)]
    replacement = json.loads(native.start_runtime.return_value)
    replacement["recovery_warnings"] = []
    plan["config"]["runtime"]["timeout_seconds"] = 2
    clock = [0.0]
    monkeypatch.setattr(_plugin_resume, "monotonic", lambda: clock[0])

    def start(*_args):
        clock[0] = 3.0
        return json.dumps(replacement)

    native.start_runtime_in.side_effect = start
    adopt = MagicMock()
    with pytest.raises(FabricRuntimeError) as caught:
        _plugin_resume.invoke_with_resume(
            native, plan, runtime, request, on_replacement=adopt
        )

    assert caught.value.code == "invocation_deadline_elapsed"
    adopt.assert_called_once()
    native.invoke_runtime.assert_called_once()


def test_continuation_deadline_includes_wait_for_dispatch_lock(
    plugin_lifecycle, monkeypatch
):
    from nemo_fabric import FabricRuntimeError
    from nemo_fabric import _plugin_resume

    native, plan, runtime, request, pause = plugin_lifecycle
    plan["config"]["runtime"]["timeout_seconds"] = 1
    clock = [0.0]
    monkeypatch.setattr(_plugin_resume, "monotonic", lambda: clock[0])
    lock = MagicMock()

    def acquire():
        clock[0] = 2.0

    lock.__enter__.side_effect = acquire
    logical_requests = {}
    with pytest.raises(FabricRuntimeError) as caught:
        _plugin_resume.invoke_with_resume(
            native,
            plan,
            runtime,
            request,
            on_replacement=MagicMock(),
            dispatch_lock=lock,
            logical_requests=logical_requests,
        )

    assert caught.value.code == "timeout"
    native.invoke_runtime.assert_called_once()
    assert (
        logical_requests[("native-session", request["request_id"])]["runtime_id"]
        == (pause["runtime_id"])
    )


@pytest.mark.parametrize(
    "configuration",
    [
        "plugins:\n  enabled: [probe, other]\n",
        "plugins: {enabled: [probe, other]}\n",
        "model: changed\nplugins: {enabled: [probe, other]}\n",
        "plugins: {enabled: [other, probe], disabled: []}\n",
        "plugins: {enabled: [other, probe], entries: {}, host: {}}\n",
    ],
)
@pytest.mark.parametrize("change", ["manifest", "environment"])
def test_startup_configuration_rewrite_does_not_allow_another_restart(
    plugin_lifecycle, tmp_path, monkeypatch, configuration, change
):
    from nemo_fabric._plugin_resume import invoke_with_resume
    from nemo_fabric_adapters.hermes import plugin_environment, plugins

    native, plan, runtime, request, pause = plugin_lifecycle
    plugins.write_native_config(tmp_path, "plugins:\n  enabled: [probe, other]\n")
    directory = tmp_path / "plugins/probe"
    directory.mkdir(parents=True)
    manifest = directory / "plugin.yaml"
    manifest.write_text("name: probe\nversion: '1'\n")
    facts = tmp_path / "installs/probe/facts.json"
    facts.parent.mkdir(parents=True)
    facts.write_text(json.dumps({"packages": {"venv": {"environment": "first"}}}))
    monkeypatch.setattr(
        plugin_environment,
        "inspect_state",
        lambda home, **_: {"plugins": [], "restart_required": True},
    )

    def fingerprint():
        return plugin_environment.PluginMonitor(tmp_path, enabled=True).check()[
            "fingerprint"
        ]

    def invoke(_plan, handle, _request):
        observed = copy.deepcopy(pause)
        observed["runtime_id"] = json.loads(handle)["runtime_id"]
        observed["output"]["plugin_restart"]["fingerprint"] = fingerprint()
        return json.dumps(observed)

    def start(_plan):
        plugins.write_native_config(tmp_path, configuration)
        selected = json.loads(facts.read_text())
        selected["checked_at"] = native.start_runtime.call_count
        facts.write_text(json.dumps(selected, indent=2))
        return json.dumps(
            {**runtime, "runtime_id": f"runtime-{native.start_runtime.call_count + 1}"}
        )

    native.invoke_runtime.side_effect = invoke
    native.start_runtime.side_effect = start
    attempts, replacements = set(), []
    result = invoke_with_resume(
        native,
        plan,
        runtime,
        request,
        on_replacement=lambda plan, handle: replacements.append(handle),
        attempted=attempts,
    )
    assert result["error"]["code"] == "hermes_plugin_restart_loop"
    native.start_runtime_in.assert_called_once()
    native.stop_runtime.assert_called_once()

    if change == "manifest":
        manifest.write_text("name: probe\nversion: '2'\n")
    else:
        facts.write_text(json.dumps({"packages": {"venv": {"environment": "second"}}}))
    changed = copy.deepcopy(pause)
    changed["runtime_id"] = replacements[-1]["runtime_id"]
    changed["output"]["plugin_restart"]["fingerprint"] = fingerprint()
    completed = {"status": "succeeded", "runtime_id": "runtime-3"}
    native.invoke_runtime.side_effect = [json.dumps(changed), json.dumps(completed)]
    result = invoke_with_resume(
        native,
        plan,
        replacements[-1],
        {**request, "request_id": "new-change"},
        on_replacement=lambda plan, handle: replacements.append(handle),
        attempted=attempts,
    )
    assert result == completed
    assert native.start_runtime_in.call_count == 2
    assert native.stop_runtime.call_count == 2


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


@pytest.mark.parametrize("provider", ["local", "openshell"])
def test_replacement_reuses_the_same_prepared_environment(plugin_lifecycle, provider):
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, _ = plugin_lifecycle
    runtime["environment"] = {
        "provider": provider,
        "environment_id": "sandbox-identity",
    }
    native.start_runtime_in.side_effect = None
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

    def stop(*args):
        permitted[0] = False
        return "[]"

    native.stop_runtime.side_effect = stop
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

    def adopt(*args):
        assert lock.locked()

    assert (
        invoke_with_resume(
            native,
            plan,
            runtime,
            request,
            on_replacement=adopt,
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
    first_dispatch, retry_dispatch = native.invoke_runtime.call_args_list[-2:]
    assert json.loads(first_dispatch.args[1])["runtime_id"] == "runtime-2"
    assert json.loads(retry_dispatch.args[1])["runtime_id"] == "runtime-2"
    assert json.loads(first_dispatch.args[2]) == json.loads(retry_dispatch.args[2])
    assert len(reservations) == 1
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
    adopt, cleanup_callback = MagicMock(), MagicMock()
    with pytest.raises(RuntimeError):
        invoke_with_resume(
            native,
            plan,
            runtime,
            request,
            on_replacement=adopt,
            on_cleanup=cleanup_callback,
        )
    adopt.assert_not_called()
    cleanup_callback.assert_called_once()
    assert cleanup_callback.call_args.args[0]["session_ref"] == runtime["session_ref"]
    assert cleanup_callback.call_args.args[1] == cleanup


def test_unconfirmed_replacement_is_reserved_for_cleanup(plugin_lifecycle):
    from nemo_fabric import FabricRuntimeError
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, _ = plugin_lifecycle
    replacement = json.loads(native.start_runtime.return_value)
    replacement["session_ref"]["session_id"] = "wrong-session"
    native.start_runtime.return_value = json.dumps(replacement)
    adopt = MagicMock()
    with pytest.raises(FabricRuntimeError) as caught:
        invoke_with_resume(native, plan, runtime, request, on_replacement=adopt)
    assert caught.value.code == "session_resume_unconfirmed"
    adopt.assert_not_called()
    assert caught.value._fabric_cleanup_runtime_handle == replacement
    assert (
        caught.value._fabric_cleanup_runtime_plan["session_ref"]
        == runtime["session_ref"]
    )
    native.invoke_runtime.assert_called_once()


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


def test_restart_loop_error_survives_lookup_after_a_later_replacement(plugin_lifecycle):
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, pause = plugin_lifecycle
    second = {**runtime, "runtime_id": "runtime-2"}
    repeated = {**pause, "runtime_id": "runtime-2", "invocation_id": "invocation-2"}
    history, attempted = {}, set()

    def invoke(_plan_json, runtime_json, request_json):
        if json.loads(runtime_json)["runtime_id"] == "runtime-1":
            return json.dumps(pause)
        repeated["request_id"] = json.loads(request_json)["request_id"]
        assert repeated["request_id"] != request["request_id"]
        return json.dumps(repeated)

    native.invoke_runtime.side_effect = invoke
    expected = invoke_with_resume(
        native,
        plan,
        runtime,
        request,
        on_replacement=MagicMock(),
        logical_requests=history,
        attempted=attempted,
    )

    assert expected["error"]["code"] == "hermes_plugin_restart_loop"

    def lookup(_root, _agent, runtime_id, request_id):
        assert runtime_id == repeated["runtime_id"]
        assert request_id == repeated["request_id"]
        return json.dumps(repeated)

    native.invocation_result.side_effect = lookup
    actual = invoke_with_resume(
        native,
        plan,
        {**second, "runtime_id": "runtime-3"},
        request,
        on_replacement=MagicMock(),
        logical_requests=history,
        attempted=attempted,
    )
    assert actual == expected
    native.invocation_result.assert_called_once()
    assert native.invoke_runtime.call_count == 2


async def test_one_shot_each_generation_is_finalized_after_its_stop(plugin_lifecycle):
    from nemo_fabric.runtime import _run_native_lifecycle

    native, plan, runtime, request, pause = plugin_lifecycle
    native.start_runtime.side_effect = [
        json.dumps(runtime),
        json.dumps({**runtime, "runtime_id": "runtime-2"}),
    ]
    pending, finalized = set(), {}
    invoke = native.invoke_runtime.side_effect
    responses = iter(invoke)

    def begin(plan_json, handle_json, request_json):
        pending.add(json.loads(handle_json)["runtime_id"])

    def call(plan_json, handle_json, request_json):
        identifier = json.loads(handle_json)["runtime_id"]
        assert identifier in pending, "replacement result exposed before stop"
        return next(responses)

    def save(plan_json, handle_json, result_json):
        identifier = json.loads(handle_json)["runtime_id"]
        pending.remove(identifier)
        finalized[identifier] = json.loads(result_json)

    def stop(plan_json, handle_json):
        assert json.loads(handle_json)["runtime_id"] in pending
        return "[]"

    native._begin_run_result.side_effect = begin
    native._save_run_result.side_effect = save
    native.invoke_runtime.side_effect = call
    native.stop_runtime.side_effect = stop
    result = await _run_native_lifecycle(native, plan, request)
    assert not pending
    assert finalized["runtime-1"] == pause
    assert finalized["runtime-2"] == result


def test_stop_during_replacement_start_does_not_dispatch_continuation(plugin_lifecycle):
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, pause = plugin_lifecycle
    permitted = [True]
    replacement = {**runtime, "runtime_id": "runtime-2"}

    def start(*args):
        permitted[0] = False
        return json.dumps(replacement)

    native.start_runtime_in.side_effect = start
    adopted = MagicMock()
    result = invoke_with_resume(
        native,
        plan,
        runtime,
        request,
        on_replacement=adopted,
        should_resume=lambda: permitted[0],
    )
    assert result == pause
    adopted.assert_called_once_with(
        {**plan, "session_ref": runtime["session_ref"]}, replacement
    )
    native.invoke_runtime.assert_called_once()


def test_large_saved_history_cannot_erase_a_plugin_pause(plugin_lifecycle, monkeypatch):
    from nemo_fabric_adapters.hermes.adapter import HermesRuntime
    from nemo_fabric._plugin_resume import invoke_with_resume

    real_native = pytest.importorskip("nemo_fabric._native")
    native, plan, runtime, request, pause = plugin_lifecycle
    adapter = HermesRuntime()
    adapter._conversation_history = [{"role": "assistant", "content": "x" * 100_000}]
    observation = {"fingerprint": "a" * 64, "plugins": [{"name": "p" * 100_000}]}
    monkeypatch.setattr(adapter, "_plugin_observation", lambda: observation)
    observed = adapter._plugin_restart(before_invocation=False)
    pause.update(
        agent_name="agent",
        harness="hermes",
        adapter_kind="python",
        output=observed.output,
    )
    pause["error"].update(stage="invoke", message="restart")
    limited = json.loads(real_native.finalize_run_result(json.dumps(pause), 4096))
    assert limited["error"]["code"] == "hermes_plugin_restart_required"
    native.invoke_runtime.side_effect = [
        json.dumps(limited),
        json.dumps({"status": "succeeded"}),
    ]
    assert (
        invoke_with_resume(native, plan, runtime, request, on_replacement=MagicMock())[
            "status"
        ]
        == "succeeded"
    )
    pause.update(status="succeeded", error=None, output=adapter._conversation_history)
    rejected = json.loads(real_native.finalize_run_result(json.dumps(pause), 4096))
    assert rejected["error"]["code"] == "response_limit_exceeded"


@pytest.mark.parametrize("phase", ["invoke", "start", "before_invoke"])
async def test_cancelled_one_shot_plugin_turn_does_not_continue(
    plugin_lifecycle, phase
):
    import asyncio
    import threading
    from nemo_fabric.runtime import _run_native_lifecycle

    native, plan, runtime, request, pause = plugin_lifecycle
    native.start_runtime.side_effect = [
        json.dumps(runtime),
        json.dumps({**runtime, "runtime_id": "runtime-2"}),
    ]
    entered, release = threading.Event(), threading.Event()
    selected = {
        "invoke": native.invoke_runtime,
        "start": native.start_runtime_in,
        "before_invoke": native._begin_run_result,
    }[phase]
    original = iter(selected.side_effect) if phase == "invoke" else selected.side_effect

    def block(*args):
        if (
            phase == "before_invoke"
            and json.loads(args[1])["runtime_id"] == "runtime-1"
        ):
            return None
        entered.set()
        assert release.wait(5)
        if phase == "before_invoke":
            return None
        return next(original) if phase == "invoke" else original(*args)

    selected.side_effect = block
    task = asyncio.create_task(_run_native_lifecycle(native, plan, request))
    try:
        async with asyncio.timeout(3):
            while not entered.is_set():
                await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    native.invoke_runtime.assert_called_once()
    assert native.start_runtime_in.call_count == (phase != "invoke")
    assert json.loads(native.stop_runtime.call_args.args[1])["runtime_id"] == (
        "runtime-2" if phase != "invoke" else "runtime-1"
    )

    for call in native._save_run_result.call_args_list:
        assert (
            json.loads(call.args[1])["runtime_id"]
            == json.loads(call.args[2])["runtime_id"]
        )
    if phase == "before_invoke":
        native._finish_failed_run_result.assert_called_once()
        assert (
            json.loads(native._finish_failed_run_result.call_args.args[1])["runtime_id"]
            == "runtime-2"
        )
    else:
        native._finish_failed_run_result.assert_not_called()


def test_budget_rejection_preserves_the_verified_restart_control(plugin_lifecycle):
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, pause = plugin_lifecycle
    marker = pause["output"]["plugin_restart"]
    pause.update(
        output=None,
        error={
            "code": "response_limit_exceeded",
            "metadata": {
                "limit": "max_response_bytes",
                "asset": "RunResult",
                "hermes_plugin_restart": marker,
            },
        },
    )
    native.invoke_runtime.side_effect = [
        json.dumps(pause),
        json.dumps({"status": "succeeded"}),
    ]
    assert (
        invoke_with_resume(native, plan, runtime, request, on_replacement=MagicMock())[
            "status"
        ]
        == "succeeded"
    )
    native.start_runtime_in.assert_called_once()


@pytest.mark.parametrize("provider", ["local", "openshell"])
def test_historical_lookup_failures_are_safe_result_rejections(
    plugin_lifecycle, provider
):
    from nemo_fabric._plugin_resume import invoke_with_resume
    from nemo_fabric import FabricRuntimeError

    native, plan, runtime, request, pause = plugin_lifecycle
    runtime["environment"]["provider"] = provider
    history = {}
    native.invoke_runtime.side_effect = None
    native.invoke_runtime.return_value = json.dumps(
        {**pause, "status": "succeeded", "error": None, "output": {}}
    )
    invoke_with_resume(
        native,
        plan,
        runtime,
        request,
        on_replacement=MagicMock(),
        logical_requests=history,
    )
    runtime = {**runtime, "runtime_id": "runtime-2"}
    failure = FabricRuntimeError(
        "private storage detail", stage="result", code="result_storage_failed"
    )
    native.invocation_result.side_effect = failure
    native.invocation_result_environment.side_effect = failure
    with pytest.raises(FabricRuntimeError) as caught:
        invoke_with_resume(
            native,
            plan,
            runtime,
            request,
            on_replacement=MagicMock(),
            logical_requests=history,
        )
    assert caught.value.code == "result_unavailable"
    assert caught.value.stage == "result"
    assert "private storage detail" not in str(caught.value)
    if provider == "local":
        native.invocation_result.assert_called_once()
        native.invocation_result_environment.assert_not_called()
    else:
        native.invocation_result_environment.assert_called_once()
        native.invocation_result.assert_not_called()
    native.invoke_runtime.assert_called_once()


async def test_one_shot_old_pause_retains_its_shutdown_events(plugin_lifecycle):
    from nemo_fabric.runtime import _run_native_lifecycle

    native, plan, runtime, request, pause = plugin_lifecycle
    native.start_runtime.side_effect = [
        json.dumps(runtime),
        json.dumps({**runtime, "runtime_id": "runtime-2"}),
    ]

    def stop(plan_json, handle_json):
        identifier = json.loads(handle_json)["runtime_id"]
        return json.dumps(
            [
                {
                    "event_id": "stop-" + identifier,
                    "timestamp_millis": 0,
                    "kind": "stop",
                    "message": "stopped",
                }
            ]
        )

    native.stop_runtime.side_effect = stop
    await _run_native_lifecycle(native, plan, request)
    saved = {
        json.loads(call.args[1])["runtime_id"]: json.loads(call.args[2])
        for call in native._save_run_result.call_args_list
    }
    assert saved["runtime-1"]["events"][0]["event_id"] == "stop-runtime-1"
    assert saved["runtime-2"]["events"][0]["event_id"] == "stop-runtime-2"


async def test_cancelled_one_shot_retains_events_from_its_confirmed_stop(
    plugin_lifecycle,
):
    import asyncio
    import threading
    from nemo_fabric.runtime import _run_native_lifecycle

    native, plan, runtime, request, pause = plugin_lifecycle
    native.start_runtime.return_value = json.dumps(runtime)
    entered, release = threading.Event(), threading.Event()
    event = {
        "event_id": "confirmed-stop",
        "timestamp_millis": 0,
        "kind": "stop",
        "message": "stopped",
    }

    def stop(*args):
        if native.stop_runtime.call_count == 1:
            entered.set()
            assert release.wait(5)
            return json.dumps([event])
        return "[]"

    native.stop_runtime.side_effect = stop
    task = asyncio.create_task(_run_native_lifecycle(native, plan, request))
    try:
        async with asyncio.timeout(3):
            while not entered.is_set():
                await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    saved = json.loads(native._save_run_result.call_args.args[2])
    assert event in saved["events"]
    native.start_runtime_in.assert_not_called()


@pytest.mark.parametrize(
    "unsafe",
    [
        "keep_state",
        "capability",
        "sdk",
        "inspection",
        "session_ref",
        "adapter",
        "marker",
    ],
)
def test_budget_control_cannot_bypass_restart_prerequisites(plugin_lifecycle, unsafe):
    from nemo_fabric._plugin_resume import invoke_with_resume

    native, plan, runtime, request, pause = plugin_lifecycle
    marker = pause["output"]["plugin_restart"]
    pause.update(
        output=None,
        error={
            "code": "response_limit_exceeded",
            "metadata": {
                "limit": "max_response_bytes",
                "asset": "RunResult",
                "hermes_plugin_restart": marker,
            },
        },
    )
    if unsafe == "keep_state":
        plan["config"]["runtime"]["keep_state"] = False
    elif unsafe == "capability":
        plan["capabilities"]["session_resume"] = False
    elif unsafe == "sdk":
        plan["config"]["harness"]["settings"] = {"sdk": {"enabled": False}}
    elif unsafe == "inspection":
        plan["config"]["harness"]["settings"] = {"plugins": {"auto_inspect": False}}
    elif unsafe == "session_ref":
        runtime.pop("session_ref")
    elif unsafe == "adapter":
        runtime["adapter_id"] = "other.adapter"
    else:
        marker["fingerprint"] = "unverified"
    native.invoke_runtime.side_effect = [json.dumps(pause)]
    assert (
        invoke_with_resume(native, plan, runtime, request, on_replacement=MagicMock())
        == pause
    )
    native.stop_runtime.assert_not_called()
    native.start_runtime_in.assert_not_called()


def test_cancellation_during_deadline_calculation_prevents_dispatch(
    plugin_lifecycle, monkeypatch
):
    from nemo_fabric import _plugin_resume

    native, plan, runtime, request, pause = plugin_lifecycle
    plan["config"]["runtime"]["timeout_seconds"] = 30
    cancelled = False
    replacement_clock_reads = 0

    def clock():
        nonlocal cancelled, replacement_clock_reads
        if native.start_runtime_in.called:
            replacement_clock_reads += 1
            cancelled = replacement_clock_reads >= 2
        return 0

    monkeypatch.setattr(_plugin_resume, "monotonic", clock)
    result = _plugin_resume.invoke_with_resume(
        native,
        plan,
        runtime,
        request,
        on_replacement=MagicMock(),
        should_resume=lambda: not cancelled,
    )

    assert result == pause
    assert cancelled
    native.start_runtime_in.assert_called_once()
    native.invoke_runtime.assert_called_once()
