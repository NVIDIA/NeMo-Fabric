# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multiple sandbox runtimes and direct delegation to the existing SDK."""

import asyncio

import pytest
from nemo_fabric import FabricConfigError, FabricStateError, RunRequest, RuntimeStatus
from nemo_fabric.errors import FabricRuntimeError
from nemo_fabric.runtime_server.protocol import ProtocolError


@pytest.mark.parametrize("operation", ["validate", "prepare", "configure", "serve"])
async def test_non_runtime_commands_cannot_mutate_runtime(
    host, host_request, mock_fabric, operation
):
    response = await host.handle(host_request(operation))
    assert response["status"] == "failed"
    assert response["error"]["effects"] == "none"
    mock_fabric.start_runtime.assert_not_awaited()


async def test_start_delegates_to_existing_sdk(
    host, host_request, mock_fabric, config, mock_runtime
):
    response = await host.handle(host_request("start"))
    assert response["status"] == "succeeded"
    assert response["result"] == mock_runtime.handle.to_mapping()
    args, kwargs = mock_fabric.start_runtime.call_args
    assert args[0].to_mapping()["metadata"]["name"] == config["metadata"]["name"]
    assert kwargs == {"base_dir": host.directory}
    mock_fabric.start_runtime.assert_awaited_once()


@pytest.mark.parametrize("previously_used", [False, True])
async def test_capacity_rejection_preserves_server_ownership_and_fixed_diagnostics(
    host, host_request, mock_fabric, runtime_factory, previously_used
):
    if previously_used:
        assert (await host.handle(host_request("start")))["status"] == "succeeded"
    mock_fabric.start_runtime.side_effect = FabricStateError(
        "TEST_ONLY_PRIVATE", stage="start", code="runtime_limit_reached"
    )
    response = await host.handle(host_request("start"))
    assert response["error"]["code"] == "runtime_limit_reached"
    assert response["error"]["effects"] == "none"
    assert response["changed"] is False
    assert not host.start_uncertain
    assert host.has_used_runtime is previously_used
    assert "TEST_ONLY_PRIVATE" not in str(response)
    mock_fabric.start_runtime.side_effect = None
    mock_fabric.start_runtime.return_value = runtime_factory("replacement")
    assert (await host.handle(host_request("start")))["status"] == "succeeded"


@pytest.mark.parametrize(
    "field", ["expected_descriptor_fingerprint", "expected_generation", "surprise"]
)
async def test_extra_start_fields_have_no_effects(
    host, host_request, mock_fabric, field
):
    rejected = await host.handle(host_request("start", **{field: "PRIVATE"}))
    assert rejected["error"]["code"] == "invalid_request"
    assert rejected["error"]["effects"] == "none"
    assert rejected["changed"] is False
    assert not host.has_used_runtime
    mock_fabric.start_runtime.assert_not_awaited()


async def test_multiple_runtime_ids_are_independently_routed(
    host, host_request, mock_fabric, mock_runtime, runtime_factory
):
    second = runtime_factory("runtime-2")
    third = runtime_factory("runtime-3")
    mock_fabric.start_runtime.side_effect = [mock_runtime, second, third]

    first_started = await host.handle(host_request("start"))
    second_started = await host.handle(host_request("start"))
    assert first_started["status"] == second_started["status"] == "succeeded"
    assert set(host.runtimes) == {"runtime-1", "runtime-2"}

    for runtime in (mock_runtime, second):
        invoked = await host.handle(
            host_request("invoke", runtime_id=runtime.runtime_id, input={})
        )
        assert invoked["status"] == "succeeded"
        assert invoked["result"]["runtime_id"] == runtime.runtime_id

    stopped = await host.handle(host_request("stop", runtime_id="runtime-1"))
    assert stopped["status"] == "succeeded"
    assert host.runtimes["runtime-1"].runtime is None
    assert (
        await host.handle(host_request("invoke", runtime_id="runtime-2", input={}))
    )["status"] == "succeeded"

    third_started = await host.handle(host_request("start"))
    assert third_started["status"] == "succeeded"
    assert third_started["result"]["runtime_id"] == "runtime-3"
    assert mock_fabric.start_runtime.await_count == 3
    mock_runtime.stop.assert_awaited_once_with()
    second.stop.assert_not_awaited()


async def test_invocation_on_one_runtime_does_not_block_another(
    host, host_request, mock_fabric, mock_runtime, runtime_factory
):
    second = runtime_factory("runtime-2")
    mock_fabric.start_runtime.side_effect = [mock_runtime, second]
    await host.handle(host_request("start"))
    await host.handle(host_request("start"))

    entered, release = asyncio.Event(), asyncio.Event()

    async def slow_invoke(**kwargs):
        entered.set()
        await release.wait()
        return mock_runtime.invoke.return_value

    mock_runtime.invoke.side_effect = slow_invoke
    first_invocation = asyncio.create_task(
        host.handle(host_request("invoke", runtime_id="runtime-1", input={}))
    )
    await entered.wait()
    try:
        second_invocation = await asyncio.wait_for(
            host.handle(host_request("invoke", runtime_id="runtime-2", input={})),
            0.5,
        )
        assert second_invocation["status"] == "succeeded"
        stopped = await asyncio.wait_for(
            host.handle(host_request("stop", runtime_id="runtime-2")), 0.5
        )
        assert stopped["status"] == "succeeded"
        mock_runtime.stop.assert_not_awaited()
    finally:
        release.set()
    assert (await first_invocation)["status"] == "succeeded"


async def test_competing_starts_are_serialized_and_both_succeed(
    host, host_request, mock_fabric, mock_runtime, runtime_factory
):
    entered, release = asyncio.Event(), asyncio.Event()
    second_runtime = runtime_factory("runtime-2")
    calls = 0

    async def start(*args, **kwargs):
        nonlocal calls
        calls += 1
        runtime = mock_runtime if calls == 1 else second_runtime
        if calls == 1:
            entered.set()
            await release.wait()
        return runtime

    mock_fabric.start_runtime.side_effect = start
    first = asyncio.create_task(host.handle(host_request("start")))
    await entered.wait()
    second = asyncio.create_task(host.handle(host_request("start")))
    await asyncio.sleep(0)
    assert not second.done()
    release.set()
    assert (await first)["status"] == "succeeded"
    assert (await second)["status"] == "succeeded"
    assert mock_fabric.start_runtime.await_count == 2
    assert set(host.runtimes) == {"runtime-1", "runtime-2"}


async def test_invalid_configuration_does_not_consume_lifecycle(
    host, host_request, mock_fabric
):
    response = await host.handle(
        host_request(
            "start", config={"metadata": {"name": "researcher"}, "harness": {}}
        )
    )
    assert response["error"]["code"] == "validation_failed"
    assert response["error"]["effects"] == "none"
    assert not host.has_used_runtime
    mock_fabric.start_runtime.assert_not_awaited()


@pytest.mark.parametrize("code", ["invalid_config", "adapter_capability_unverified"])
async def test_sdk_preflight_rejection_does_not_consume_lifecycle(
    host, host_request, mock_fabric, code
):
    mock_fabric.start_runtime.side_effect = FabricConfigError("PRIVATE", code=code)
    response = await host.handle(host_request("start"))
    assert response["error"]["code"] == (
        "validation_unavailable"
        if code == "adapter_capability_unverified"
        else "validation_failed"
    )
    assert response["error"]["effects"] == "none"
    assert not host.has_used_runtime
    assert "PRIVATE" not in str(response)


async def test_storage_preflight_refusal_allows_a_later_start(
    host, host_request, mock_fabric, runtime_factory
):
    mock_fabric.start_runtime.side_effect = FabricRuntimeError(
        "PRIVATE storage path", stage="start", code="invocation_storage_unavailable"
    )
    rejected = await host.handle(host_request("start"))
    assert rejected["error"]["code"] == "invocation_storage_unavailable"
    assert rejected["error"]["effects"] == "none"
    assert not host.has_used_runtime
    assert not host.start_uncertain
    assert "PRIVATE" not in str(rejected)
    mock_fabric.start_runtime.side_effect = None
    mock_fabric.start_runtime.return_value = runtime_factory(
        "runtime-after-storage-fix"
    )
    accepted = await host.handle(host_request("start"))
    assert accepted["status"] == "succeeded"
    assert mock_fabric.start_runtime.await_count == 2


FAILURE_MESSAGES = {
    "start": "Fabric could not establish an active runtime.",
    "invoke": "Fabric did not report a successful invocation.",
    "stop": "Fabric could not complete the stop operation.",
}


async def fail_operation(
    host, host_request, mock_fabric, mock_runtime, operation, error
):
    if operation == "start":
        mock_fabric.start_runtime.side_effect = error
        return await host.handle(host_request("start"))
    await host.handle(host_request("start"))
    getattr(mock_runtime, operation).side_effect = error
    fields = {"input": {}} if operation == "invoke" else {}
    return await host.handle(host_request(operation, **fields))


@pytest.mark.parametrize("operation", ["start", "invoke", "stop"])
async def test_failed_operation_names_the_runtime_error_code_without_its_message(
    host, host_request, mock_fabric, mock_runtime, operation
):
    error = FabricRuntimeError(
        f"adapter lifecycle {operation} failed: PRIVATE",
        stage=operation,
        code="openclaw_gateway_start_timeout",
    )
    response = await fail_operation(
        host, host_request, mock_fabric, mock_runtime, operation, error
    )
    assert response["error"]["code"] == f"{operation}_failed"
    assert response["error"]["message"] == (
        f"{FAILURE_MESSAGES[operation]} Cause: openclaw_gateway_start_timeout."
    )
    assert "PRIVATE" not in str(response)


@pytest.mark.parametrize("operation", ["start", "invoke", "stop"])
@pytest.mark.parametrize("code", ["PRIVATE value", "x" * 65])
async def test_failed_operation_omits_a_cause_that_is_not_an_identifier(
    host, host_request, mock_fabric, mock_runtime, operation, code
):
    error = FabricRuntimeError("failed", stage=operation, code=code)
    response = await fail_operation(
        host, host_request, mock_fabric, mock_runtime, operation, error
    )
    assert response["error"]["code"] == f"{operation}_failed"
    assert response["error"]["message"] == FAILURE_MESSAGES[operation]
    assert "PRIVATE" not in str(response)


@pytest.mark.parametrize("retryable", [True, False])
async def test_cleaned_up_start_failure_keeps_its_code_and_allows_a_retry(
    host, host_request, mock_fabric, runtime_factory, retryable
):
    # Fabric stopped the adapter host and its children, so nothing is running,
    # but the harness may already have served a turn or changed retained state.
    mock_fabric.start_runtime.side_effect = FabricRuntimeError(
        "PRIVATE channel detail",
        stage="start",
        code="openclaw_channel_start_timeout",
        retryable=retryable,
    )
    rejected = await host.handle(host_request("start"))
    assert rejected["error"]["code"] == "start_failed"
    assert rejected["error"]["effects"] == "unknown"
    assert rejected["error"]["details"] == {
        "cause_code": "openclaw_channel_start_timeout",
        "retryable": retryable,
    }
    assert rejected["changed"] is None
    assert host.has_used_runtime
    assert not host.start_uncertain
    assert "PRIVATE" not in str(rejected)
    mock_fabric.start_runtime.side_effect = None
    mock_fabric.start_runtime.return_value = runtime_factory("runtime-after-retry")
    assert (await host.handle(host_request("start")))["status"] == "succeeded"


async def test_start_with_unconfirmed_cleanup_stays_uncertain(
    host, host_request, mock_fabric
):
    mock_fabric.start_runtime.side_effect = FabricRuntimeError(
        "PRIVATE", stage="start", code="cleanup_unconfirmed"
    )
    response = await host.handle(host_request("start"))
    assert response["error"]["code"] == "start_failed"
    assert response["error"]["effects"] == "unknown"
    assert "details" not in response["error"]
    assert (await host.handle(host_request("start")))["error"][
        "code"
    ] == "start_uncertain"


async def test_uncertain_start_consumes_lifecycle_without_replay(
    host, host_request, mock_fabric
):
    mock_fabric.start_runtime.side_effect = RuntimeError("PRIVATE")
    response = await host.handle(host_request("start"))
    assert response["error"]["code"] == "start_failed"
    assert response["error"]["effects"] == "unknown"
    assert response["changed"] is None
    assert "PRIVATE" not in str(response)
    assert (await host.handle(host_request("start")))["error"][
        "code"
    ] == "start_uncertain"
    mock_fabric.start_runtime.assert_awaited_once()


async def test_stop_keeps_data_and_is_idempotent(host, host_request, mock_runtime):
    retained = host.directory / "retained"
    retained.write_text("KEEP")
    await host.handle(host_request("start"))
    response = await host.handle(host_request("stop"))
    assert response["status"] == "succeeded"
    assert response["changed"] is True
    assert response["result"] is None
    repeated = await host.handle(host_request("stop"))
    assert repeated["status"] == "succeeded"
    assert repeated["changed"] is False
    mock_runtime.stop.assert_awaited_once_with()
    assert retained.read_text() == "KEEP"
    assert (await host.handle(host_request("invoke", input={})))["error"][
        "code"
    ] == "runtime_unavailable"


async def test_failed_stop_keeps_ownership_and_allows_distinct_runtime(
    host, host_request, mock_runtime, mock_fabric, runtime_factory
):
    await host.handle(host_request("start"))
    mock_runtime.stop.side_effect = RuntimeError("PRIVATE")
    response = await host.handle(host_request("stop"))
    assert response["error"]["code"] == "stop_failed"
    assert response["error"]["effects"] == "unknown"
    assert response["changed"] is None
    assert "PRIVATE" not in str(response)
    assert host.runtimes["runtime-1"].runtime is mock_runtime
    assert host.runtimes["runtime-1"].state == "unknown"
    replacement = runtime_factory("runtime-2", agent="independent")
    mock_fabric.start_runtime.return_value = replacement
    config = {
        "metadata": {"name": "independent"},
        "harness": {"adapter_id": "test.host"},
    }
    assert (
        await host.handle(host_request("start", agent="independent", config=config))
    )["status"] == "succeeded"
    assert mock_fabric.start_runtime.await_count == 2


async def test_invoke_preserves_normalized_result_without_replay(
    host, host_request, mock_runtime
):
    await host.handle(host_request("start"))
    response = await host.handle(host_request("invoke", input={"prompt": "review"}))
    assert response["status"] == "succeeded"
    assert response["changed"] is None
    assert (
        response["result"] == mock_runtime.invoke.return_value.to_mapping.return_value
    )
    mock_runtime.invoke.assert_awaited_once_with(input={"prompt": "review"})


async def test_full_request_is_forwarded_to_the_sdk(host, host_request, mock_runtime):
    await host.handle(host_request("start"))
    request = RunRequest(
        input={"prompt": "review"},
        request_id="caller-request",
        relay_session_root="00000000-0000-4000-8000-000000000042",
        context={"review_tag": "cedar-4827"},
        overrides={"agent": {"max_turns": 4}},
    )
    response = await host.handle(host_request("invoke", request=request.to_mapping()))
    assert response["status"] == "succeeded"
    mock_runtime.invoke.assert_awaited_once_with(request=request)


@pytest.mark.parametrize(
    "fields",
    [
        {"runtime_id": "other"},
        {"agent": "other"},
        {"input": float("nan")},
        {"request": []},
    ],
)
async def test_invalid_invoke_cannot_reach_sdk(
    host, host_request, mock_runtime, fields
):
    await host.handle(host_request("start"))
    response = await host.handle(host_request("invoke", **{"input": {}, **fields}))
    assert response["status"] in ("failed", "unsupported")
    assert response["error"]["effects"] == "none"
    mock_runtime.invoke.assert_not_awaited()


async def test_wrong_stop_identity_cannot_reach_sdk(host, host_request, mock_runtime):
    await host.handle(host_request("start"))
    for fields in ({"runtime_id": "other"}, {"agent": "other"}):
        response = await host.handle(host_request("stop", **fields))
        assert response["error"]["effects"] == "none"
    mock_runtime.stop.assert_not_awaited()


async def test_failed_native_result_retains_error_and_null_output(
    host, host_request, mock_runtime
):
    await host.handle(host_request("start"))
    native = {"status": "failed", "output": None, "error": {"code": "timeout"}}
    mock_runtime.invoke.return_value.to_mapping.return_value = native
    response = await host.handle(host_request("invoke", input={}))
    assert response["error"] is None
    assert response["status"] == "succeeded"
    assert response["result"] == native
    mock_runtime.invoke.assert_awaited_once()


async def test_non_active_returned_runtime_is_owned_for_stop(
    host, host_request, mock_runtime, mock_fabric, runtime_factory
):
    mock_runtime.status = RuntimeStatus.FAILED
    next_runtime = runtime_factory("runtime-2")
    mock_fabric.start_runtime.side_effect = [mock_runtime, next_runtime]
    response = await host.handle(host_request("start"))
    assert response["error"]["code"] == "start_failed"
    assert response["result"] == {"runtime_id": "runtime-1"}
    assert host.runtimes["runtime-1"].runtime is mock_runtime
    assert (
        await host.handle(
            host_request("stop", runtime_id=response["result"]["runtime_id"])
        )
    )["status"] == "succeeded"
    mock_runtime.stop.assert_awaited_once_with()
    assert host.runtimes["runtime-1"].runtime is None
    next_response = await host.handle(host_request("start"))
    assert next_response["status"] == "succeeded"
    assert next_response["result"]["runtime_id"] == "runtime-2"


async def test_stop_does_not_wait_for_the_invocation_lock(
    host, host_request, mock_runtime
):
    await host.handle(host_request("start"))
    entered, release = asyncio.Event(), asyncio.Event()
    native = mock_runtime.invoke.return_value

    async def invoke(**kwargs):
        entered.set()
        await release.wait()
        return native

    mock_runtime.invoke.side_effect = invoke
    first = asyncio.create_task(host.handle(host_request("invoke", input={})))
    await entered.wait()
    second = asyncio.create_task(host.handle(host_request("stop")))
    await asyncio.sleep(0)
    mock_runtime.stop.assert_awaited_once()
    release.set()
    assert (await first)["status"] == "succeeded"
    assert (await second)["status"] == "succeeded"
    mock_runtime.stop.assert_awaited_once_with()


async def test_busy_shutdown_defers_to_sandbox_supervisor(
    host, host_request, mock_runtime
):
    await host.handle(host_request("start"))
    entered, release = asyncio.Event(), asyncio.Event()
    native = mock_runtime.invoke.return_value

    async def invoke(**kwargs):
        entered.set()
        await release.wait()
        return native

    mock_runtime.invoke.side_effect = invoke
    task = asyncio.create_task(host.handle(host_request("invoke", input={})))
    await entered.wait()
    try:
        with pytest.raises(ProtocolError) as caught:
            await asyncio.wait_for(host.shutdown(), 0.5)
        assert caught.value.code == "runtime_busy"
        assert (await host.handle(host_request("stop")))["error"][
            "code"
        ] == "host_stopping"
        mock_runtime.stop.assert_not_awaited()
    finally:
        release.set()
        await task


async def test_failed_shutdown_rejects_work(host, host_request, mock_runtime):
    await host.handle(host_request("start"))
    mock_runtime.stop.side_effect = RuntimeError("PRIVATE")
    with pytest.raises(ProtocolError) as caught:
        await host.shutdown()
    assert caught.value.code == "cleanup_unconfirmed"
    assert (await host.handle(host_request("invoke", input={})))["error"][
        "code"
    ] == "host_stopping"
    assert host.has_used_runtime


async def test_shutdown_attempts_all_runtimes_after_a_stop_failure(
    host, host_request, mock_fabric, mock_runtime, runtime_factory
):
    second = runtime_factory("runtime-2")
    mock_fabric.start_runtime.side_effect = [mock_runtime, second]
    await host.handle(host_request("start"))
    await host.handle(host_request("start"))
    mock_runtime.stop.side_effect = RuntimeError("PRIVATE")

    with pytest.raises(ProtocolError) as caught:
        await host.shutdown()

    assert caught.value.code == "cleanup_unconfirmed"
    mock_runtime.stop.assert_awaited_once_with()
    second.stop.assert_awaited_once_with()
    assert host.runtimes["runtime-1"].state == "unknown"
    assert host.runtimes["runtime-1"].runtime is mock_runtime
    assert host.runtimes["runtime-2"].state == "stopped"
    assert host.runtimes["runtime-2"].runtime is None


async def test_stopped_runtime_records_are_bounded(
    host, host_request, mock_fabric, runtime_factory
):
    for index in range(130):
        runtime = runtime_factory(f"runtime-{index}")
        mock_fabric.start_runtime.return_value = runtime
        started = await host.handle(host_request("start"))
        runtime_id = started["result"]["runtime_id"]
        stopped = await host.handle(host_request("stop", runtime_id=runtime_id))
        assert stopped["status"] == "succeeded"

    assert len(host.runtimes) == 128
    assert "runtime-0" not in host.runtimes
    assert "runtime-129" in host.runtimes
    assert (await host.handle(host_request("stop", runtime_id="runtime-129")))[
        "status"
    ] == "succeeded"


@pytest.mark.parametrize("owner", ["adapter", "fabric_runtime"])
async def test_native_invocation_deadline_keeps_timeout_reason(
    host, host_request, mock_runtime, owner
):
    from nemo_fabric import FabricRuntimeError

    await host.handle(host_request("start"))
    details = {
        "owner": owner,
        "timeout_seconds": 0.25,
        "deadline_millis": 12345,
        "cause_code": "kiro_prompt_timeout",
        "native_code": "acp_prompt_timeout",
    }
    mock_runtime.invoke.side_effect = FabricRuntimeError(
        "PRIVATE",
        stage="invoke",
        code="timeout",
        details={**details, "private": "PRIVATE"},
    )
    response = await host.handle(host_request("invoke", input="wait"))
    assert response["error"]["code"] == "timeout"
    assert response["error"]["stage"] == "invoke"
    assert response["error"]["effects"] == "unknown"
    assert response["error"]["details"] == details
    from nemo_fabric.runtime_server.protocol import validate_response

    validate_response(response, "invoke")
    assert response["error"]["details"] == details
    assert "PRIVATE" not in str(response)


async def test_busy_stop_reaches_sdk_before_invocation_finishes(
    host, host_request, mock_runtime
):
    await host.handle(host_request("start"))
    entered, release = asyncio.Event(), asyncio.Event()
    native = mock_runtime.invoke.return_value

    async def invoke(**kwargs):
        entered.set()
        await release.wait()
        return native

    async def stop():
        release.set()

    mock_runtime.invoke.side_effect = invoke
    mock_runtime.stop.side_effect = stop
    task = asyncio.create_task(host.handle(host_request("invoke", input={})))
    await entered.wait()
    try:
        response = await asyncio.wait_for(host.handle(host_request("stop")), 0.5)
        assert response["status"] == "succeeded"
        mock_runtime.stop.assert_awaited_once()
    finally:
        release.set()
        await task


async def test_shutdown_waits_for_a_pending_stop(host, host_request, mock_runtime):
    await host.handle(host_request("start"))
    entered, release = asyncio.Event(), asyncio.Event()

    async def stop():
        if entered.is_set():
            raise FabricStateError("shutdown is already in progress")
        entered.set()
        await release.wait()

    mock_runtime.stop.side_effect = stop
    stopping = asyncio.create_task(host.handle(host_request("stop")))
    await entered.wait()
    shutdown = asyncio.create_task(host.shutdown())
    try:
        async with asyncio.timeout(1):
            while not host.shutting_down:
                await asyncio.sleep(0)
        assert not shutdown.done()
        release.set()
        assert (await stopping)["status"] == "succeeded"
        await shutdown
        mock_runtime.stop.assert_awaited_once()
    finally:
        release.set()
        await asyncio.gather(stopping, shutdown, return_exceptions=True)


async def test_unconfirmed_stop_blocks_replacement_but_not_other_agents(
    host, host_request, mock_runtime, mock_fabric, runtime_factory, config
):
    await host.handle(host_request("start"))
    mock_runtime.stop.side_effect = RuntimeError("PRIVATE shutdown detail")
    assert (await host.handle(host_request("stop")))["error"]["code"] == "stop_failed"
    rejected = await host.handle(host_request("start"))
    assert rejected["error"]["code"] == "cleanup_unconfirmed"
    assert "PRIVATE" not in str(rejected)
    mock_fabric.start_runtime.assert_awaited_once()
    mock_fabric.start_runtime.return_value = runtime_factory(
        "independent", agent="other"
    )
    other_config = {**config, "metadata": {"name": "other"}}
    assert (
        await host.handle(host_request("start", agent="other", config=other_config))
    )["status"] == "succeeded"
    mock_runtime.stop.side_effect = None
    assert (await host.handle(host_request("stop")))["status"] == "succeeded"
