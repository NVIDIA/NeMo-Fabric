# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the built native lifecycle against a loopback ingestion endpoint."""

import json
import os
import queue
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from _utils.configs import hermes_shim_config
from nemo_fabric import Fabric, FabricRuntimeError, RunRequest, TelemetryConfig


@pytest.fixture(name="receiver")
def receiver_fixture():
    received = queue.Queue()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.put((self.path, payload))
            # Reporting failures must never change the operation or trigger retries.
            self.send_response(503)
            self.end_headers()

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        os.environ["NEMO_FABRIC_USAGE_ENDPOINT"] = (
            f"http://127.0.0.1:{server.server_port}"
        )
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield received
        finally:
            server.shutdown()
            thread.join()


def read_operations(receiver, operations):
    parameters = []
    for operation in operations:
        path, payload = receiver.get(timeout=5)
        assert path == "/v1.1/events/json"
        assert payload["eventSchemaVer"] == "1.14"
        assert (
            payload["userId"]
            == payload["sessionId"]
            == payload["deviceId"]
            == "undefined"
        )
        assert "PRIVATE" not in json.dumps(payload)
        (event,) = payload["events"]
        assert event["name"] == "fabric_lifecycle_event"
        fields = event["parameters"]
        assert fields == {
            "nemoSource": "fabric",
            "operation": operation,
            "durationMs": fields["durationMs"],
            "fabricVersion": payload["clientVer"],
            "taskStatus": fields["taskStatus"],
            "errorCategory": fields["errorCategory"],
            "adapter": "other",
            "environment": "local",
        }
        assert fields["durationMs"] >= 0
        parameters.append((fields["taskStatus"], fields["errorCategory"]))
    assert receiver.empty()
    return parameters


@pytest.mark.parametrize("value", [1, 0, "true", "false", None])
def test_usage_requires_an_explicit_boolean(value):
    with pytest.raises(ValueError):
        TelemetryConfig.from_mapping({"usage_enabled": value})


def test_providers_do_not_opt_in():
    config = TelemetryConfig().enable_relay().enable_native()
    assert config.usage_enabled is False
    assert "usage_enabled" not in config.to_mapping()


async def test_usage_is_per_plan_and_does_not_affect_results(
    receiver, blocking_adapter_config, tmp_path
):
    (tmp_path / "release").touch()
    client = Fabric()
    config = blocking_adapter_config
    os.environ["NEMO_TELEMETRY_ENABLED"] = "true"
    for telemetry in (
        None,
        TelemetryConfig(usage_enabled=False),
        TelemetryConfig(usage_enabled=True),
    ):
        config.telemetry = telemetry
        plan = client.plan(config, base_dir=tmp_path)
        assert plan.config.telemetry.usage_enabled is (
            telemetry is not None and telemetry.usage_enabled
        )
        assert "usage_enabled" not in json.dumps(plan.to_mapping()["agent_config"])
        result = await client.run(config, base_dir=tmp_path, input="PRIVATE prompt")
        assert result.status == "succeeded"
    # The enabled lifecycle also acts as an ordering barrier for the disabled runs.
    assert (
        read_operations(receiver, ["start", "invoke", "stop"])
        == [("success", "none")] * 3
    )


async def test_streams_and_regular_calls_count_once(receiver, hermes_shim_agent_dir):
    config = hermes_shim_config()
    config.telemetry = TelemetryConfig(usage_enabled=True)
    async with await Fabric().start_runtime(
        config, base_dir=hermes_shim_agent_dir
    ) as runtime:
        await runtime.invoke(input="PRIVATE input")
        stream = runtime.invoke_openai_stream(input="PRIVATE streaming")
        assert len([chunk async for chunk in stream]) > 1
        assert (await stream.result()).status == "succeeded"
    assert (
        read_operations(receiver, ["start", "invoke", "invoke", "stop"])
        == [("success", "none")] * 4
    )


async def test_invocation_failure_preserves_cleanup_and_privacy(
    receiver, hermes_shim_agent_dir
):
    config = hermes_shim_config()
    config.telemetry = TelemetryConfig(usage_enabled=True)
    request = RunRequest(input="PRIVATE", context={"normalized_deadline": True})
    with pytest.raises(FabricRuntimeError) as caught:
        await Fabric().run(config, base_dir=hermes_shim_agent_dir, request=request)
    assert caught.value.code == "timeout"
    assert read_operations(receiver, ["start", "invoke", "stop"]) == [
        ("success", "none"),
        ("failure", "timeout"),
        ("success", "none"),
    ]


async def test_failed_start_reports_no_later_operations(
    receiver, blocking_adapter_config, tmp_path
):
    blocking_adapter_config.telemetry = TelemetryConfig(usage_enabled=True)
    (tmp_path / "fail-start").write_text("PRIVATE")
    with pytest.raises(FabricRuntimeError):
        await Fabric().run(blocking_adapter_config, base_dir=tmp_path)
    assert read_operations(receiver, ["start"]) == [("failure", "adapter")]


@pytest.mark.parametrize(
    ("status", "outcome"),
    [("cancelled", ("canceled", "none")), ("failed", ("failure", "adapter"))],
)
async def test_normalized_invocation_outcomes(
    receiver, blocking_adapter_config, tmp_path, status, outcome
):
    adapter = tmp_path / "adapter.py"
    adapter.write_text(
        adapter.read_text().replace(
            "output={'status':'succeeded','output':{'response':'released'}}",
            f"output={{'status':'{status}','output':None,'error':{{'code':'private_code','message':'PRIVATE','retryable':False}}}}",
        )
    )
    (tmp_path / "release").touch()
    blocking_adapter_config.telemetry = TelemetryConfig(usage_enabled=True)
    result = await Fabric().run(
        blocking_adapter_config, base_dir=tmp_path, input="PRIVATE"
    )
    assert result.status == status
    assert read_operations(receiver, ["start", "invoke", "stop"]) == [
        ("success", "none"),
        outcome,
        ("success", "none"),
    ]


async def test_stop_failure_does_not_change_invoke_metric(
    receiver, blocking_adapter_config, tmp_path
):
    (tmp_path / "release").touch()
    (tmp_path / "fail-stop").write_text("PRIVATE")
    blocking_adapter_config.telemetry = TelemetryConfig(usage_enabled=True)
    runtime = await Fabric().start_runtime(blocking_adapter_config, base_dir=tmp_path)
    assert (await runtime.invoke(input="PRIVATE")).status == "succeeded"
    with pytest.raises(FabricRuntimeError):
        await runtime.stop()
    assert read_operations(receiver, ["start", "invoke", "stop"]) == [
        ("success", "none"),
        ("success", "none"),
        ("failure", "adapter"),
    ]
