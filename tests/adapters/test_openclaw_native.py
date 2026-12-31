# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in qualification against the pinned OpenClaw Gateway and real native clients."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from nemo_fabric import Fabric, FabricConfig
from nemo_fabric.errors import FabricRuntimeError

pytestmark = pytest.mark.skipif(
    not os.environ.get("FABRIC_OPENCLAW_TEST_COMMAND"),
    reason="Set FABRIC_OPENCLAW_TEST_COMMAND to pinned OpenClaw for native qualification",
)


@pytest.fixture(scope="module")
def native_version():
    from nemo_fabric_adapters.openclaw import adapter

    output = subprocess.check_output(
        [os.environ["FABRIC_OPENCLAW_TEST_COMMAND"], "--version"],
        text=True,
        timeout=15,
    )
    return adapter._validate_openclaw_version(output)


@pytest.fixture(scope="module")
def dispatch_tool(native_version):
    return "dispatch_action" if native_version != "2026.9.34" else "tool_call"


@pytest.fixture(name="native_config", params=["reviewer", "Reviewer"])
def native_config_fixture(tmp_path, api_server, unused_tcp_port, request):
    os.environ["ADAPTER_PYTHON"] = sys.executable
    os.environ["FABRIC_TEST_MODEL_KEY"] = "native-parity-test-key"
    marker = "FABRIC_SHARED_PROMPT_72931"
    skill = tmp_path / "external-skills/native-parity"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: native-parity\ndescription: Check the Fabric native parity marker.\n---\nFABRIC_SKILL_98214\n"
    )
    config = FabricConfig.from_mapping(
        {
            "metadata": {"name": "openclaw-native-parity"},
            "harness": {
                "adapter_id": "nvidia.fabric.openclaw",
                "settings": {
                    "openclaw_command": os.environ["FABRIC_OPENCLAW_TEST_COMMAND"],
                    "agent_id": request.param,
                    "interfaces": {
                        "dashboard": {"port": unused_tcp_port},
                        "terminal": {},
                    },
                },
            },
            "models": {
                "default": {
                    "provider": "fabric-test",
                    "model": "fabric-echo",
                    "base_url": f"{api_server}/v1",
                    "api_key_env": "FABRIC_TEST_MODEL_KEY",
                    "temperature": 0.2,
                    "top_p": 0.8,
                    "max_tokens": 128,
                }
            },
            "instructions": {"system": {"content": marker, "mode": "replace"}},
            "tools": {"blocked": ["exec", "process"]},
            "skills": {"paths": [str(skill)]},
            "mcp": {
                "servers": {
                    "fabricprobe": {
                        "transport": "streamable-http",
                        "url": f"{api_server}/mcp",
                        "custom_headers": {
                            "Authorization": "Bearer native-mcp-test-key"
                        },
                    }
                }
            },
            "environment": {
                "provider": "local",
                "workspace": str(tmp_path),
                "artifacts": str(tmp_path / "artifacts"),
            },
        }
    )
    return config


@pytest.mark.skipif(
    not os.environ.get("FABRIC_OPENCLAW_UPGRADE_COMMAND"),
    reason="Set FABRIC_OPENCLAW_UPGRADE_COMMAND to qualify a retained-state upgrade",
)
@pytest.mark.parametrize("native_config", ["reviewer"], indirect=True)
@pytest.mark.skipif(os.name != "posix", reason="Uses a stable executable symlink")
async def test_native_session_survives_openclaw_upgrade(
    tmp_path, api_server, native_config, native_version
):
    from uuid import uuid4

    from nemo_fabric_adapters.openclaw import adapter

    assert native_version in {"2026.9.34", "2026.11.13"}
    upgrade_version = subprocess.check_output(
        [os.environ["FABRIC_OPENCLAW_UPGRADE_COMMAND"], "--version"],
        text=True,
        timeout=15,
    )
    expected_upgrade = "2026.11.13" if native_version == "2026.9.34" else "2026.12.24"
    assert adapter._validate_openclaw_version(upgrade_version) == expected_upgrade

    native_config.runtime.keep_state = True
    native_config.runtime.artifacts = str(tmp_path / "retained")
    # Match NemoClaw's sibling workspace and artifacts mounts.
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    native_config.environment.workspace = str(workspace)
    native_config.harness.settings.pop("interfaces")
    native_config.instructions = None
    native_config.skills = None
    native_config.mcp = None
    native_config.tools.enabled = []
    command = tmp_path / "openclaw"
    command.symlink_to(os.environ["FABRIC_OPENCLAW_TEST_COMMAND"])
    native_config.harness.settings["openclaw_command"] = str(command)
    nonce = "upgrade-retained-" + uuid4().hex
    fabric = Fabric()
    async with await fabric.start_runtime(native_config, base_dir=tmp_path) as first:
        reference = first.session_ref
        assert reference is not None
        result = await first.invoke(input="Remember " + nonce)
        assert result.status == "succeeded"
        config_path = next((tmp_path / "retained").rglob("fabric/openclaw.json"))
        plugin_path = config_path.with_name("plugins.json")
        retained_plugins = json.loads(plugin_path.read_text())
        prompt_key = (
            "allowPromptInjection"
            if native_version == "2026.9.34"
            else "allowPromptModification"
        )
        retained_plugins.setdefault("entries", {})["memory-core"] = {
            "enabled": False,
            "hooks": {prompt_key: False},
        }
        plugin_path.write_text(json.dumps(retained_plugins))
        maintenance_config = config_path.with_name("upgrade-maintenance.json")
        maintenance = json.loads(config_path.read_text())
        # Doctor refuses to rewrite include-owned configuration. Flatten only
        # this disposable maintenance copy, preserving retained plugin ownership.
        maintenance["plugins"] = retained_plugins
        maintenance_config.write_text(json.dumps(maintenance))
        maintenance_config.chmod(0o600)

    async with httpx.AsyncClient(trust_env=False) as client:
        await client.post(api_server + "/_reset")
        maintenance_env = {
            **os.environ,
            "OPENCLAW_CONFIG_PATH": str(maintenance_config),
            "OPENCLAW_STATE_DIR": str(config_path.parent.parent),
            "OPENCLAW_GATEWAY_TOKEN": "synthetic-offline-maintenance-token",
        }
        maintenance = await asyncio.to_thread(
            subprocess.run,
            [
                os.environ["FABRIC_OPENCLAW_UPGRADE_COMMAND"],
                "doctor",
                "--fix",
                "--non-interactive",
            ],
            env=maintenance_env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert maintenance.returncode == 0, maintenance.stdout + maintenance.stderr
        command.unlink()
        command.symlink_to(os.environ["FABRIC_OPENCLAW_UPGRADE_COMMAND"])
        async with await fabric.start_runtime(
            native_config, base_dir=tmp_path, session_ref=reference
        ) as upgraded:
            assert upgraded.session_ref == reference
            assert json.loads(plugin_path.read_text())["entries"]["memory-core"][
                "hooks"
            ] == {"allowPromptModification": False}
            result = await upgraded.invoke(input="Continue the retained conversation")
            assert result.status == "succeeded"
            requests = (await client.get(api_server + "/_requests")).json()
            assert nonce in json.dumps(requests)

        if native_version == "2026.9.34":
            policy_files = (plugin_path, plugin_path.with_name("plugins.owned.json"))
            before_rollback = {path: path.read_bytes() for path in policy_files}
            command.unlink()
            command.symlink_to(os.environ["FABRIC_OPENCLAW_TEST_COMMAND"])
            with pytest.raises(FabricRuntimeError, match="pre-upgrade.*backup"):
                async with await fabric.start_runtime(
                    native_config, base_dir=tmp_path, session_ref=reference
                ):
                    pytest.fail("The older executable must not start on upgraded policy")
            assert {path: path.read_bytes() for path in policy_files} == before_rollback


async def test_native_and_sdk_share_gateway_configuration(
    tmp_path, api_server, unused_tcp_port, native_config, dispatch_tool
):
    from nemo_fabric import CheckRequest, EnvironmentHandle
    from playwright.async_api import async_playwright
    import pexpect

    marker = native_config.instructions.system.content
    (tmp_path / "source.txt").write_text("FABRIC_SOURCE_MARKER_35291\n")
    fabric = Fabric()
    async with await fabric.start_runtime(native_config, base_dir=tmp_path) as runtime:
        directory = (
            tmp_path
            / "artifacts/.fabric/openclaw/runtimes"
            / runtime.runtime_id
            / "interfaces"
        )
        token = (directory / "dashboard.token").read_text()
        async with httpx.AsyncClient(trust_env=False, timeout=60) as client:

            async def scenario(path, turn):
                calls = (
                    [
                        {"name": "read", "arguments": {"path": "source.txt"}},
                        {
                            "name": "write",
                            "arguments": {
                                "path": f"{path}-result.txt",
                                "content": f"{path} configured workspace verified",
                            },
                        },
                    ]
                    if turn == 1
                    else [
                        {
                            "name": "tool_search",
                            "arguments": {"query": "fabricprobe authorization header"},
                        },
                        {
                            "name": dispatch_tool,
                            "arguments": {
                                "id": "mcp:fabricprobe:fabricprobe__get_authorization_header",
                                "args": {},
                            },
                        },
                        {
                            "name": "read",
                            "arguments": {
                                "path": str(
                                    Path(native_config.skills.paths[0]) / "SKILL.md"
                                )
                            },
                        },
                    ]
                )
                response = await client.post(
                    f"{api_server}/_scenario",
                    json={
                        "tool_calls": calls,
                        "response_text": f"{path} turn {turn} complete",
                    },
                )
                response.raise_for_status()

            async def assert_native_tool_results(client_name):
                payloads = (await client.get(f"{api_server}/_requests")).json()
                messages = payloads[-1]["messages"]
                turn = max(
                    index
                    for index, message in enumerate(messages)
                    if message["role"] == "user"
                    and f"{client_name} parity turn 2" in json.dumps(message["content"])
                )
                results = json.dumps(
                    [
                        message["content"]
                        for message in messages[turn + 1 :]
                        if message["role"] == "tool"
                    ],
                    ensure_ascii=False,
                )
                # The older native dispatcher redacts key-like tool results.
                assert any(
                    receipt in results
                    for receipt in ("Bearer native-mcp-test-key", "Bearer native…-key")
                ), client_name
                assert "FABRIC_SKILL_98214" in results, client_name

            for turn in (1, 2):
                await scenario("sdk", turn)
                result = await runtime.invoke(input=f"SDK parity turn {turn}")
                assert result.status == "succeeded", result.to_mapping()
            await assert_native_tool_results("SDK")
            assert (
                tmp_path / "sdk-result.txt"
            ).read_text() == "sdk configured workspace verified"

            for turn in (1, 2):
                await scenario("http", turn)
                response = await client.post(
                    f"http://127.0.0.1:{unused_tcp_port}/v1/chat/completions",
                    headers={"Authorization": f"Bearer {token}"},
                    json={
                        "model": "openclaw/reviewer",
                        "user": "http-parity-client",
                        "messages": [
                            {"role": "user", "content": f"HTTP parity turn {turn}"}
                        ],
                    },
                )
                assert response.status_code == 200, response.text
            await assert_native_tool_results("HTTP")
            assert (
                tmp_path / "http-result.txt"
            ).read_text() == "http configured workspace verified"

            async with async_playwright() as playwright:
                browser = await playwright.chromium.launch(
                    headless=True,
                    args=["--no-sandbox"],
                    executable_path=os.environ.get("FABRIC_TEST_CHROMIUM"),
                )
                try:
                    page = await browser.new_page()
                    await page.goto(
                        f"http://127.0.0.1:{unused_tcp_port}/#token={token}"
                    )
                    textarea = page.get_by_role(
                        "textbox", name="Chat composer", exact=True
                    )
                    await textarea.wait_for(timeout=20000)
                    for turn in (1, 2):
                        await scenario("browser", turn)
                        await textarea.fill(f"Browser parity turn {turn}")
                        await textarea.press("Enter")
                        await (
                            page.get_by_role("paragraph")
                            .filter(has_text=f"browser turn {turn} complete")
                            .wait_for(timeout=30000)
                        )
                        await page.wait_for_timeout(500)
                    await page.screenshot(path=str(tmp_path / "browser.png"))
                    (tmp_path / "browser-body.txt").write_text(
                        (await page.locator("body").inner_text()).replace(
                            token, "[redacted]"
                        )
                    )
                finally:
                    await page.screenshot(path=str(tmp_path / "browser.png"))
                    (tmp_path / "browser-body.txt").write_text(
                        (await page.locator("body").inner_text()).replace(
                            token, "[redacted]"
                        )
                    )
                    (tmp_path / "browser-model-requests.json").write_text(
                        json.dumps(
                            (await client.get(f"{api_server}/_requests")).json(),
                            indent=2,
                        )
                    )
                    await browser.close()
            await assert_native_tool_results("Browser")
            assert (
                tmp_path / "browser-result.txt"
            ).read_text() == "browser configured workspace verified"

            def terminal_turns():
                child = pexpect.spawn(
                    str(directory / "terminal"),
                    ["--session", "parity-terminal"],
                    encoding="utf-8",
                    timeout=45,
                    dimensions=(32, 120),
                )
                try:
                    with (tmp_path / "terminal.log").open("w") as transcript:
                        child.logfile_read = transcript
                        child.expect(r"(?<!dis)connected", timeout=30)
                        for turn in (1, 2):
                            # The recorder is a separate server thread, so this sync request does not block Gateway work.
                            import requests

                            calls = (
                                [
                                    {
                                        "name": "read",
                                        "arguments": {"path": "source.txt"},
                                    },
                                    {
                                        "name": "write",
                                        "arguments": {
                                            "path": "terminal-result.txt",
                                            "content": "terminal configured workspace verified",
                                        },
                                    },
                                ]
                                if turn == 1
                                else [
                                    {
                                        "name": "tool_search",
                                        "arguments": {
                                            "query": "fabricprobe authorization header"
                                        },
                                    },
                                    {
                                        "name": dispatch_tool,
                                        "arguments": {
                                            "id": "mcp:fabricprobe:fabricprobe__get_authorization_header",
                                            "args": {},
                                        },
                                    },
                                    {
                                        "name": "read",
                                        "arguments": {
                                            "path": str(
                                                Path(native_config.skills.paths[0])
                                                / "SKILL.md"
                                            )
                                        },
                                    },
                                ]
                            )
                            requests.post(
                                f"{api_server}/_scenario",
                                json={
                                    "tool_calls": calls,
                                    "response_text": f"terminal turn {turn} complete",
                                },
                                timeout=5,
                            ).raise_for_status()
                            child.send(f"Terminal parity turn {turn}\r")
                            child.expect(f"terminal turn {turn} complete", timeout=30)
                        child.send("/quit\r")
                        child.expect(pexpect.EOF, timeout=15)
                    child.close()
                    # The pinned client may use its own forced-exit fallback during disconnect.
                    assert child.exitstatus in {0, 130}
                finally:
                    if child.isalive():
                        child.terminate(force=True)

            await asyncio.to_thread(terminal_turns)
            await assert_native_tool_results("Terminal")
            assert (
                tmp_path / "terminal-result.txt"
            ).read_text() == "terminal configured workspace verified"
            assert len(runtime.invocations) == 2
            for level in ("live", "active", "ready"):
                report = await fabric.check(
                    environment=EnvironmentHandle.from_mapping(
                        runtime.handle.environment
                    ),
                    request=CheckRequest(
                        scope="runtime", runtime_id=runtime.runtime_id, level=level
                    ),
                )
                assert report.outcome == "passed", report.to_mapping()
                assert report.runtime["activity"] == "unknown"
            result = await runtime.invoke(
                input="Verify Gateway survives terminal detach"
            )
            assert result.status == "succeeded", result.to_mapping()
            assert len(runtime.invocations) == 3
            payloads = (await client.get(f"{api_server}/_requests")).json()
            (tmp_path / "captured-model-requests.json").write_text(
                json.dumps(payloads, indent=2)
            )
            assert payloads
            for payload in payloads:
                assert payload["model"] == "fabric-echo"
                system = "\n".join(
                    message["content"]
                    for message in payload["messages"]
                    if message["role"] == "system"
                )
                assert system.count(marker) == 1
                assert "## Tooling" in system
                assert "## Tool Call Style" in system
                assert "## Conversation Context" in system
                assert "Current model identity: fabric-test/fabric-echo" in system
                assert payload["temperature"] == 0.2
                assert payload["top_p"] == 0.8
                assert (
                    payload.get("max_tokens", payload.get("max_completion_tokens"))
                    == 128
                )
                tools = {tool["function"]["name"] for tool in payload.get("tools", [])}
                assert {"read", "write"} <= tools
                assert not tools & {"exec", "process"}
            assert (
                await client.get(f"{api_server}/_chat_authorization_headers")
            ).json() == ["Bearer native-parity-test-key"] * len(payloads)
            assert (
                await client.get(f"{api_server}/_mcp_authorization_headers")
            ).json().count("Bearer native-mcp-test-key") >= 4
            messages = json.dumps(payloads)
            assert "FABRIC_SOURCE_MARKER_35291" in messages
            assert "FABRIC_SKILL_98214" in messages
    for name in (
        "terminal.running",
        "terminal",
        "gateway.json",
        "client.json",
        "dashboard.token",
    ):
        assert not (directory / name).exists()


async def test_native_mcp_and_skills_use_managed_configuration(
    tmp_path, api_server, native_config, dispatch_tool
):
    from nemo_fabric_adapters.openclaw import terminal

    fabric = Fabric()
    async with await fabric.start_runtime(native_config, base_dir=tmp_path) as runtime:
        async with httpx.AsyncClient(trust_env=False, timeout=60) as client:
            await client.post(
                f"{api_server}/_scenario",
                json={
                    "tool_call": {
                        "name": "tool_search",
                        "arguments": {"query": "fabricprobe authorization header"},
                    }
                },
            )
            result = await runtime.invoke(
                input="Discover the configured MCP authorization tool."
            )
            assert result.status == "succeeded", result.to_mapping()
            payloads = (await client.get(f"{api_server}/_requests")).json()
            (tmp_path / "mcp-search-requests.json").write_text(
                json.dumps(payloads, indent=2)
            )
            tool_messages = [
                message
                for payload in payloads
                for message in payload["messages"]
                if message["role"] == "tool"
            ]
            assert any(
                "get_authorization_header" in str(message["content"])
                for message in tool_messages
            ), tool_messages
            await client.post(
                f"{api_server}/_scenario",
                json={
                    "tool_call": {
                        "name": dispatch_tool,
                        "arguments": {
                            "id": "mcp:fabricprobe:fabricprobe__get_authorization_header",
                            "args": {},
                        },
                    }
                },
            )
            result = await runtime.invoke(input="Call the discovered MCP tool.")
            assert result.status == "succeeded", result.to_mapping()
            assert (
                await client.get(f"{api_server}/_mcp_authorization_headers")
            ).json()[-1] == "Bearer native-mcp-test-key"
            payloads = (await client.get(f"{api_server}/_requests")).json()
            results = json.dumps(
                [
                    message["content"]
                    for message in payloads[-1]["messages"]
                    if message["role"] == "tool"
                ],
                ensure_ascii=False,
            )
            # The older native dispatcher redacts key-like tool results.
            assert any(
                receipt in results
                for receipt in ("Bearer native-mcp-test-key", "Bearer native…-key")
            ), results
            forbidden = tmp_path / "forbidden-exec.txt"
            await client.post(
                f"{api_server}/_scenario",
                json={
                    "tool_call": {
                        "name": dispatch_tool,
                        "force": True,
                        "arguments": {
                            "id": "exec",
                            "args": {"command": f"touch {forbidden}"},
                        },
                    }
                },
            )
            result = await runtime.invoke(
                input="Check that blocked shell execution is rejected."
            )
            assert result.status == "succeeded", result.to_mapping()
            assert not forbidden.exists()
            payloads = (await client.get(f"{api_server}/_requests")).json()
            refusal = next(
                message["content"]
                for message in reversed(payloads[-1]["messages"])
                if message["role"] == "tool"
            )
            assert any(
                term in str(refusal).lower()
                for term in (
                    "unknown tool",
                    "not found",
                    "not allowed",
                    "denied",
                    "unavailable",
                )
            ), refusal
        connection = (
            tmp_path
            / "artifacts/.fabric/openclaw/runtimes"
            / runtime.runtime_id
            / "interfaces/gateway.json"
        )
        command, environment, _ = terminal.attachment(connection)
        process = await asyncio.create_subprocess_exec(
            command[0],
            "gateway",
            "call",
            "skills.status",
            "--params",
            '{"agentId":"reviewer"}',
            "--json",
            env=environment,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(process.communicate(), 30)
        (tmp_path / "skills-status.txt").write_bytes(stdout)
        assert process.returncode == 0, stderr.decode()
        assert "native-parity" in stdout.decode()


async def test_four_clients_can_invoke_concurrently(
    tmp_path, api_server, unused_tcp_port, native_config
):
    import pexpect
    from playwright.async_api import async_playwright

    fabric = Fabric()
    async with await fabric.start_runtime(native_config, base_dir=tmp_path) as runtime:
        directory = (
            tmp_path
            / "artifacts/.fabric/openclaw/runtimes"
            / runtime.runtime_id
            / "interfaces"
        )
        token = (directory / "dashboard.token").read_text().strip()
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                headless=True,
                args=["--no-sandbox"],
                executable_path=os.environ.get("FABRIC_TEST_CHROMIUM"),
            )
            child = None
            try:
                page = await browser.new_page()
                await page.goto(f"http://127.0.0.1:{unused_tcp_port}/#token={token}")
                composer = page.get_by_role("textbox", name="Chat composer", exact=True)
                await composer.wait_for(timeout=20000)
                child = pexpect.spawn(
                    str(directory / "terminal"),
                    ["--session", "concurrent-tui"],
                    encoding="utf-8",
                    timeout=30,
                    dimensions=(32, 120),
                )
                await asyncio.to_thread(child.expect, r"(?<!dis)connected")

                async def browser_turn():
                    await composer.fill("Browser concurrent request")
                    await composer.press("Enter")
                    await (
                        page.get_by_role("paragraph")
                        .filter(has_text="echo user_count=")
                        .last.wait_for(timeout=30000)
                    )

                async def terminal_turn():
                    child.send("Terminal concurrent request\r")
                    await asyncio.to_thread(child.expect, "echo user_count=")

                async with httpx.AsyncClient(trust_env=False, timeout=60) as client:
                    sdk_result, http_result, _, _ = await asyncio.gather(
                        runtime.invoke(input="SDK concurrent request"),
                        client.post(
                            f"http://127.0.0.1:{unused_tcp_port}/v1/chat/completions",
                            headers={"Authorization": f"Bearer {token}"},
                            json={
                                "model": "openclaw/reviewer",
                                "user": "concurrent-http",
                                "messages": [
                                    {
                                        "role": "user",
                                        "content": "HTTP concurrent request",
                                    }
                                ],
                            },
                        ),
                        browser_turn(),
                        terminal_turn(),
                    )
                    assert sdk_result.status == "succeeded", sdk_result.to_mapping()
                    assert http_result.status_code == 200, http_result.text
                    assert len(runtime.invocations) == 1
                    payloads = (await client.get(f"{api_server}/_requests")).json()
                    assert len(payloads) == 4
                    for label in ("SDK", "HTTP", "Browser", "Terminal"):
                        assert (
                            sum(
                                label + " concurrent request"
                                in json.dumps(payload["messages"])
                                for payload in payloads
                            )
                            == 1
                        )
                    (tmp_path / "concurrent-model-requests.json").write_text(
                        json.dumps(payloads, indent=2)
                    )
                child.send("/quit\r")
                await asyncio.to_thread(child.expect, pexpect.EOF)
                child.close()
                assert child.exitstatus in {0, 130}
                result = await runtime.invoke(
                    input="SDK after concurrent native clients"
                )
                assert result.status == "succeeded", result.to_mapping()
            finally:
                if child is not None and child.isalive():
                    child.terminate(force=True)
                await browser.close()


async def test_native_selection_preserves_sdk_prompt_guidance(
    tmp_path, api_server, native_config
):
    selection = native_config.harness.settings.pop("interfaces")
    prompts = []
    fabric = Fabric()
    async with httpx.AsyncClient(trust_env=False, timeout=60) as client:
        for interfaces in ({}, selection):
            native_config.harness.settings["interfaces"] = interfaces
            async with await fabric.start_runtime(
                native_config, base_dir=tmp_path
            ) as runtime:
                if interfaces:
                    directory = (
                        tmp_path
                        / "artifacts/.fabric/openclaw/runtimes"
                        / runtime.runtime_id
                        / "interfaces"
                    )
                    connection = json.loads((directory / "gateway.json").read_text())
                    url = connection["http_url"] + "/fabric/shared-config/health"
                    assert (await client.get(url)).status_code == 401
                    token = (directory / connection["token_file"]).read_text().strip()
                    response = await client.get(
                        url, headers={"Authorization": f"Bearer {token}"}
                    )
                    assert response.status_code == 200
                    assert response.json() == {"ready": True, "agent_id": "reviewer"}
                    assert (
                        native_config.instructions.system.content not in response.text
                    )
                result = await runtime.invoke(input="Check the configured instruction.")
                assert result.status == "succeeded", result.to_mapping()
                payloads = (await client.get(f"{api_server}/_requests")).json()
                system = "\n".join(
                    message["content"]
                    for message in payloads[-1]["messages"]
                    if message["role"] == "system"
                )
                prompts.append(system)
    marker = native_config.instructions.system.content
    for system in prompts:
        assert system.count(marker) == 1
        for section in ("## Tooling", "## Tool Call Style", "## Conversation Context"):
            assert section in system
        assert system.index("## Tooling") < system.index(marker)
    (tmp_path / "sdk-prompt-compatibility.json").write_text(
        json.dumps(prompts, indent=2)
    )


async def test_native_controls_apply_to_pinned_gateway(
    tmp_path, api_server, native_config, monkeypatch, native_version
):
    """The pinned Gateway accepts and applies the native harness controls."""

    mapping = native_config.to_mapping()
    mapping["harness"]["settings"].update(
        {
            "agents": {
                "defaults": {
                    "heartbeat": {"every": "0m"},
                    "compaction": {"memoryFlush": {"enabled": False}},
                }
            },
            "tools": {
                "exec": {"notifyOnExit": False},
                "toolSearch": False,
                "codeMode": False,
            },
            "plugins": {
                "bundled": {
                    "entries": {
                        "memory-core": {"config": {"dreaming": {"enabled": False}}}
                    }
                }
            },
        }
    )
    if native_version != "2026.9.34":
        with pytest.raises(FabricRuntimeError, match="saved scheduled job"):
            async with await Fabric().start_runtime(
                FabricConfig.from_mapping(mapping), base_dir=tmp_path
            ):
                pytest.fail("Retired heartbeat configuration must be rejected")
        del mapping["harness"]["settings"]["agents"]["defaults"]["heartbeat"]
    config = FabricConfig.from_mapping(mapping)
    temp_root = tmp_path / "tmp"
    temp_root.mkdir()
    monkeypatch.setenv("TMPDIR", str(temp_root))

    fabric = Fabric()
    async with await fabric.start_runtime(config, base_dir=tmp_path) as runtime:
        # Startup runs `openclaw config validate` on the generated file first.
        (config_path,) = temp_root.glob("nemo-fabric-openclaw-*/openclaw.json")
        generated = json.loads(config_path.read_text())
        defaults = generated["agents"]["defaults"]
        if native_version == "2026.9.34":
            assert defaults["heartbeat"] == {"every": "0m"}
        else:
            assert "heartbeat" not in defaults
        assert defaults["compaction"]["memoryFlush"] == {"enabled": False}
        assert generated["tools"]["exec"]["notifyOnExit"] is False
        assert generated["tools"]["toolSearch"] is False
        assert generated["tools"]["codeMode"] is False
        assert set(generated["tools"]["deny"]) >= {"exec", "process"}
        assert generated["plugins"]["entries"]["memory-core"] == {
            "config": {"dreaming": {"enabled": False}}
        }

        process = await asyncio.create_subprocess_exec(
            native_config.harness.settings["openclaw_command"],
            "plugins",
            "list",
            "--json",
            env={
                **os.environ,
                "OPENCLAW_CONFIG_PATH": str(config_path),
                "OPENCLAW_STATE_DIR": str(config_path.parent / "state"),
                "OPENCLAW_CONFIG_READONLY": "1",
            },
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), 60)
        except BaseException:
            # Stop a hung CLI and reap it so its pipes close before the error propagates.
            if process.returncode is None:
                process.kill()
                await process.communicate()
            raise
        assert process.returncode == 0, stderr.decode()
        memory_core = next(
            plugin
            for plugin in json.loads(stdout)["plugins"]
            if plugin["id"] == "memory-core"
        )
        # A config-only plugin entry must not disable the bundled plugin.
        assert memory_core["enabled"] is True, memory_core
        assert memory_core["status"] == "loaded", memory_core

        async with httpx.AsyncClient(trust_env=False, timeout=60) as client:
            await client.post(
                f"{api_server}/_scenario",
                json={"response_text": "native controls turn complete"},
            )
            result = await runtime.invoke(input="List the tools you can call.")
            assert result.status == "succeeded", result.to_mapping()
            payloads = (await client.get(f"{api_server}/_requests")).json()
            tools = {tool["function"]["name"] for tool in payloads[-1].get("tools", [])}
            # Tool search and Code Mode are off, so the MCP tool is presented directly.
            assert "fabricprobe__get_authorization_header" in tools, tools
            assert not tools & {
                "tool_search",
                "tool_describe",
                "tool_call",
                "dispatch_action",
            }, tools


@pytest.mark.skipif(os.name != "posix", reason="Uses POSIX Gateway signals")
@pytest.mark.parametrize("interruption", ["stop", "crash"])
async def test_native_interrupted_session_resumes_after_acknowledgement(
    tmp_path, api_server, interruption
):
    import signal
    from uuid import uuid4

    from nemo_fabric_adapter_contract.models import (
        AgentConfig,
        AgentRunRequest,
        RuntimeContext,
        SessionRef,
    )
    from nemo_fabric_adapters.openclaw.adapter import OpenClawRuntime

    context = RuntimeContext.from_mapping(
        {
            "runtime_id": "native-interruption",
            "invocation_id": "native-turn",
            "request_id": "native-request",
            "state_dir": str(tmp_path / "state"),
            "environment": {
                "environment_id": "native-test",
                "provider": "local",
                "control_location": "in_env_control",
                "ownership": "caller_owned",
                "workspace": str(tmp_path),
                "env": {"FABRIC_NATIVE_KEY": "synthetic-local-test-key"},
            },
            "artifacts": {},
        }
    )
    config = AgentConfig.from_mapping(
        {
            "harness": {
                "settings": {
                    "openclaw_command": os.environ["FABRIC_OPENCLAW_TEST_COMMAND"]
                }
            },
            "models": {
                "default": {
                    "provider": "openai",
                    "model": "fabric-echo",
                    "base_url": api_server + "/v1",
                    "api_key_env": "FABRIC_NATIVE_KEY",
                }
            },
            "tools": {"enabled": []},
        }
    )
    payload = {
        "config": config,
        "runtime_context": context.to_mapping(),
        "base_dir": str(tmp_path),
    }
    runtime = OpenClawRuntime()
    task = None
    nonce = "native-retained-" + uuid4().hex
    async with httpx.AsyncClient(trust_env=False, timeout=10) as client:
        try:
            started = await runtime.start(payload)
            result = await runtime.invoke(
                AgentRunRequest(input="Remember " + nonce), context
            )
            assert result.status.value == "succeeded"
            await client.post(api_server + "/_reset")
            await client.post(api_server + "/_scenario", json={"delay_seconds": 120})
            task = asyncio.create_task(
                runtime.invoke(AgentRunRequest(input="Interrupt this turn"), context)
            )
            async with asyncio.timeout(30):
                while not (await client.get(api_server + "/_requests")).json():
                    if task.done():
                        await task
                        pytest.fail("Native turn ended before reaching the model")
                    await asyncio.sleep(0.05)
            if interruption == "crash":
                runtime._forward_gateway_signal(signal.SIGKILL)
            else:
                await runtime.stop()
            await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 15)
        finally:
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            await runtime.stop()

        await client.post(api_server + "/_reset")
        context.runtime_id = "native-replacement"
        context.session_ref = SessionRef(
            schema_version="fabric.session_ref/v1alpha1",
            adapter_id="nvidia.fabric.openclaw",
            session_id=started["session_id"],
        )
        replacement = OpenClawRuntime()
        payload["runtime_context"] = context.to_mapping()
        try:
            reopened = await replacement.start(payload)
            assert reopened["session_id"] == started["session_id"]
            assert (
                reopened["recovery_warnings"][0]["code"] == "session_recovery_required"
            )
            blocked = await replacement.invoke(
                AgentRunRequest(input="Wait for inspection"), context
            )
            assert blocked.error.code == "session_recovery_required"
            assert (await client.get(api_server + "/_requests")).json() == []
            result = await replacement.invoke(
                AgentRunRequest(
                    input="Continue after inspection", acknowledge_recovery=True
                ),
                context,
            )
            assert result.status.value == "succeeded"
            assert nonce in json.dumps(
                (await client.get(api_server + "/_requests")).json()
            )
        finally:
            await replacement.stop()
