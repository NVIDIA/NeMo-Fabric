# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NeMo Relay telemetry through Relay's OpenClaw plugin in a NeMo Fabric-owned Gateway."""

from __future__ import annotations

import copy
import json
import logging
import os
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
from nemo_fabric import RunResult
from nemo_fabric.integrations.harbor.telemetry import publish_telemetry_evidence
from nemo_fabric_adapter_contract.models import AgentConfig
from nemo_fabric_adapter_contract.models import AgentRunRequest
from nemo_fabric_adapter_contract.models import RuntimeContext
from nemo_fabric_adapters.openclaw import adapter
from nemo_fabric_adapters.openclaw import plugins as openclaw_plugins
from nemo_fabric_adapters.openclaw import relay

posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="Runs the mock openclaw script directly"
)

RELAY_OBSERVABILITY = {
    "version": 4,
    "atif": {"enabled": True, "output_directory": "artifacts/relay"},
    "atof": {
        "enabled": True,
        "sinks": [{"type": "file", "output_directory": "artifacts/relay"}],
    },
}


@pytest.fixture(name="mock_openclaw")
def mock_openclaw_fixture(repo_root: Path) -> Path:
    return repo_root / "tests/_utils/mock_openclaw.py"


@pytest.fixture(name="plugin_dir")
def plugin_dir_fixture(tmp_path: Path) -> Path:
    """A stand-in for an installed nemo-relay-openclaw package folder."""
    return _plugin(tmp_path / "node_modules/nemo-relay-openclaw", "0.11.3")


@pytest.fixture(name="relay_env", autouse=True)
def relay_env_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    # No ambient user or project plugins.toml.
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAKE_OPENCLAW_CAPTURE", str(tmp_path / "config.json"))
    monkeypatch.setenv("FAKE_OPENCLAW_REQUEST", str(tmp_path / "request.json"))
    monkeypatch.setenv("FAKE_OPENCLAW_PLUGIN_COMMANDS", str(tmp_path / "commands"))
    monkeypatch.setenv(
        "FAKE_OPENCLAW_PLUGIN_ORIGINS", json.dumps({"nemo-relay": "config"})
    )
    config_path = tmp_path / "relay-config.json"
    config_path.write_text(json.dumps({"relay": {"config": RELAY_OBSERVABILITY}}))
    monkeypatch.setenv("FABRIC_RELAY_CONFIG_PATH", str(config_path))
    return config_path


def _plugin(path: Path, version: str, *, name: str = "nemo-relay-openclaw") -> Path:
    path.mkdir(parents=True)
    (path / "package.json").write_text(json.dumps({"name": name, "version": version}))
    (path / "openclaw.plugin.json").write_text(json.dumps({"id": "nemo-relay"}))
    return path


def _context(
    workspace: Path, runtime_id: str = "relay-runtime", *, relay_on: bool = True
) -> RuntimeContext:
    payload: dict[str, Any] = {
        "runtime_id": runtime_id,
        "invocation_id": "relay-invocation",
        "request_id": "relay-request",
        "environment": {
            "environment_id": "relay-environment",
            "provider": "local",
            "control_location": "in_env_control",
            "workspace": str(workspace),
            "env": {},
            "ownership": "caller_owned",
        },
        "artifacts": {},
    }
    if relay_on:
        payload["telemetry"] = {
            "relay_enabled": True,
            "metadata": {"telemetry_providers": ["relay"]},
        }
    return RuntimeContext.from_mapping(payload)


def _config(command: Path, plugin_dir: Path | None, **settings: Any) -> AgentConfig:
    harness: dict[str, Any] = {"openclaw_command": str(command), **settings}
    if plugin_dir is not None:
        harness["relay_plugin_path"] = str(plugin_dir)
    return AgentConfig.from_mapping(
        {
            "harness": {"settings": harness},
            "models": {"default": {"provider": "test", "model": "fabric-echo"}},
        }
    )


def _payload(
    config: AgentConfig, context: RuntimeContext, tmp_path: Path, **extra: Any
) -> dict[str, Any]:
    return {
        "config": config,
        "runtime_context": context.to_mapping(),
        "base_dir": str(tmp_path),
        **extra,
    }


def _prepare(
    config: AgentConfig,
    context: RuntimeContext,
    tmp_path: Path,
    env: dict[str, str] | None = None,
) -> relay.RelayPlugin:
    return relay.prepare(
        _payload(config, context, tmp_path),
        config,
        context,
        base_dir=tmp_path,
        env=dict(os.environ) if env is None else env,
    )


async def _start_error(payload: dict[str, Any]) -> adapter.lifecycle.LifecycleError:
    runtime = adapter.OpenClawRuntime()
    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        await runtime.start(payload)
    await runtime.stop()
    return caught.value


def _commands(tmp_path: Path) -> list[str]:
    path = tmp_path / "commands"
    return path.read_text().splitlines() if path.exists() else []


# Generated configuration


def test_relay_off_ignores_the_plugin_setting(mock_openclaw, plugin_dir, tmp_path):
    context = _context(tmp_path, relay_on=False)
    options = {"base_dir": tmp_path, "port": 20_000, "token_env": "TOKEN"}

    with_setting = adapter._openclaw_config(
        _config(mock_openclaw, plugin_dir), context, **options
    )

    assert with_setting == adapter._openclaw_config(
        _config(mock_openclaw, None), context, **options
    )
    assert "plugins" not in with_setting


def test_relay_loads_plugin_with_fabric_relay_config(
    mock_openclaw, plugin_dir, tmp_path
):
    config = _config(mock_openclaw, plugin_dir)
    context = _context(tmp_path)
    plugin = _prepare(config, context, tmp_path)

    generated = adapter._openclaw_config(
        config,
        context,
        base_dir=tmp_path,
        port=20_000,
        token_env="TOKEN",
        relay_plugin=plugin,
    )

    output = tmp_path / "artifacts/relay/relay-runtime"
    assert generated["plugins"] == {
        "entries": {
            "nemo-relay": {
                "enabled": True,
                "hooks": {"allowConversationAccess": True},
                "config": {
                    "enabled": True,
                    "backend": "hooks",
                    "plugins": {
                        "version": 1,
                        "components": [
                            {
                                "kind": "observability",
                                "enabled": True,
                                "config": {
                                    "version": 4,
                                    "atif": {
                                        "enabled": True,
                                        "output_directory": str(output),
                                        "filename_template": "trajectory-{session_id}.atif.json",
                                        "agent_name": "fabric-agent",
                                        "model_name": "fabric-echo",
                                    },
                                    "atof": {
                                        "enabled": True,
                                        "sinks": [
                                            {
                                                "type": "file",
                                                "output_directory": str(output),
                                                "filename": "events.atof.jsonl",
                                                "mode": "overwrite",
                                            }
                                        ],
                                    },
                                },
                            }
                        ],
                    },
                },
            }
        },
        "load": {"paths": [str(plugin_dir.resolve())]},
    }
    # An allowlist would block every other plugin, so none is written.
    assert "allow" not in generated["plugins"]
    assert plugin.version == "0.11.3"


def test_relay_keeps_shared_config_plugin(mock_openclaw, plugin_dir, tmp_path):
    config = AgentConfig.from_mapping(
        {
            "harness": {
                "settings": {
                    "openclaw_command": str(mock_openclaw),
                    "relay_plugin_path": str(plugin_dir),
                    "interfaces": {"terminal": {}},
                }
            },
            "instructions": {"system": {"content": "Be concise."}},
            "models": {"default": {"provider": "test", "model": "fabric-echo"}},
        }
    )
    context = _context(tmp_path)
    plugin = _prepare(config, context, tmp_path)

    plugins = adapter._openclaw_config(
        config,
        context,
        base_dir=tmp_path,
        port=20_000,
        token_env="TOKEN",
        relay_plugin=plugin,
    )["plugins"]

    assert set(plugins["entries"]) == {"fabric-shared-config", "nemo-relay"}
    assert plugins["load"]["paths"][1:] == [str(plugin_dir.resolve())]
    assert "allow" not in plugins


def test_relay_rejects_an_authored_relay_plugin_entry(
    mock_openclaw, plugin_dir, tmp_path
):
    config = _config(
        mock_openclaw,
        plugin_dir,
        plugins={
            "external": {
                "paths": [str(plugin_dir)],
                "entries": {"nemo-relay": {"enabled": True}},
            }
        },
    )
    context = _context(tmp_path)
    plugin = _prepare(config, context, tmp_path)

    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        adapter._openclaw_config(
            config,
            context,
            base_dir=tmp_path,
            port=20_000,
            token_env="TOKEN",
            relay_plugin=plugin,
        )

    assert caught.value.code == "openclaw_invalid_configuration"
    assert caught.value.metadata == {"field": "harness.settings.plugins"}


def test_retained_state_drops_relay_when_a_later_runtime_turns_it_off(
    mock_openclaw, plugin_dir, tmp_path
):
    from nemo_fabric_adapters.openclaw import plugins as openclaw_plugins

    (tmp_path / "state").mkdir()
    folder = openclaw_plugins.state_folder(tmp_path / "state")
    options = {"base_dir": tmp_path, "port": 20_000, "token_env": "TOKEN"}
    config = _config(mock_openclaw, plugin_dir)
    context = _context(tmp_path)
    plugin = _prepare(config, context, tmp_path)
    with_relay = openclaw_plugins.prepare(
        folder,
        adapter._openclaw_config(config, context, relay_plugin=plugin, **options)[
            "plugins"
        ],
    )
    assert "nemo-relay" in with_relay["entries"]

    without_relay = openclaw_plugins.prepare(
        folder,
        adapter._openclaw_config(
            _config(mock_openclaw, None), _context(tmp_path, relay_on=False), **options
        ).get("plugins", {}),
    )

    assert without_relay == {}


def _relay_section(mock_openclaw, plugin_dir, tmp_path, **settings):
    config = _config(mock_openclaw, plugin_dir, **settings)
    context = _context(tmp_path)
    plugin = _prepare(config, context, tmp_path)
    section = adapter._openclaw_config(
        config,
        context,
        base_dir=tmp_path,
        port=20_000,
        token_env="TOKEN",
        relay_plugin=plugin,
    )["plugins"]
    return section, plugin


def test_relay_accepts_the_generated_plugin_section(
    mock_openclaw, plugin_dir, tmp_path
):
    section, plugin = _relay_section(mock_openclaw, plugin_dir, tmp_path)

    relay.check_effective_plugins(section, plugin)


def test_relay_joins_a_retained_allowlist_only_while_enabled(
    mock_openclaw, plugin_dir, tmp_path
):
    # Enabling Relay approves its plugin, like every plugin NeMo Fabric enables;
    # without the entry, an agent's allowlist would keep OpenClaw from loading it.
    section, plugin = _relay_section(mock_openclaw, plugin_dir, tmp_path)
    merged, owned = openclaw_plugins.merge_plugins(
        {"allow": ["installed"]}, section, {}
    )

    assert merged["allow"] == ["installed", "nemo-relay"]
    relay.check_effective_plugins(merged, plugin)

    merged, _ = openclaw_plugins.merge_plugins(merged, {}, owned)

    assert merged["allow"] == ["installed"]
    assert "nemo-relay" not in merged.get("entries", {})


def test_relay_rejects_a_retained_native_relay_entry(
    mock_openclaw, plugin_dir, tmp_path
):
    from nemo_fabric_adapters.openclaw import plugins as openclaw_plugins

    (tmp_path / "state").mkdir()
    folder = openclaw_plugins.state_folder(tmp_path / "state")
    folder.mkdir(parents=True, exist_ok=True)
    # As if the agent had configured the plugin itself in a retained home.
    (folder / openclaw_plugins.PLUGINS_FILE).write_text(
        json.dumps(
            {
                "entries": {
                    "nemo-relay": {
                        "config": {"capture": {"stripToolArgs": False}},
                    }
                }
            }
        )
    )
    section, plugin = _relay_section(mock_openclaw, plugin_dir, tmp_path)
    merged = openclaw_plugins.prepare(folder, section)

    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        relay.check_effective_plugins(merged, plugin)

    assert caught.value.code == "openclaw_relay_plugin_conflict"
    assert caught.value.metadata["field"] == "harness.settings.relay_plugin_path"


def _retained_plugins(tmp_path: Path, section: dict[str, Any] | None) -> Path:
    (tmp_path / "state").mkdir()
    folder = openclaw_plugins.state_folder(tmp_path / "state")
    folder.mkdir(parents=True, exist_ok=True)
    if section is not None:
        (folder / openclaw_plugins.PLUGINS_FILE).write_text(json.dumps(section))
    return folder


def _prepare_with_check(folder: Path, section: dict, plugin: relay.RelayPlugin):
    return openclaw_plugins.prepare(
        folder,
        section,
        check=lambda merged, record: relay.check_effective_plugins(
            merged, plugin, record
        ),
    )


def test_relay_keeps_a_retained_conversation_access_refusal(
    mock_openclaw, plugin_dir, tmp_path
):
    # The agent's own policy refused the plugin conversation access.
    retained = {
        "allow": ["nemo-relay"],
        "entries": {"nemo-relay": {"hooks": {"allowConversationAccess": False}}},
    }
    folder = _retained_plugins(tmp_path, retained)
    section, plugin = _relay_section(mock_openclaw, plugin_dir, tmp_path)

    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        _prepare_with_check(folder, section, plugin)

    assert caught.value.code == "openclaw_relay_plugin_conflict"
    assert caught.value.metadata == {
        "field": "harness.settings.relay_plugin_path",
        "setting": "entries.nemo-relay.hooks.allowConversationAccess",
    }
    # Nothing was written, so the refusal stays in the retained settings.
    assert json.loads((folder / openclaw_plugins.PLUGINS_FILE).read_text()) == retained
    assert not (folder / openclaw_plugins.OWNED_FILE).exists()


@pytest.mark.parametrize(
    "retained",
    [
        None,
        # The agent's own grant matches the generated entry.
        {"entries": {"nemo-relay": {"hooks": {"allowConversationAccess": True}}}},
    ],
)
def test_relay_accepts_retained_values_it_would_not_replace(
    mock_openclaw, plugin_dir, tmp_path, retained
):
    folder = _retained_plugins(tmp_path, retained)
    section, plugin = _relay_section(mock_openclaw, plugin_dir, tmp_path)

    _prepare_with_check(folder, section, plugin)
    # A later start finds NeMo Fabric's own entry from the first one.
    merged = _prepare_with_check(folder, section, plugin)

    assert merged["entries"]["nemo-relay"]["hooks"] == {"allowConversationAccess": True}


def test_relay_rejects_another_copy_of_the_plugin(mock_openclaw, plugin_dir, tmp_path):
    other = _plugin(tmp_path / "other/nemo-relay-openclaw", "0.11.1")
    section, plugin = _relay_section(mock_openclaw, plugin_dir, tmp_path)
    section["load"]["paths"].insert(0, str(other))

    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        relay.check_effective_plugins(section, plugin)

    assert caught.value.code == "openclaw_relay_plugin_conflict"
    assert caught.value.metadata["path"] == str(other)


def test_relay_rejects_another_copy_under_a_plugin_folder(
    mock_openclaw, plugin_dir, tmp_path
):
    # OpenClaw scans the child folders of a load path that isn't a plugin.
    other = _plugin(tmp_path / "plugins/other", "0.11.1")
    section, plugin = _relay_section(mock_openclaw, plugin_dir, tmp_path)
    section["load"]["paths"].insert(0, str(tmp_path / "plugins"))

    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        relay.check_effective_plugins(section, plugin)

    assert caught.value.code == "openclaw_relay_plugin_conflict"
    assert caught.value.metadata["path"] == str(other.resolve())


@pytest.mark.parametrize(
    "name", ["relay.bak", "relay.backup-2026", "relay.disabled", "node_modules", "Dist"]
)
def test_relay_ignores_copies_in_child_folders_openclaw_skips(
    mock_openclaw, plugin_dir, tmp_path, name
):
    # OpenClaw skips backup, disabled and build folders when it scans children.
    _plugin(tmp_path / "plugins" / name, "0.11.1")
    section, plugin = _relay_section(mock_openclaw, plugin_dir, tmp_path)
    section["load"]["paths"].insert(0, str(tmp_path / "plugins"))

    relay.check_effective_plugins(section, plugin)


def test_relay_accepts_a_plugin_folder_holding_only_its_own_copy(
    mock_openclaw, plugin_dir, tmp_path
):
    section, plugin = _relay_section(mock_openclaw, plugin_dir, tmp_path)
    section["load"]["paths"].insert(0, str(plugin_dir.parent))

    relay.check_effective_plugins(section, plugin)


@posix_only
async def test_relay_start_rejects_another_plugin_copy_before_launch(
    mock_openclaw, plugin_dir, tmp_path
):
    other = _plugin(tmp_path / "other/nemo-relay-openclaw", "0.11.1")
    config = _config(
        mock_openclaw,
        plugin_dir,
        plugins={"external": {"paths": [str(other)]}},
    )

    error = await _start_error(_payload(config, _context(tmp_path), tmp_path))

    assert error.code == "openclaw_relay_plugin_conflict"
    assert _commands(tmp_path) == []


@pytest.mark.skipif(
    sys.platform == "win32", reason="Harbor task paths are POSIX paths in a container"
)
def test_relay_output_lets_harbor_find_atif_written_at_stop(
    mock_openclaw, plugin_dir, tmp_path, monkeypatch
):
    # Harbor collects task logs from /logs/agent; stand in for it with "agent".
    logs = tmp_path.resolve() / "agent"
    fabric_dir = logs / ".fabric/relay-runtime"
    fabric_dir.mkdir(parents=True)
    config_path = fabric_dir / "relay-config.json"
    config_path.write_text(json.dumps({"relay": {"config": RELAY_OBSERVABILITY}}))
    monkeypatch.setenv("FABRIC_RELAY_CONFIG_PATH", str(config_path))
    config = _config(mock_openclaw, plugin_dir)
    plugin = _prepare(config, _context(logs), logs)
    trajectory = logs / "artifacts/relay/relay-runtime/trajectory-s1.atif.json"
    trajectory.write_text(
        json.dumps(
            {
                "schema_version": "ATIF-v1.7",
                "session_id": "s1",
                "agent": {"name": "openclaw", "version": "1.0"},
                "steps": [{"step_id": 1, "source": "agent", "message": "done"}],
            }
        )
    )

    def in_task(value: str) -> str:
        return value.replace(str(logs), "/logs/agent")

    toml_path = Path(relay.output(plugin)["relay_runtime"]["plugin_config_path"])
    toml_path.write_text(in_task(toml_path.read_text()))
    result = RunResult.from_mapping(
        {
            "agent_name": "openclaw",
            "harness": "openclaw",
            "adapter_kind": "python",
            "adapter_id": "nvidia.fabric.openclaw",
            "status": "succeeded",
            "runtime_id": "relay-runtime",
            "invocation_id": "relay-invocation",
            "request_id": "relay-request",
            "output": json.loads(in_task(json.dumps(relay.output(plugin)))),
            "error": None,
            "artifacts": {"root": "/logs/agent", "artifacts": []},
            "telemetry": [{"provider": "relay", "kind": "trace", "metadata": {}}],
            "events": [],
            "metadata": {},
        }
    )

    summary = publish_telemetry_evidence(
        result, logs, strict=True, runtime_stopped=True
    )

    assert summary["atif"]["files"] == [str(trajectory)]
    assert (logs / "trajectory.json").exists()


def test_relay_writes_null_metadata_only_to_the_plugin(
    mock_openclaw, plugin_dir, tmp_path, relay_env
):
    # ATIF extra holds arbitrary JSON, which TOML can't represent when null.
    observability = copy.deepcopy(RELAY_OBSERVABILITY)
    observability["atif"]["extra"] = {"optional": None, "kept": "x", "list": [1, None]}
    relay_env.write_text(json.dumps({"relay": {"config": observability}}))

    plugin = _prepare(_config(mock_openclaw, plugin_dir), _context(tmp_path), tmp_path)

    atif = plugin.plugin_config["components"][0]["config"]["atif"]
    assert atif["extra"] == {"optional": None, "kept": "x", "list": [1, None]}
    written = tomllib.loads(plugin.config_path.read_text())
    assert written["components"][0]["config"]["atif"]["extra"] == {
        "kept": "x",
        "list": [1],
    }


# Plugin and configuration checks


@pytest.mark.parametrize("version", ["0.11.0", "0.11.1", "0.11.3", "0.11.12"])
def test_relay_accepts_supported_plugin_versions(mock_openclaw, tmp_path, version):
    plugin_dir = _plugin(tmp_path / "plugin", version)
    config = _config(mock_openclaw, plugin_dir)
    context = _context(tmp_path)

    plugin = _prepare(config, context, tmp_path)

    assert plugin.version == version


@pytest.mark.parametrize(
    "version", ["0.10.4", "0.12.0", "1.0.0", "1.0.0-rc.6", "0.11.4-beta.1", None]
)
def test_relay_rejects_unsupported_plugin_versions(mock_openclaw, tmp_path, version):
    plugin_dir = _plugin(tmp_path / "plugin", version)
    config = _config(mock_openclaw, plugin_dir)
    context = _context(tmp_path)

    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        _prepare(config, context, tmp_path)

    assert caught.value.code == "openclaw_relay_plugin_unsupported"
    assert caught.value.metadata["detected_version"] == version


def test_relay_rejects_a_folder_that_is_not_the_plugin(mock_openclaw, tmp_path):
    plugin_dir = _plugin(tmp_path / "plugin", "0.11.3", name="other-plugin")
    config = _config(mock_openclaw, plugin_dir)
    context = _context(tmp_path)

    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        _prepare(config, context, tmp_path)

    assert caught.value.code == "openclaw_relay_plugin_invalid"


def test_relay_requires_the_plugin_setting(mock_openclaw, tmp_path):
    config = _config(mock_openclaw, None)
    context = _context(tmp_path)

    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        _prepare(config, context, tmp_path)

    assert caught.value.code == "openclaw_relay_plugin_required"
    assert caught.value.metadata == {"field": "harness.settings.relay_plugin_path"}


def test_relay_resolves_a_relative_plugin_path(mock_openclaw, tmp_path):
    _plugin(tmp_path / "node_modules/nemo-relay-openclaw", "0.11.1")
    config = _config(
        mock_openclaw, None, relay_plugin_path="node_modules/nemo-relay-openclaw"
    )
    context = _context(tmp_path)

    plugin = _prepare(config, context, tmp_path)

    assert plugin.path == (tmp_path / "node_modules/nemo-relay-openclaw").resolve()


def test_relay_rejects_a_missing_plugin_path(mock_openclaw, tmp_path):
    config = _config(mock_openclaw, tmp_path / "missing")
    context = _context(tmp_path)

    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        _prepare(config, context, tmp_path)

    assert caught.value.code == "openclaw_plugin_not_found"


def test_relay_rejects_other_telemetry_providers(mock_openclaw, plugin_dir, tmp_path):
    config = _config(mock_openclaw, plugin_dir)
    context = RuntimeContext.from_mapping(
        {
            **_context(tmp_path).to_mapping(),
            "telemetry": {
                "relay_enabled": True,
                "metadata": {"telemetry_providers": ["relay", "native"]},
            },
        }
    )

    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        _prepare(config, context, tmp_path)

    assert caught.value.code == "openclaw_telemetry_unsupported"


def test_relay_rejects_ambient_user_plugin_config(mock_openclaw, plugin_dir, tmp_path):
    user_config = tmp_path / "home/.config/nemo-relay/plugins.toml"
    user_config.parent.mkdir(parents=True)
    user_config.write_text("version = 1\n")
    config = _config(mock_openclaw, plugin_dir)
    context = _context(tmp_path)

    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        _prepare(config, context, tmp_path)

    assert caught.value.code == "openclaw_relay_ambient_config"
    assert str(user_config) in caught.value.message


def test_relay_checks_ambient_config_in_the_gateway_environment(
    mock_openclaw, plugin_dir, tmp_path
):
    gateway_home = tmp_path / "gateway-home"
    user_config = gateway_home / ".config/nemo-relay/plugins.toml"
    user_config.parent.mkdir(parents=True)
    user_config.write_text("version = 1\n")
    config = _config(mock_openclaw, plugin_dir)
    context = _context(tmp_path)

    # The adapter's own HOME is clean; the Gateway's is not.
    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        _prepare(config, context, tmp_path, env={"HOME": str(gateway_home)})

    assert caught.value.code == "openclaw_relay_ambient_config"


# Plugin health


async def test_verify_accepts_a_ready_plugin():
    async def call(method, params, *, timeout):
        if method == "plugins.list":
            return {
                "plugins": [
                    {
                        "id": "nemo-relay",
                        "origin": "config",
                        "runtime": {"state": "active"},
                    }
                ]
            }
        return {
            "state": "ready",
            "initializedPluginHost": True,
            "outputs": {"atif": "enabled", "otel": "disabled"},
        }

    await relay.verify(call, timeout=1)


async def test_verify_warns_when_the_plugin_reports_a_warning(caplog):
    async def call(method, params, *, timeout):
        if method == "plugins.list":
            return {
                "plugins": [
                    {
                        "id": "nemo-relay",
                        "origin": "config",
                        "runtime": {"state": "active"},
                    }
                ]
            }
        return {
            "state": "degraded",
            "lastError": "config validation produced warnings",
            "initializedPluginHost": True,
            "outputs": {"atif": "enabled"},
        }

    with caplog.at_level(logging.WARNING):
        status = await relay.verify(call, timeout=1)

    assert status == {
        "state": "degraded",
        "reason": "config validation produced warnings",
    }
    assert "config validation produced warnings" in caplog.text


@posix_only
async def test_relay_output_carries_a_degraded_status(
    mock_openclaw, plugin_dir, tmp_path, monkeypatch
):
    # A system policy warning leaves the run working, so report it in the result.
    monkeypatch.setenv(
        "FAKE_OPENCLAW_RELAY_STATUS",
        json.dumps(
            {
                "state": "degraded",
                "lastError": "plugin host config validation produced warnings",
                "initializedPluginHost": True,
                "outputs": {"atif": "enabled"},
            }
        ),
    )
    runtime = adapter.OpenClawRuntime()
    await runtime.start(
        _payload(_config(mock_openclaw, plugin_dir), _context(tmp_path), tmp_path)
    )
    try:
        relay_runtime = runtime._relay_output()["relay_runtime"]
    finally:
        await runtime.stop()

    assert relay_runtime["status"] == {
        "state": "degraded",
        "reason": "plugin host config validation produced warnings",
    }


@pytest.mark.parametrize(
    "health",
    [
        # The plugin host failed: Relay drops every output without an error.
        {
            "state": "degraded",
            "lastError": "failed to validate NeMo Relay plugin host config",
            "initializedPluginHost": False,
            "outputs": {"atif": "degraded"},
        },
        {"state": "disabled", "initializedPluginHost": False, "outputs": {}},
        {"state": "not_initialized", "outputs": {}},
    ],
)
async def test_verify_rejects_a_plugin_without_running_outputs(health):
    async def call(method, params, *, timeout):
        if method == "plugins.list":
            return {
                "plugins": [
                    {
                        "id": "nemo-relay",
                        "origin": "config",
                        "runtime": {"state": "active"},
                    }
                ]
            }
        return health

    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        await relay.verify(call, timeout=0.01)

    assert caught.value.code == "openclaw_relay_unavailable"


@pytest.mark.parametrize(
    "plugin",
    [
        None,
        {
            "id": "nemo-relay",
            "origin": "config",
            "runtime": {"state": "error", "error": "boom"},
        },
        {"id": "nemo-relay", "origin": "global", "runtime": {"state": "active"}},
    ],
)
async def test_verify_rejects_a_plugin_that_did_not_load_from_the_setting(plugin):
    async def call(method, params, *, timeout):
        return {"plugins": [plugin] if plugin else []}

    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        await relay.verify(call, timeout=1)

    assert caught.value.code == "openclaw_relay_unavailable"
    assert caught.value.metadata["field"] == "harness.settings.relay_plugin_path"


async def test_verify_explains_a_missing_status_method():
    async def call(method, params, *, timeout):
        if method == "plugins.list":
            return {
                "plugins": [
                    {
                        "id": "nemo-relay",
                        "origin": "config",
                        "runtime": {"state": "active"},
                    }
                ]
            }
        raise adapter.lifecycle.LifecycleError(
            "session_incompatible", "Native session operation could not be confirmed"
        )

    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        await relay.verify(call, timeout=1)

    assert caught.value.code == "openclaw_relay_unavailable"
    assert caught.value.metadata == {"method": "nemoRelay.status"}
    assert "rejected its configuration" in caught.value.message


# Managed runtime lifecycle


@posix_only
async def test_relay_off_start_makes_no_relay_calls(mock_openclaw, tmp_path):
    runtime = adapter.OpenClawRuntime()
    await runtime.start(
        _payload(
            _config(mock_openclaw, None), _context(tmp_path, relay_on=False), tmp_path
        )
    )
    await runtime.stop()

    assert "plugins" not in json.loads((tmp_path / "config.json").read_text())
    assert _commands(tmp_path) == []


@posix_only
async def test_relay_start_fails_when_the_plugin_reports_no_outputs(
    mock_openclaw, plugin_dir, tmp_path, monkeypatch
):
    monkeypatch.setenv(
        "FAKE_OPENCLAW_RELAY_STATUS",
        json.dumps(
            {
                "state": "degraded",
                "lastError": "worker plugins must declare compat.worker_protocol",
                "initializedPluginHost": False,
                "outputs": {"atif": "degraded"},
            }
        ),
    )

    error = await _start_error(
        _payload(_config(mock_openclaw, plugin_dir), _context(tmp_path), tmp_path)
    )

    assert error.code == "openclaw_relay_unavailable"
    assert "worker_protocol" in error.message


@pytest.mark.skipif(
    sys.platform in {"darwin", "win32"},
    reason="Invokes the mock Gateway, like the other OpenClaw invoke tests",
)
async def test_relay_runtime_reports_artifacts_and_writes_atif_at_stop(
    mock_openclaw, plugin_dir, tmp_path, monkeypatch, caplog
):
    monkeypatch.setenv("FAKE_OPENCLAW_RELAY_ATIF", "1")
    context = _context(tmp_path)
    runtime = adapter.OpenClawRuntime()
    await runtime.start(_payload(_config(mock_openclaw, plugin_dir), context, tmp_path))
    output = tmp_path / "artifacts/relay/relay-runtime"
    try:
        # The plugin streams ATOF events during a turn.
        (output / "events.atof.jsonl").write_text("{}\n")
        result = await runtime.invoke(AgentRunRequest(input="Hello."), context)
    finally:
        with caplog.at_level(logging.WARNING):
            await runtime.stop()

    assert result.output["relay_runtime"] == {
        "enabled": True,
        "emitter": "openclaw/nemo-relay",
        "plugin_path": str(plugin_dir.resolve()),
        "plugin_version": "0.11.3",
        "plugin_config_path": str(tmp_path / "relay-config/plugins.toml"),
        "status": {"state": "ready"},
    }
    assert result.output["relay_artifacts"] == [
        {"kind": "atof", "path": str((output / "events.atof.jsonl").resolve())}
    ]
    assert len(list(output.glob("trajectory-*.atif.json"))) == 1
    assert "without writing a NeMo Relay ATIF" not in caplog.text
    assert _commands(tmp_path) == ["plugins.list", "nemoRelay.status"]


@pytest.mark.skipif(
    sys.platform in {"darwin", "win32"},
    reason="Invokes the mock Gateway, like the other OpenClaw invoke tests",
)
async def test_relay_warns_when_stop_leaves_no_atif(
    mock_openclaw, plugin_dir, tmp_path, caplog
):
    context = _context(tmp_path)
    runtime = adapter.OpenClawRuntime()
    await runtime.start(_payload(_config(mock_openclaw, plugin_dir), context, tmp_path))
    try:
        await runtime.invoke(AgentRunRequest(input="Hello."), context)
    finally:
        with caplog.at_level(logging.WARNING):
            await runtime.stop()

    assert "without writing a NeMo Relay ATIF" in caplog.text
    assert str(tmp_path / "artifacts/relay/relay-runtime") in caplog.text


@posix_only
async def test_relay_stop_without_turns_does_not_warn(
    mock_openclaw, plugin_dir, tmp_path, caplog
):
    runtime = adapter.OpenClawRuntime()
    await runtime.start(
        _payload(_config(mock_openclaw, plugin_dir), _context(tmp_path), tmp_path)
    )
    with caplog.at_level(logging.WARNING):
        await runtime.stop()

    assert "ATIF" not in caplog.text


@posix_only
@pytest.mark.parametrize("version", ["2026.11.13", "2026.12.24"])
async def test_relay_starts_on_openclaw_2026_11_13(
    mock_openclaw, plugin_dir, tmp_path, monkeypatch, version
):
    monkeypatch.setenv("FAKE_OPENCLAW_VERSION", version)
    runtime = adapter.OpenClawRuntime()
    await runtime.start(
        _payload(_config(mock_openclaw, plugin_dir), _context(tmp_path), tmp_path)
    )
    await runtime.stop()

    plugins = json.loads((tmp_path / "config.json").read_text())["plugins"]
    # 2026.11.13 renames allowPromptInjection; conversation access is unchanged.
    assert plugins["entries"]["nemo-relay"]["hooks"] == {
        "allowConversationAccess": True
    }
    assert str(plugin_dir.resolve()) in plugins["load"]["paths"]
    assert _commands(tmp_path) == ["plugins.list", "nemoRelay.status"]


@posix_only
async def test_relay_names_its_setting_when_openclaw_rejects_the_plugin_entry(
    mock_openclaw, plugin_dir, tmp_path, monkeypatch
):
    monkeypatch.setenv(
        "FAKE_OPENCLAW_CONFIG_ISSUES",
        json.dumps(
            [
                {
                    "path": "plugins.entries.nemo-relay.config.plugins",
                    "message": "unknown component key",
                }
            ]
        ),
    )

    error = await _start_error(
        _payload(_config(mock_openclaw, plugin_dir), _context(tmp_path), tmp_path)
    )

    assert error.code == "openclaw_invalid_configuration"
    assert error.metadata["field"] == "harness.settings.relay_plugin_path"


@pytest.mark.parametrize(
    ("native_path", "field"),
    [
        ("plugins.load.paths.1", "harness.settings.relay_plugin_path"),
        ("plugins.load.paths[1]", "harness.settings.relay_plugin_path"),
        ("plugins.load.paths.0", "harness.settings.plugins.external.paths"),
        ("plugins.entries.nemo-relay.enabled", "harness.settings.relay_plugin_path"),
    ],
)
def test_relay_load_path_issues_name_the_relay_setting(native_path, field):
    assert (
        adapter._plugin_setting_field(
            {},
            native_path,
            load_paths=["/plugins/mine", "/plugins/nemo-relay-openclaw"],
            relay_path="/plugins/nemo-relay-openclaw",
        )
        == field
    )


def test_relay_off_keeps_plugin_issue_fields():
    assert (
        adapter._plugin_setting_field({}, "plugins.entries.nemo-relay.enabled")
        == "harness.settings.plugins"
    )


# Shared and caller-owned Gateways


@posix_only
async def test_relay_prepared_service_marks_its_connection(
    mock_openclaw, plugin_dir, tmp_path
):
    connection = tmp_path / "service/connection.json"
    service = adapter.OpenClawRuntime()
    await service.start(
        _payload(
            _config(mock_openclaw, plugin_dir),
            _context(tmp_path, "service-1"),
            tmp_path,
            service={"operation": "prepare", "connection_path": str(connection)},
        )
    )
    try:
        assert json.loads(connection.read_text())["relay"] is True
        entry = json.loads((tmp_path / "config.json").read_text())["plugins"]["entries"]
        atif = entry["nemo-relay"]["config"]["plugins"]["components"][0]["config"][
            "atif"
        ]
        # The service's own Relay configuration owns the output folders.
        assert atif["output_directory"] == str(tmp_path / "artifacts/relay/service-1")

        runtime = adapter.OpenClawRuntime()
        await runtime.start(
            _payload(
                _config(mock_openclaw, None),
                _context(tmp_path, "runtime-a"),
                tmp_path,
                service={
                    "operation": "connect",
                    "service_id": "service-1",
                    "connection_path": str(connection),
                },
            )
        )
        assert runtime._relay_output() == {
            "relay_runtime": {
                "enabled": True,
                "emitter": "openclaw/nemo-relay",
                "gateway": "service",
            }
        }
        await runtime.stop()
    finally:
        await service.stop()


@posix_only
async def test_relay_connect_rejects_a_service_without_relay(
    mock_openclaw, tmp_path, monkeypatch
):
    connection = tmp_path / "service/connection.json"
    service = adapter.OpenClawRuntime()
    await service.start(
        _payload(
            _config(mock_openclaw, None),
            _context(tmp_path, "service-1", relay_on=False),
            tmp_path,
            service={"operation": "prepare", "connection_path": str(connection)},
        )
    )
    try:
        assert "relay" not in json.loads(connection.read_text())
        error = await _start_error(
            _payload(
                _config(mock_openclaw, None),
                _context(tmp_path, "runtime-a"),
                tmp_path,
                service={
                    "operation": "connect",
                    "service_id": "service-1",
                    "connection_path": str(connection),
                },
            )
        )
    finally:
        await service.stop()

    assert error.code == "openclaw_relay_service_mismatch"


@posix_only
async def test_relay_connect_checks_providers_and_allows_a_relay_off_runtime(
    mock_openclaw, plugin_dir, tmp_path
):
    connection = tmp_path / "service/connection.json"
    service = adapter.OpenClawRuntime()
    await service.start(
        _payload(
            _config(mock_openclaw, plugin_dir),
            _context(tmp_path, "service-1"),
            tmp_path,
            service={"operation": "prepare", "connection_path": str(connection)},
        )
    )
    connect = {
        "operation": "connect",
        "service_id": "service-1",
        "connection_path": str(connection),
    }
    try:
        mixed = RuntimeContext.from_mapping(
            {
                **_context(tmp_path, "runtime-a").to_mapping(),
                "telemetry": {
                    "relay_enabled": True,
                    "metadata": {"telemetry_providers": ["relay", "native"]},
                },
            }
        )
        error = await _start_error(
            _payload(_config(mock_openclaw, None), mixed, tmp_path, service=connect)
        )
        assert error.code == "openclaw_telemetry_unsupported"

        # The service's plugin still records a Relay-off runtime's turns.
        runtime = adapter.OpenClawRuntime()
        await runtime.start(
            _payload(
                _config(mock_openclaw, None),
                _context(tmp_path, "runtime-b", relay_on=False),
                tmp_path,
                service=connect,
            )
        )
        assert runtime._relay_output() == {}
        await runtime.stop()
    finally:
        await service.stop()


async def test_relay_rejects_a_caller_owned_gateway(tmp_path):
    config = AgentConfig.from_mapping(
        {"models": {"default": {"provider": "test", "model": "fabric-echo"}}}
    )

    error = await _start_error(
        _payload(
            config,
            _context(tmp_path),
            tmp_path,
            service={
                "operation": "attach",
                "connection_path": str(tmp_path / "attached.json"),
                "reference": {
                    "adapter_id": "nvidia.fabric.openclaw",
                    "service_type": "openclaw_gateway",
                    "connection": {
                        "gateway_url": "http://127.0.0.1:9",
                        "gateway_token_env": "ATTACHED_TOKEN",
                    },
                },
            },
        )
    )

    assert error.code == "openclaw_relay_requires_managed_gateway"


def test_attach_rejects_the_relay_plugin_setting(tmp_path):
    config = AgentConfig.from_mapping(
        {
            "harness": {"settings": {"relay_plugin_path": str(tmp_path)}},
            "models": {"default": {"provider": "test", "model": "fabric-echo"}},
        }
    )

    with pytest.raises(adapter.lifecycle.LifecycleError) as caught:
        adapter._validate_attach_config(config)

    assert caught.value.metadata == {"fields": ["harness.settings.relay_plugin_path"]}


# Descriptor


def test_descriptor_declares_relay_telemetry(repo_root):
    descriptor = json.loads(
        (
            repo_root / "adapters/python/openclaw/openclaw.fabric-adapter.json"
        ).read_text()
    )

    assert descriptor["telemetry"] == {
        "providers": {"relay": {"outputs": ["atif", "otel", "openinference"]}}
    }
    assert descriptor["settings_schema"]["properties"]["relay_plugin_path"] == {
        "type": "string",
        "minLength": 1,
        "description": descriptor["settings_schema"]["properties"]["relay_plugin_path"][
            "description"
        ],
    }
