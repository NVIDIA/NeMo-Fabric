# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for durable Hermes plugins and passive inspection."""

import json
from pathlib import Path
from unittest.mock import MagicMock
import subprocess

import pytest

from nemo_fabric_adapter_contract.models import AgentConfig, RuntimeContext
from nemo_fabric_adapters.common.lifecycle import LifecycleError
from nemo_fabric_adapters.hermes import configuration, plugins


@pytest.fixture(name="plugin_config")
def plugin_config_fixture():
    return AgentConfig.from_mapping(
        {
            "models": {"default": {"provider": "openai", "model": "test"}},
            "runtime": {},
            "harness": {"settings": {}},
        }
    )


@pytest.fixture(name="plugin_context")
def plugin_context_fixture(tmp_path):
    return RuntimeContext.from_mapping(
        {
            "runtime_id": "runtime-plugins",
            "invocation_id": "invoke-1",
            "request_id": "request-1",
            "state_dir": str(tmp_path / "state"),
            "environment": {
                "environment_id": "env-1",
                "provider": "local",
                "workspace": str(tmp_path),
                "control_location": "external_control",
                "ownership": "caller_owned",
            },
            "artifacts": {"root": str(tmp_path / "artifacts")},
        }
    )


@pytest.fixture(name="managed_environment")
def managed_environment_fixture(tmp_path, monkeypatch):
    from nemo_fabric_adapters.hermes import plugin_environment
    import importlib.metadata

    home, selected, site = (
        tmp_path / "home",
        tmp_path / "environment",
        tmp_path / "site",
    )
    home.mkdir()
    site.mkdir()
    (home / "config.yaml").write_text(
        "plugins: {enabled: [agent-plugin], disabled: [agent-off]}\n"
    )
    version = importlib.metadata.version("nemo-fabric-adapters-hermes")
    for name in (
        "nemo-fabric-adapters-hermes",
        "nemo-fabric-adapters-common",
        "nemo-fabric-adapter-contract",
        "nemo-fabric-evidence",
    ):
        metadata = site / (name.replace("-", "_") + "-" + version + ".dist-info")
        metadata.mkdir()
        (metadata / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
        )
    api = MagicMock()
    api.committed_venv.return_value = selected
    api.site_packages.return_value = site
    api.venv_command.side_effect = lambda selected, options: [
        str(selected / "bin/python"),
        *options,
    ]
    monkeypatch.setattr(plugin_environment, "_environment_api", lambda: api)
    from importlib.util import find_spec

    if find_spec("hermes_cli") is None:
        monkeypatch.setattr(
            plugin_environment, "_verify_support_selection", lambda *_, **__: None
        )
    else:
        monkeypatch.setenv("HERMES_HOME", str(home))
    verify = MagicMock()
    monkeypatch.setattr(plugin_environment.subprocess, "run", verify)
    return home, api, verify


def test_config_regeneration_preserves_agent_plugin_choices(tmp_path, plugin_config):
    path = tmp_path / "config.yaml"
    (tmp_path / plugins.SETTINGS_RECORD).write_text("{}")
    path.write_text(
        "plugins:\n  enabled: [agent-on]\n  disabled: [agent-off]\n  entries:\n    agent-on:\n      settings: {greeting: hello}\n"
    )
    _, result = configuration.write_hermes_config(
        plugin_config, tmp_path, workspace=str(tmp_path)
    )
    assert result["plugins"]["enabled"] == ["agent-on"]
    assert result["plugins"]["disabled"] == ["agent-off"]
    assert result["plugins"]["entries"]["agent-on"]["settings"] == {"greeting": "hello"}


def test_removed_fabric_setting_preserves_unrelated_agent_choice(
    tmp_path, plugin_config
):
    plugin_config.harness.settings = {
        "plugins": {"bundled": {"entries": {"owned": {"enabled": True}}}}
    }
    path, _ = configuration.write_hermes_config(
        plugin_config, tmp_path, workspace=str(tmp_path)
    )
    path.write_text("plugins:\n  enabled: [owned, agent-on]\n  disabled: [agent-off]\n")
    plugin_config.harness.settings = {}
    _, result = configuration.write_hermes_config(
        plugin_config, tmp_path, workspace=str(tmp_path)
    )
    assert result["plugins"]["enabled"] == ["agent-on"]
    assert result["plugins"]["disabled"] == ["agent-off"]


def test_explicit_fabric_setting_wins_without_erasing_other_choices(
    tmp_path, plugin_config
):
    (tmp_path / plugins.SETTINGS_RECORD).write_text("{}")
    (tmp_path / "config.yaml").write_text("plugins:\n  enabled: [agent-on, owned]\n")
    plugin_config.harness.settings = {
        "plugins": {"bundled": {"entries": {"owned": {"enabled": False}}}}
    }
    _, result = configuration.write_hermes_config(
        plugin_config, tmp_path, workspace=str(tmp_path)
    )
    assert result["plugins"]["enabled"] == ["agent-on"]
    assert result["plugins"]["disabled"] == ["owned"]


@pytest.mark.parametrize("missing", ["state_dir", "artifacts", "sdk"])
def test_plugin_enablement_requires_durable_cold_resume(
    plugin_config, plugin_context, missing
):
    if missing == "state_dir":
        plugin_context.state_dir = None
    elif missing == "artifacts":
        plugin_context.artifacts.root = None
    else:
        plugin_config.harness.settings = {"sdk": {"enabled": False}}
    with pytest.raises(LifecycleError) as caught:
        plugins.validate_persistence(plugin_config, plugin_context, ["agent-on"])
    assert caught.value.code == "hermes_plugin_persistence_required"
    assert "keep_state" in str(caught.value)


def test_empty_plugin_selection_does_not_require_persistence(
    plugin_config, plugin_context
):
    plugin_context.state_dir = None
    plugins.validate_persistence(plugin_config, plugin_context, [])


def test_runtime_support_name_is_reserved():
    with pytest.raises(LifecycleError, match="reserved"):
        plugins.native_section({"plugins_enabled": ["fabric-runtime-support"]})


def test_inspection_option_is_not_written_as_a_native_hermes_control():
    assert plugins.native_section({"plugins": {"auto_inspect": False}}) == {}


def test_no_selected_environment_never_creates_support_state(tmp_path, monkeypatch):
    from nemo_fabric_adapters.hermes import plugin_environment

    api = MagicMock()
    api.committed_venv.return_value = None
    monkeypatch.setattr(plugin_environment, "_environment_api", lambda: api)
    plugin_environment.prepare(tmp_path, relay_enabled=False)
    api.sync_venv.assert_not_called()
    assert list(tmp_path.iterdir()) == []


def test_support_preparation_preserves_agent_choices_and_reuses_the_environment(
    managed_environment,
):
    from nemo_fabric_adapters.hermes import plugin_environment

    home, api, verify = managed_environment
    plugin_environment.prepare(home, relay_enabled=True)
    assert plugins.read_native_section(home)["enabled"] == [
        "agent-plugin",
        "fabric-runtime-support",
    ]
    assert plugins.read_native_section(home)["disabled"] == ["agent-off"]
    assert (
        "[relay]==" in (home / "plugins/fabric-runtime-support/plugin.yaml").read_text()
    )
    api.sync_venv.assert_not_called()
    api.sync_venv.reset_mock()
    plugin_environment.prepare(home, relay_enabled=True)
    api.sync_venv.assert_not_called()
    assert verify.call_count == 2


def test_disabled_support_is_repaired_without_disabling_the_agent_plugin(
    managed_environment,
):
    from nemo_fabric_adapters.hermes import plugin_environment

    home, api, _ = managed_environment
    plugin_environment.prepare(home, relay_enabled=False)
    (home / "config.yaml").write_text(
        "plugins: {enabled: [agent-plugin], disabled: [fabric-runtime-support, agent-off]}\n"
    )
    plugin_environment.prepare(home, relay_enabled=False)
    assert plugins.read_native_section(home)["enabled"] == [
        "agent-plugin",
        "fabric-runtime-support",
    ]
    assert plugins.read_native_section(home)["disabled"] == ["agent-off"]


@pytest.mark.parametrize("failure", ["resolver", "verification"])
def test_support_failures_are_explicit_and_do_not_expose_package_source_secrets(
    managed_environment, failure
):
    from nemo_fabric_adapters.hermes import plugin_environment

    home, api, verify = managed_environment
    if failure == "resolver":
        verify.side_effect = subprocess.CalledProcessError(1, ["python"])
        api.sync_venv.side_effect = RuntimeError(
            "https://credential:secret@package-source.invalid"
        )
    else:
        verify.side_effect = subprocess.CalledProcessError(1, ["python"])
    with pytest.raises(LifecycleError) as caught:
        plugin_environment.prepare(home, relay_enabled=False)
    api.sync_venv.assert_called_once_with()
    assert verify.call_count == (1 if failure == "resolver" else 2)
    assert caught.value.code == "hermes_support_environment_failed"
    assert "credential" not in caught.value.message
    assert "secret" not in caught.value.message
    import traceback

    assert "credential" not in "".join(traceback.format_exception(caught.value))


def test_unchanged_state_skips_deep_inspection(tmp_path, monkeypatch):
    from nemo_fabric_adapters.hermes import plugin_environment

    inspect = MagicMock(return_value={"plugins": [], "restart_required": False})
    monkeypatch.setattr(plugin_environment, "inspect_state", inspect)
    monitor = plugin_environment.PluginMonitor(tmp_path, enabled=True)
    assert monitor.check()["restart_required"] is False
    assert monitor.check()["restart_required"] is False
    inspect.assert_called_once()
    (tmp_path / "config.yaml").write_text("plugins: {enabled: [new]}\n")
    monitor.check()
    assert inspect.call_count == 2


def test_disabled_automatic_inspection_never_runs_deep_checks(tmp_path, monkeypatch):
    from nemo_fabric_adapters.hermes import plugin_environment

    inspect = MagicMock()
    monkeypatch.setattr(plugin_environment, "inspect_state", inspect)
    monitor = plugin_environment.PluginMonitor(tmp_path, enabled=False)
    assert monitor.check() is None
    inspect.assert_not_called()


def test_inspection_waits_for_publication_without_repairing(tmp_path, monkeypatch):
    from nemo_fabric_adapters.hermes import plugin_environment

    state = tmp_path / "installs" / "install-key"
    state.mkdir(parents=True)
    (state / "publication.json").write_text(json.dumps({"committed": False}))
    inspect = MagicMock()
    monkeypatch.setattr(plugin_environment, "inspect_state", inspect)
    monitor = plugin_environment.PluginMonitor(tmp_path, enabled=True)
    assert monitor.check() is None
    inspect.assert_not_called()


def test_bootstrap_cannot_replace_the_adapter_process(monkeypatch):
    from nemo_fabric_adapters.hermes import plugin_environment

    def import_bootstrap(name):
        import os

        os.execv("/should-not-run", ["/should-not-run"])

    monkeypatch.setattr(plugin_environment.importlib, "import_module", import_bootstrap)
    with pytest.raises(LifecycleError) as caught:
        plugin_environment.bootstrap()
    assert caught.value.code == "hermes_support_environment_failed"


def test_bootstrap_disables_source_update_completion_only_during_import(monkeypatch):
    import os
    from nemo_fabric_adapters.hermes import plugin_environment

    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "original")

    def import_bootstrap(name):
        assert os.environ["HERMES_DISABLE_LAZY_INSTALLS"] == "1"

    monkeypatch.setattr(plugin_environment.importlib, "import_module", import_bootstrap)
    plugin_environment.bootstrap()
    assert os.environ["HERMES_DISABLE_LAZY_INSTALLS"] == "original"


def test_plugin_result_does_not_expose_native_exception_text():
    listed = [
        {
            "name": "broken",
            "key": "broken",
            "enabled": True,
            "error": "credential=never-expose-this",
            "source": "user",
        }
    ]
    result = plugins.observed_plugins(["broken"], listed)
    assert result == [
        {
            "name": "broken",
            "enabled": True,
            "loaded": False,
            "error": {
                "code": "hermes_plugin_load_failed",
                "message": "Enabled plugin failed to load",
            },
        }
    ]
    assert "never-expose-this" not in json.dumps(result)


@pytest.mark.parametrize(
    "command",
    [
        "hermes plugins enable example",
        "python -m hermes_cli.main plugins install example",
        "cd /workspace && hermes plugins enable example",
    ],
)
def test_late_plugin_enablement_returns_a_tool_refusal_without_retention(
    plugin_config, plugin_context, command
):
    plugin_context.state_dir = None
    refusal = plugins.validate_enabling_tool(
        plugin_config, plugin_context, "terminal", {"command": command}
    )
    assert refusal["action"] == "block"
    assert "runtime.keep_state" in refusal["message"]


def test_late_plugin_enablement_is_allowed_with_retention(
    plugin_config, plugin_context
):
    assert (
        plugins.validate_enabling_tool(
            plugin_config,
            plugin_context,
            "terminal",
            {"command": "hermes plugins enable example"},
        )
        is None
    )


@pytest.mark.parametrize("registered_enabled", [False, True])
def test_an_enabled_plugin_load_error_does_not_trigger_restart(
    tmp_path, monkeypatch, registered_enabled
):
    pytest.importorskip("run_agent")
    from hermes_cli import plugins as native_plugins
    from hermes_cli import plugins_loader
    from hermes_cli.plugins_manifest import PluginManifest
    from nemo_fabric_adapters.hermes import plugin_environment

    (tmp_path / "config.yaml").write_text("plugins: {enabled: [broken]}\n")
    manifest = PluginManifest(name="broken")
    manager = MagicMock()
    manager.list_plugins.return_value = [
        {
            "name": "broken",
            "key": "broken",
            "enabled": registered_enabled,
            "error": "bad code",
        }
    ]
    monkeypatch.setattr(native_plugins, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(
        native_plugins, "collect_directory_manifests", lambda: [manifest]
    )
    monkeypatch.setattr(
        plugins_loader,
        "missing_python_dependencies",
        lambda manifest: [],
        raising=False,
    )
    assert plugin_environment.inspect_state(tmp_path)["restart_required"] is False


@pytest.mark.parametrize("prior_disabled", [False, True])
def test_newly_enabled_plugin_restarts_from_a_native_selection_placeholder(
    tmp_path, monkeypatch, prior_disabled
):
    pytest.importorskip("run_agent")
    from hermes_cli import plugins as native_plugins, plugins_loader
    from hermes_cli.plugins_discovery import gate_manifest
    from hermes_cli.plugins_manifest import PluginManifest
    from nemo_fabric_adapters.hermes import plugin_environment

    (tmp_path / "config.yaml").write_text("plugins: {enabled: [new-plugin]}\n")
    manifest = PluginManifest(name="new-plugin")
    skipped = gate_manifest(
        manifest, {"new-plugin"} if prior_disabled else set(), set()
    )
    assert skipped.action == "placeholder"
    manager = MagicMock()
    manager.list_plugins.return_value = [
        {"key": "new-plugin", "enabled": False, "error": skipped.error}
    ]
    monkeypatch.setattr(native_plugins, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(
        native_plugins, "collect_directory_manifests", lambda: [manifest]
    )
    monkeypatch.setattr(
        plugins_loader, "missing_python_dependencies", lambda _item: [], raising=False
    )
    assert plugin_environment.inspect_state(tmp_path)["restart_required"]


def test_exact_manifest_key_wins_over_a_duplicate_bare_name(tmp_path, monkeypatch):
    pytest.importorskip("run_agent")
    from hermes_cli import plugins as native_plugins, plugins_loader
    from hermes_cli.plugins_manifest import PluginManifest
    from nemo_fabric_adapters.hermes import plugin_environment

    (tmp_path / "config.yaml").write_text("plugins: {enabled: [formatter]}\n")
    exact = PluginManifest(name="formatter", version="1")
    categorized = PluginManifest(name="formatter", version="2", key="extras/formatter")
    manager = MagicMock()
    manager.list_plugins.return_value = [
        {"name": "formatter", "key": "formatter", "enabled": True, "version": "1"},
        {
            "name": "formatter",
            "key": "extras/formatter",
            "enabled": False,
            "version": "2",
        },
    ]
    manager._plugins = {"formatter": MagicMock(manifest=exact)}
    monkeypatch.setattr(native_plugins, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(
        native_plugins, "collect_directory_manifests", lambda: [exact, categorized]
    )
    monkeypatch.setattr(
        plugins_loader, "missing_python_dependencies", lambda _item: [], raising=False
    )
    assert not plugin_environment.inspect_state(tmp_path)["restart_required"]


def test_resolver_child_output_does_not_reach_adapter_diagnostics(
    monkeypatch, capfd, tmp_path
):
    import sys
    from nemo_fabric_adapters.hermes import plugin_environment

    run = subprocess.run

    def resolver_child(argv, **kwargs):
        return run(
            [
                sys.executable,
                "-c",
                "import os; os.write(1, b'private-stdout'); os.write(2, b'private-stderr')",
            ],
            **kwargs,
        )

    child = MagicMock(side_effect=resolver_child)
    monkeypatch.setattr(plugin_environment.subprocess, "run", child)
    plugin_environment._sync_environment(tmp_path)
    child.assert_called_once()
    captured = capfd.readouterr()
    assert all(
        marker not in captured.out + captured.err
        for marker in ("private-stdout", "private-stderr")
    )


def test_tool_refusal_survives_native_rediscovery(plugin_config, plugin_context):
    plugin_context.state_dir = None
    manager = MagicMock()
    manager._hooks = {"pre_tool_call": [{"action": "warn"}]}
    manager.invoke_hook.side_effect = lambda name, **_: manager._hooks.get(name, [])
    original_hook = manager.invoke_hook
    restore = plugins.install_tool_guard(
        manager,
        lambda name, args: plugins.validate_enabling_tool(
            plugin_config, plugin_context, name, args
        ),
    )
    manager._hooks.clear()
    result = manager.invoke_hook(
        "pre_tool_call",
        tool_name="terminal",
        args={"command": "hermes plugins enable example"},
    )
    assert result[0]["action"] == "block"
    restore()
    assert manager.invoke_hook is original_hook
    assert manager.invoke_hook("pre_tool_call", tool_name="terminal", args={}) == []


def test_native_host_rejects_late_plugin_enablement_without_sdk_resume(plugin_config):
    from nemo_fabric_adapters.hermes import native

    manager = MagicMock()
    manager.invoke_hook.return_value = []
    native.configure_plugin_guard(plugin_config, manager=manager)
    result = manager.invoke_hook(
        "pre_tool_call",
        tool_name="terminal",
        args={"command": "hermes plugins enable example"},
    )
    assert result[0]["action"] == "block"
    assert "cold-resume" in result[0]["message"]


def test_updated_loaded_plugin_requires_activation(tmp_path, monkeypatch):
    pytest.importorskip("run_agent")
    from hermes_cli import plugins as native_plugins, plugins_loader
    from hermes_cli.plugins_manifest import PluginManifest
    from nemo_fabric_adapters.hermes import plugin_environment

    (tmp_path / "config.yaml").write_text("plugins: {enabled: [updated]}\n")
    manifest = PluginManifest(name="updated", version="2.0")
    manager = MagicMock()
    manager.list_plugins.return_value = [
        {
            "name": "updated",
            "key": "updated",
            "enabled": True,
            "version": "1.0",
            "error": None,
        }
    ]
    monkeypatch.setattr(native_plugins, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(
        native_plugins, "collect_directory_manifests", lambda: [manifest]
    )
    monkeypatch.setattr(
        plugins_loader,
        "missing_python_dependencies",
        lambda manifest: [],
        raising=False,
    )
    assert plugin_environment.inspect_state(tmp_path)["restart_required"] is True


def test_retained_plugin_start_failure_does_not_publish_native_secrets():
    listed = [
        {
            "name": "retained",
            "key": "retained",
            "enabled": True,
            "error": "cannot fetch https://credential:private-token@packages.invalid",
        }
    ]
    with pytest.raises(LifecycleError) as caught:
        plugins.check_enabled([("Hermes retained plugins", "retained")], listed)
    assert caught.value.code == "hermes_plugin_unavailable"
    assert "private-token" not in str(caught.value)
    assert "private-token" not in json.dumps(caught.value.metadata)


@pytest.fixture(name="platform_text_io", params=["\n", "\r\n"], ids=["lf", "crlf"])
def platform_text_io_fixture(monkeypatch, request):
    original = plugins.os.fdopen

    def fdopen(descriptor, mode="r", *args, **kwargs):
        if "b" not in mode:
            kwargs.setdefault("newline", request.param)
        return original(descriptor, mode, *args, **kwargs)

    monkeypatch.setattr(plugins.os, "fdopen", fdopen)


@pytest.mark.usefixtures("platform_text_io")
@pytest.mark.parametrize("interruption", ["config", "ownership"])
@pytest.mark.parametrize("edited_model", [False, True])
def test_plugin_ownership_recovers_interrupted_publication(
    tmp_path, plugin_config, monkeypatch, interruption, edited_model
):
    plugin_config.harness.settings = {"plugins_enabled": ["owned"]}
    configuration.write_hermes_config(plugin_config, tmp_path, workspace=str(tmp_path))
    plugin_config.harness.settings = {}
    original = plugins.os.replace
    failed = False

    def replace(source, target):
        nonlocal failed
        expected = (
            "config.yaml" if interruption == "config" else plugins.SETTINGS_RECORD
        )
        if Path(target).name == expected and not failed:
            failed = True
            raise OSError("publication interrupted")
        return original(source, target)

    monkeypatch.setattr(plugins.os, "replace", replace)
    with pytest.raises(OSError):
        configuration.write_hermes_config(
            plugin_config, tmp_path, workspace=str(tmp_path)
        )
    assert failed
    if edited_model:
        with (tmp_path / "config.yaml").open("a", encoding="utf-8") as file:
            file.write("\n# unrelated edit\nunrelated_option: updated\n")
    _, resumed = configuration.write_hermes_config(
        plugin_config, tmp_path, workspace=str(tmp_path)
    )
    assert "owned" not in resumed.get("plugins", {}).get("enabled", [])


def test_first_managed_write_recovers_shadowed_agent_alias(
    tmp_path, plugin_config, monkeypatch
):
    folder = tmp_path / "plugins/browser-firecrawl"
    folder.mkdir(parents=True)
    (folder / "plugin.yaml").write_text("name: firecrawl\n")
    (folder.parent / ".install-metadata.json").write_text(
        json.dumps({"browser-firecrawl": {"source": "inert-fixture"}})
    )
    (tmp_path / "config.yaml").write_text("plugins: {enabled: [browser-firecrawl]}\n")
    manifest = MagicMock()
    manifest.name = "firecrawl"
    monkeypatch.setattr(
        plugins, "_directory_manifest_winners", lambda: {"browser/firecrawl": manifest}
    )
    monkeypatch.setattr(
        plugins,
        "_manifest_selection_names",
        lambda key, item: {key, item.name, "browser-firecrawl"},
    )

    plugin_config.harness.settings = {
        "plugins": {"bundled": {"entries": {"browser/firecrawl": {"enabled": False}}}}
    }
    original = plugins.os.replace
    with monkeypatch.context() as interrupted:

        def replace(source, target):
            if Path(target).name == plugins.SETTINGS_RECORD:
                raise OSError("ownership publication interrupted")
            return original(source, target)

        interrupted.setattr(plugins.os, "replace", replace)
        with pytest.raises(OSError, match="ownership publication interrupted"):
            configuration.write_hermes_config(
                plugin_config, tmp_path, workspace=str(tmp_path)
            )
    assert not (tmp_path / plugins.SETTINGS_RECORD).exists()
    assert plugins.read_native_section(tmp_path)["disabled"] == ["browser/firecrawl"]
    legacy_filter = MagicMock(wraps=plugins._legacy_agent_choices)
    monkeypatch.setattr(plugins, "_legacy_agent_choices", legacy_filter)
    configuration.write_hermes_config(plugin_config, tmp_path, workspace=str(tmp_path))
    legacy_filter.assert_not_called()
    plugin_config.harness.settings = {}
    _, recovered = configuration.write_hermes_config(
        plugin_config, tmp_path, workspace=str(tmp_path)
    )
    assert recovered["plugins"]["enabled"] == ["browser-firecrawl"]


@pytest.mark.parametrize("manifest", ["plugin.yaml", "plugin.json"])
def test_legacy_selection_is_removed_but_verified_agent_install_survives(
    tmp_path, plugin_config, manifest
):
    home = tmp_path
    (home / "config.yaml").write_text("plugins: {enabled: [old-mounted, installed]}\n")
    target = home / "plugins/installed"
    target.mkdir(parents=True)
    (target / manifest).write_text(json.dumps({"name": "installed", "version": "1"}))
    (home / "plugins/.install-metadata.json").write_text(
        json.dumps(
            {
                "installed": {
                    "source": "https://example.invalid/plugin",
                    "revision": "a" * 40,
                }
            }
        )
    )
    _, result = configuration.write_hermes_config(
        plugin_config, home, workspace=str(home)
    )
    assert result["plugins"]["enabled"] == ["installed"]
    assert (home / plugins.SETTINGS_RECORD).is_file()


def test_effective_selection_is_pure_and_applies_explicit_disables(
    tmp_path, plugin_config
):
    plugin_config.harness.settings = {"plugins_enabled": ["owned"]}
    path, _ = configuration.write_hermes_config(
        plugin_config, tmp_path, workspace=str(tmp_path)
    )
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    settings = {"plugins": {"bundled": {"entries": {"owned": {"enabled": False}}}}}
    merged = plugins.merge_native_section(tmp_path, settings)
    assert "owned" not in merged.get("enabled", [])
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}


def test_support_preparation_can_retry_after_a_support_file_write_fails(
    managed_environment, monkeypatch
):
    from nemo_fabric_adapters.hermes import plugin_environment

    home, api, verify = managed_environment
    original = Path.write_text
    failed = False

    def write(path, *args, **kwargs):
        nonlocal failed
        if path.name == "plugin.yaml" and not failed:
            failed = True
            raise OSError("disk full")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write)
    with pytest.raises(LifecycleError):
        plugin_environment.prepare(home, relay_enabled=False)
    plugin_environment.prepare(home, relay_enabled=False)
    support = home / "plugins" / plugins.SUPPORT_PLUGIN / "plugin.yaml"
    assert f"name: {plugins.SUPPORT_PLUGIN}" in support.read_text()
    committed = plugins.read_native_section(home)
    assert plugins.SUPPORT_PLUGIN in committed.get("enabled", [])
    assert plugins.SUPPORT_PLUGIN not in committed.get("disabled", [])
    api.sync_venv.assert_not_called()


def test_support_retries_missing_extras_after_failed_sync(managed_environment):
    from nemo_fabric_adapters.hermes import plugin_environment

    home, api, verify = managed_environment
    api.sync_venv.side_effect = [RuntimeError("failed sync"), None]
    verify.side_effect = [
        subprocess.CalledProcessError(1, ["python"]),
        subprocess.CalledProcessError(1, ["python"]),
        None,
    ]
    with pytest.raises(LifecycleError):
        plugin_environment.prepare(home, relay_enabled=True)
    plugin_environment.prepare(home, relay_enabled=True)
    assert api.sync_venv.call_count == 2


def test_inspection_works_without_new_dependency_helpers(tmp_path, monkeypatch):
    pytest.importorskip("run_agent")
    from hermes_cli import plugins as native, plugins_loader
    from nemo_fabric_adapters.hermes import plugin_environment

    (tmp_path / "config.yaml").write_text("plugins: {enabled: [new]}\n")
    manifest = MagicMock()
    manifest.name = "new"
    manager = MagicMock()
    manager.list_plugins.return_value = []
    monkeypatch.setattr(native, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(native, "collect_directory_manifests", lambda: [manifest])
    monkeypatch.delattr(plugins_loader, "missing_python_dependencies", raising=False)
    monkeypatch.delattr(
        plugins_loader, "installed_in_selected_environment", raising=False
    )
    assert (
        plugin_environment.PluginMonitor(tmp_path, enabled=True).check()[
            "restart_required"
        ]
        is True
    )


def test_successful_inspection_clears_previous_error(plugin_config, plugin_context):
    from nemo_fabric_adapters.hermes.adapter import HermesRuntime

    runtime = HermesRuntime()
    runtime._agent_config, runtime._runtime_context = plugin_config, plugin_context
    runtime._plugin_monitor = MagicMock()
    runtime._plugin_monitor.check.side_effect = [
        LifecycleError("hermes_invalid_config", "bad config"),
        {"plugins": [], "restart_required": False},
    ]
    assert runtime._plugin_observation() is None
    assert runtime._plugin_validation_error is not None
    assert runtime._plugin_observation() is None
    assert runtime._plugin_validation_error is None


def test_internal_support_plugin_does_not_require_sdk_execution(
    plugin_config, plugin_context
):
    plugin_context.state_dir = None
    plugins.validate_persistence(
        plugin_config, plugin_context, [plugins.SUPPORT_PLUGIN]
    )


def test_interrupted_support_config_write_keeps_published_config_and_ownership(
    managed_environment, monkeypatch
):
    import io
    from nemo_fabric_adapters.hermes import plugin_environment

    home, api, verify = managed_environment
    record = home / plugins.SETTINGS_RECORD
    record.write_text('{"enabled": ["owned"]}')
    before, ownership = (home / "config.yaml").read_bytes(), record.read_bytes()
    original = io.open

    def open_file(file, mode="r", *args, **kwargs):
        stream = original(file, mode, *args, **kwargs)
        if "w" not in mode or not (
            isinstance(file, int) or Path(file) == home / "config.yaml"
        ):
            return stream
        wrapped = MagicMock(wraps=stream)
        wrapped.__enter__.return_value = wrapped
        wrapped.__exit__.side_effect = stream.__exit__

        def write(text):
            stream.write(text[:12])
            stream.flush()
            raise OSError("interrupted config write")

        wrapped.write.side_effect = write
        return wrapped

    with monkeypatch.context() as patch:
        patch.setattr(io, "open", open_file)
        with pytest.raises(LifecycleError):
            plugin_environment.prepare(home, relay_enabled=False)
    assert (home / "config.yaml").read_bytes() == before
    assert record.read_bytes() == ownership
    plugin_environment.prepare(home, relay_enabled=False)
    assert plugins.SUPPORT_PLUGIN in plugins.read_native_section(home)["enabled"]
    assert record.read_bytes() == ownership


@pytest.mark.parametrize("failure", ["utf8", "read"])
def test_retained_config_read_failures_have_a_structured_code(
    tmp_path, monkeypatch, failure
):
    path = tmp_path / "config.yaml"
    failed_read = MagicMock()
    if failure == "utf8":
        path.write_bytes(b"\xff")
    else:
        path.write_text("plugins: {enabled: [test-plugin]}\n")
        original = Path.read_text

        def read(selected, *args, **kwargs):
            if selected == path:
                failed_read()
                raise PermissionError("private native path")
            return original(selected, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", read)
    with pytest.raises(LifecycleError) as caught:
        plugins.read_native_section(tmp_path)
    assert caught.value.code == "hermes_invalid_config"
    assert "private native path" not in str(caught.value)
    if failure == "read":
        failed_read.assert_called_once()


@pytest.mark.parametrize(
    "section",
    [
        {"enabled": "plugin"},
        {"disabled": 1},
        {"enabled": [{}]},
        {"entries": []},
        {"entries": {"plugin": None}},
    ],
)
def test_retained_config_rejects_invalid_plugin_field_shapes(tmp_path, section):
    (tmp_path / "config.yaml").write_text(json.dumps({"plugins": section}))
    with pytest.raises(LifecycleError) as caught:
        plugins.read_native_section(tmp_path)
    assert caught.value.code == "hermes_invalid_config"


@pytest.mark.parametrize("source", ["[]", "false", "0", "''"])
def test_retained_config_rejects_non_mapping_root(tmp_path, source):
    (tmp_path / "config.yaml").write_text(source)
    with pytest.raises(LifecycleError, match="Retained Hermes plugin settings"):
        plugins.read_native_section(tmp_path)


def test_ownership_retains_native_values_that_changed_type(tmp_path):
    (tmp_path / "config.yaml").write_text(
        "plugins: {entries: {probe: {settings: "
        "{mode: 1, targets: [1, {flag: 1}], unchanged: true}}}}"
    )
    (tmp_path / plugins.SETTINGS_RECORD).write_text(
        json.dumps(
            {
                "entries": {
                    "probe": {
                        "settings": {
                            "mode": True,
                            "targets": [True, {"flag": True}],
                            "unchanged": True,
                        }
                    }
                },
            }
        )
    )
    settings = plugins.merge_native_section(tmp_path, {})["entries"]["probe"][
        "settings"
    ]
    assert type(settings["mode"]) is int and settings["mode"] == 1
    assert type(settings["targets"][0]) is int
    assert type(settings["targets"][1]["flag"]) is int
    assert "unchanged" not in settings


def test_empty_retained_selections_can_be_merged_and_inspected(tmp_path, plugin_config):
    (tmp_path / "config.yaml").write_text(
        "plugins: {enabled: null, disabled: null, entries: null}\n"
    )
    section = plugins.read_native_section(tmp_path)
    assert section == {"enabled": [], "disabled": [], "entries": {}}
    assert plugins.merge_native_section(tmp_path, {}) == {}


def test_plugin_free_start_can_bootstrap_support_offline(managed_environment):
    from nemo_fabric_adapters.hermes import plugin_environment

    home, api, verify = managed_environment
    (home / "config.yaml").write_text("{}")
    api.sync_venv.side_effect = RuntimeError("package sources unavailable")
    plugin_environment.prepare(home, relay_enabled=False)
    api.sync_venv.assert_not_called()
    verify.assert_called_once()
    assert plugins.SUPPORT_PLUGIN in plugins.read_native_section(home)["enabled"]


@pytest.mark.parametrize("manifest", ["plugin.yaml", "plugin.yml", "plugin.json"])
@pytest.mark.parametrize("category", [False, True])
def test_portable_and_category_manifest_edits_invalidate_inspection(
    tmp_path, monkeypatch, manifest, category
):
    from nemo_fabric_adapters.hermes import plugin_environment

    directory = tmp_path / "plugins" / ("category/probe" if category else "probe")
    directory.mkdir(parents=True)
    path = directory / manifest
    path.write_text('{"name":"probe","version":"1"}')
    inspect = MagicMock(return_value={"plugins": [], "restart_required": False})
    monkeypatch.setattr(plugin_environment, "inspect_state", inspect)
    monitor = plugin_environment.PluginMonitor(tmp_path, enabled=True)
    monitor.check()
    monitor.check()
    inspect.assert_called_once()
    path.write_text('{"name":"probe","version":"2.0"}')
    inspect.return_value = {"plugins": [], "restart_required": True}
    assert monitor.check()["restart_required"] is True
    assert inspect.call_count == 2


@pytest.mark.parametrize("genuine", [False, True])
def test_inspection_uses_native_manifest_winners(tmp_path, monkeypatch, genuine):
    pytest.importorskip("run_agent")
    from hermes_cli import plugins as native, plugins_loader
    from nemo_fabric_adapters.hermes import plugin_environment

    (tmp_path / "config.yaml").write_text("plugins: {enabled: [kanban]}\n")
    bundled, user = MagicMock(), MagicMock()
    for manifest, source, path, version in [
        (bundled, "bundled", "/bundled/kanban", "1"),
        (user, "user", "/user/kanban" if genuine else "/user/impostor", "2"),
    ]:
        manifest.name = manifest.key = "kanban"
        manifest.source, manifest.path, manifest.version = source, path, version
    manager = MagicMock()
    manager.list_plugins.return_value = [
        {
            "name": "kanban",
            "key": "kanban",
            "enabled": True,
            "version": "1",
            "error": None,
        }
    ]
    manager._plugins = {"kanban": MagicMock(manifest=bundled)}
    monkeypatch.setattr(native, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(native, "collect_directory_manifests", lambda: [bundled, user])
    monkeypatch.setattr(
        plugins_loader,
        "missing_python_dependencies",
        lambda manifest: [],
        raising=False,
    )
    assert plugin_environment.inspect_state(tmp_path)["restart_required"] is genuine


@pytest.mark.parametrize(
    "command",
    [
        "printf '%s\n' 'hermes plugins enable example'",
        "printf '%s\\n' '&&' hermes plugins enable example",
        r"printf '%s\n' \&\& hermes plugins enable example",
        "echo 'plugins install example'",
        "python -c 'print(\"hermes plugins update x\")'",
    ],
)
def test_mentioning_a_plugin_command_does_not_require_persistence(
    plugin_config, plugin_context, command
):
    plugin_context.state_dir = None
    assert (
        plugins.validate_enabling_tool(
            plugin_config, plugin_context, "terminal", {"command": command}
        )
        is None
    )


@pytest.mark.parametrize(
    ("kind", "restart"), [("standalone", True), ("backend", False)]
)
def test_removing_a_plugin_from_enabled_respects_hermes_defaults(
    tmp_path, monkeypatch, kind, restart
):
    native = pytest.importorskip("hermes_cli.plugins")
    from hermes_cli.plugins_manifest import PluginManifest
    from nemo_fabric_adapters.hermes import plugin_environment

    config = tmp_path / "config.yaml"
    config.write_text("plugins: {enabled: [probe]}\n")
    manifest = PluginManifest(name="probe", source="bundled", kind=kind)
    manager = MagicMock()
    manager._plugins = {"probe": MagicMock(manifest=manifest)}
    manager.list_plugins.return_value = [
        {"key": "probe", "name": "probe", "enabled": True, "error": None}
    ]
    monkeypatch.setattr(native, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(native, "collect_directory_manifests", lambda: [manifest])

    monitor = plugin_environment.PluginMonitor(tmp_path, enabled=True)
    monitor.capture_loaded_sources()
    assert monitor.check()["restart_required"] is False
    config.write_text("plugins: {enabled: []}\n")

    observed = monitor.check()
    assert observed["restart_required"] is restart
    if restart:
        assert observed["plugins"] == [
            {"name": "probe", "enabled": False, "loaded": True}
        ]


def test_inspection_detects_source_changes_and_disabled_loaded_plugins(
    tmp_path, monkeypatch
):
    pytest.importorskip("run_agent")
    from hermes_cli import plugins as native, plugins_loader
    from hermes_cli.plugins_manifest import PluginManifest
    from nemo_fabric_adapters.hermes import plugin_environment

    config = tmp_path / "config.yaml"
    config.write_text("plugins: {enabled: [probe]}\n")
    directory = tmp_path / "plugins" / "probe"
    directory.mkdir(parents=True)
    source = directory / "__init__.py"
    source.write_text("def register(ctx): pass\n")
    manifest = PluginManifest(name="probe", source="user", path=str(directory))
    manager = MagicMock()
    manager._plugins = {"probe": MagicMock(manifest=manifest)}
    manager.list_plugins.return_value = [
        {"key": "probe", "name": "probe", "enabled": True, "error": None}
    ]
    monkeypatch.setattr(native, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(native, "collect_directory_manifests", lambda: [manifest])
    monkeypatch.setattr(
        plugins_loader, "missing_python_dependencies", lambda _: [], raising=False
    )

    monitor = plugin_environment.PluginMonitor(tmp_path, enabled=True)
    monitor.capture_loaded_sources()
    assert monitor.check()["restart_required"] is False
    source.write_text("def register(ctx): return None\n")
    assert monitor.check()["restart_required"] is True

    monitor.capture_loaded_sources()
    config.write_text("plugins: {enabled: [], disabled: [probe]}\n")
    disabled = monitor.check()
    assert disabled["restart_required"] is True
    assert disabled["plugins"] == [{"name": "probe", "enabled": False, "loaded": True}]


def test_native_plugin_diagnostics_are_filtered_during_fabric_ownership(caplog):
    import logging

    logger = logging.getLogger("hermes_cli.plugins")
    restore = plugins.sanitize_native_diagnostics()
    try:
        logger.warning("opaque native load diagnostic: %s", "TEST_SENTINEL")
        assert "TEST_SENTINEL" not in caplog.text
    finally:
        restore()
    logger.warning("unrelated later diagnostic")
    assert "unrelated later diagnostic" in caplog.text


@pytest.mark.parametrize(
    "command",
    [
        "echo ready && hermes plugins enable example",
        "env X=1 python -m hermes_cli.main plugins install example",
        "/opt/bin/hermes plugins update example",
        "hermes --profile default plugins enable example",
        "python -m hermes_cli.main -p default plugins install example",
        "hermes --profile=default plugins update example",
        "hermes plugins --profile default enable example",
        "python -m hermes_cli.main plugins -p default install example",
        "hermes -- plugins update example",
    ],
)
def test_actual_shell_plugin_commands_still_require_persistence(
    plugin_config, plugin_context, command
):
    plugin_context.state_dir = None
    refusal = plugins.validate_enabling_tool(
        plugin_config, plugin_context, "terminal", {"command": command}
    )
    assert refusal["action"] == "block"


def test_support_verification_uses_the_native_environment_command(managed_environment):
    from nemo_fabric_adapters.hermes import plugin_environment

    home, api, verify = managed_environment
    command = ["payload-python.exe", "-I", "venv-entry.py", "selected-site-packages"]
    api.venv_command.side_effect = None
    api.venv_command.return_value = command
    plugin_environment.prepare(home, relay_enabled=False)
    assert verify.call_args.args[0][: len(command)] == command
    api.venv_command.assert_called_once_with(api.committed_venv.return_value, ["-I"])
    api.sync_venv.assert_not_called()


@pytest.mark.parametrize("marker", [None, "other-adapter\n"])
def test_unowned_support_conflict_gives_a_migration_path_without_overwriting(
    managed_environment, marker
):
    from nemo_fabric_adapters.hermes import plugin_environment

    home, api, verify = managed_environment
    conflict = home / "plugins" / plugins.SUPPORT_PLUGIN
    conflict.mkdir(parents=True)
    content = conflict / "mine.txt"
    content.write_text("retained user files")
    if marker is not None:
        (conflict / ".fabric-owned").write_text(marker)
    with pytest.raises(LifecycleError, match="rename"):
        plugin_environment.prepare(home, relay_enabled=False)
    assert content.read_text() == "retained user files"
    api.sync_venv.assert_not_called()


def test_inspection_fingerprints_mixed_yaml_keys(tmp_path, monkeypatch):
    from nemo_fabric_adapters.hermes import plugin_environment

    (tmp_path / "config.yaml").write_text(
        "plugins: {entries: {probe: {settings: {443: tls, default: plain}}}}\n"
    )
    monkeypatch.setattr(
        plugin_environment,
        "inspect_state",
        lambda _, **__: {
            "plugins": [],
            "restart_required": False,
        },
    )
    monitor = plugin_environment.PluginMonitor(tmp_path, enabled=True)

    assert monitor.check()["restart_required"] is False


@pytest.mark.parametrize("project_plugins_enabled", [False, True])
def test_support_plugin_selection_checks_project_overrides_after_preparation(
    managed_environment, monkeypatch, tmp_path, project_plugins_enabled
):
    import os
    from types import SimpleNamespace

    from nemo_fabric_adapters.hermes import plugin_environment

    native_plugins = pytest.importorskip("hermes_cli.plugins")
    home, _, _ = managed_environment
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
    user = SimpleNamespace(
        name=plugins.SUPPORT_PLUGIN,
        source="user",
        path=str(home / "plugins" / plugins.SUPPORT_PLUGIN),
        key=plugins.SUPPORT_PLUGIN,
    )
    project = SimpleNamespace(
        name=plugins.SUPPORT_PLUGIN,
        source="project",
        path=str(tmp_path / "project" / plugins.SUPPORT_PLUGIN),
        key=plugins.SUPPORT_PLUGIN,
    )
    monkeypatch.setattr(
        native_plugins,
        "collect_directory_manifests",
        lambda: (
            [user, project]
            if os.environ["HERMES_ENABLE_PROJECT_PLUGINS"] == "1"
            else [user]
        ),
    )

    plugin_environment.prepare(home, relay_enabled=False)
    discover = MagicMock()
    monkeypatch.setattr(native_plugins, "discover_plugins", discover)
    with plugin_environment.guard_support_discovery(home):
        # Apply the effective configuration that Hermes loads before discovery.
        monkeypatch.setenv(
            "HERMES_ENABLE_PROJECT_PLUGINS", "1" if project_plugins_enabled else "0"
        )
        if project_plugins_enabled:
            with pytest.raises(LifecycleError, match="support plugin"):
                native_plugins.discover_plugins()
            discover.assert_not_called()
        else:
            native_plugins.discover_plugins()
            discover.assert_called_once()


def test_authored_selection_overrides_hermes_aliases_without_removing_other_choices(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    native_plugins = pytest.importorskip("hermes_cli.plugins")
    manifest = SimpleNamespace(
        name="web-firecrawl",
        key="web/firecrawl",
        source="bundled",
        path=str(tmp_path / "bundled" / "web" / "firecrawl"),
    )
    monkeypatch.setattr(
        native_plugins, "collect_directory_manifests", lambda: [manifest]
    )
    (tmp_path / "config.yaml").write_text(
        "plugins: {disabled: [web-firecrawl, unrelated], enabled: [native-plugin]}\n"
    )
    (tmp_path / plugins.SETTINGS_RECORD).write_text("{}")

    section = plugins.merge_native_section(
        tmp_path, {"plugins_enabled": ["web/firecrawl"]}
    )

    assert section["disabled"] == ["unrelated"]
    assert section["enabled"] == ["native-plugin", "web/firecrawl"]


def test_profile_options_do_not_turn_plugin_listing_into_a_mutation(
    plugin_config, plugin_context
):
    plugin_context.state_dir = None
    assert (
        plugins.validate_enabling_tool(
            plugin_config,
            plugin_context,
            "terminal",
            {"command": "hermes --profile default plugins list"},
        )
        is None
    )


def test_authored_override_preserves_other_winners_of_retained_alias(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    native_plugins = pytest.importorskip("hermes_cli.plugins")
    monkeypatch.setattr(
        native_plugins,
        "collect_directory_manifests",
        lambda: [
            SimpleNamespace(
                name="shared", key=key, source="user", path=str(tmp_path / key)
            )
            for key in ("first/item", "second/item")
        ],
    )
    (tmp_path / "config.yaml").write_text("plugins: {enabled: [shared]}\n")
    (tmp_path / plugins.SETTINGS_RECORD).write_text("{}")

    section = plugins.merge_native_section(
        tmp_path,
        {"plugins": {"bundled": {"entries": {"first/item": {"enabled": False}}}}},
    )

    assert section["enabled"] == ["second/item"]
    assert section["disabled"] == ["first/item"]


def test_native_yaml_setting_digest_distinguishes_numeric_and_string_keys():
    assert plugins.native_settings_digest({"settings": {443: "tls"}}) != (
        plugins.native_settings_digest({"settings": {"443": "tls"}})
    )


def test_support_plugin_selection_rejects_a_second_manifest_selected_by_name(
    managed_environment, monkeypatch, tmp_path
):
    from types import SimpleNamespace
    from nemo_fabric_adapters.hermes import plugin_environment

    native_plugins = pytest.importorskip("hermes_cli.plugins")
    home, api, _ = managed_environment
    monkeypatch.delenv("HERMES_ENABLE_PROJECT_PLUGINS", raising=False)
    monkeypatch.setattr(
        native_plugins,
        "collect_directory_manifests",
        lambda: [
            SimpleNamespace(
                name=plugins.SUPPORT_PLUGIN, key=key, source="user", path=str(path)
            )
            for key, path in [
                (plugins.SUPPORT_PLUGIN, home / "plugins" / plugins.SUPPORT_PLUGIN),
                ("category/other", tmp_path / "category" / "other"),
            ]
        ],
    )
    with pytest.raises(LifecycleError, match="support plugin"):
        plugin_environment.prepare(home, relay_enabled=False)

    api.sync_venv.assert_not_called()
    assert plugins.SUPPORT_PLUGIN not in plugins.read_native_section(home).get(
        "enabled", []
    )


def test_native_yaml_setting_digest_is_stable_across_mixed_key_order():
    first = {"settings": {443: "tls", "default": "plain"}}
    reordered = {"settings": {"default": "plain", 443: "tls"}}
    assert plugins.native_settings_digest(first) == plugins.native_settings_digest(
        reordered
    )


def test_support_selection_follows_project_opt_in_after_preparation(
    managed_environment, monkeypatch, tmp_path
):
    import os
    from types import SimpleNamespace

    from nemo_fabric_adapters.hermes import plugin_environment

    native_plugins = pytest.importorskip("hermes_cli.plugins")
    home, _, _ = managed_environment
    monkeypatch.delenv("HERMES_ENABLE_PROJECT_PLUGINS", raising=False)
    user = SimpleNamespace(
        name=plugins.SUPPORT_PLUGIN,
        key=plugins.SUPPORT_PLUGIN,
        source="user",
        path=str(home / "plugins" / plugins.SUPPORT_PLUGIN),
    )
    project = SimpleNamespace(
        name=plugins.SUPPORT_PLUGIN,
        key="category/other",
        source="project",
        path=str(tmp_path / "project" / "category" / "other"),
    )
    monkeypatch.setattr(
        native_plugins,
        "collect_directory_manifests",
        lambda: (
            [user, project]
            if os.environ.get("HERMES_ENABLE_PROJECT_PLUGINS")
            else [user]
        ),
    )

    plugin_environment.prepare(home, relay_enabled=False)
    discover = MagicMock()
    monkeypatch.setattr(native_plugins, "discover_plugins", discover)

    with plugin_environment.guard_support_discovery(home):
        # Hermes loads dotenv between importing run_agent and discovering tools.
        monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
        with pytest.raises(LifecycleError, match="support plugin"):
            native_plugins.discover_plugins()

    discover.assert_not_called()
    assert native_plugins.discover_plugins is discover
