# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare Fabric's packages before Hermes boot; observe committed plugin changes."""

from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
import hashlib
import importlib
import importlib.metadata
import importlib.resources
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

from nemo_fabric_adapters.common.lifecycle import LifecycleError
from nemo_fabric_adapters.hermes import plugins


def _environment_api() -> Any:
    from pm.environments import committed_venv, site_packages, venv_command
    from pm.paths import repo_root
    import pm

    root = repo_root()
    return SimpleNamespace(
        root=root,
        committed_venv=lambda: committed_venv(root),
        site_packages=site_packages,
        venv_command=lambda selected, options: venv_command(root, selected, options),
        sync_venv=lambda: _sync_environment(root),
    )


def _sync_environment(root: Path) -> None:
    """Keep native worker and build output outside lifecycle diagnostics."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; import pm,sys; pm.sync_venv(explicit=True, project_root=Path(sys.argv[1]))",
            str(root),
        ],
        check=True,
        timeout=180,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _support_error() -> LifecycleError:
    return LifecycleError(
        "hermes_support_environment_failed",
        "Hermes environment preparation or Fabric package verification failed; check the configured package sources and adapter version",
    )


def _verify_support_selection(target: Path, *, include_project: bool = True) -> None:
    winners = plugins._directory_manifest_winners(include_project=include_project)
    selected = [
        (key, manifest)
        for key, manifest in winners.items()
        if plugins.SUPPORT_PLUGIN in plugins._manifest_selection_names(key, manifest)
    ]
    if (
        len(selected) != 1
        or selected[0][0] != plugins.SUPPORT_PLUGIN
        or selected[0][1].source != "user"
        or Path(selected[0][1].path).resolve() != target.resolve()
    ):
        raise LifecycleError(
            "hermes_support_environment_failed",
            "Hermes must select only Fabric's reserved support plugin from the Hermes home before starting.",
        )


def verify_enabled_support(home: Path) -> None:
    """Check the effective native selection after Hermes loads its environment."""
    section = plugins.read_native_section(home)
    if plugins.SUPPORT_PLUGIN in section.get(
        "enabled", []
    ) and plugins.SUPPORT_PLUGIN not in section.get("disabled", []):
        _verify_support_selection(home / "plugins" / plugins.SUPPORT_PLUGIN)


@contextmanager
def guard_support_discovery(home: Path):
    """Validate the effective environment even on Hermes's import-time discovery."""
    from hermes_cli import plugins as native_plugins

    discover = native_plugins.discover_plugins

    @wraps(discover)
    def checked(*args: Any, **kwargs: Any) -> Any:
        verify_enabled_support(home)
        return discover(*args, **kwargs)

    native_plugins.discover_plugins = checked
    try:
        yield
    finally:
        native_plugins.discover_plugins = discover


def prepare(home: Path, *, relay_enabled: bool) -> None:
    """Retain exact Fabric packages using Hermes's native dependency resolver."""
    try:
        api = _environment_api()
        selected = api.committed_venv()
        if selected is None:
            return
        version = importlib.metadata.version("nemo-fabric-adapters-hermes")
        requirement = f"nemo-fabric-adapters-hermes{'[relay]' if relay_enabled else ''}=={version}"
        definition = importlib.resources.files(
            "nemo_fabric_adapters.hermes.runtime_support"
        )
        target = home / "plugins" / plugins.SUPPORT_PLUGIN
        marker = target / ".fabric-owned"
        if target.is_symlink() or (
            target.exists()
            and (
                marker.is_symlink()
                or not marker.is_file()
                or marker.read_text(encoding="utf-8") != "nvidia.fabric.hermes\n"
            )
        ):
            raise LifecycleError(
                "hermes_support_environment_failed",
                "The reserved fabric-runtime-support plugin path is not Fabric-owned; rename that existing entry before starting Hermes. Its files have not been changed.",
            )
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix=".fabric-runtime-support-", dir=target.parent
            ) as directory:
                stage = Path(directory)
                (stage / ".fabric-owned").write_text(
                    "nvidia.fabric.hermes\n", encoding="utf-8"
                )
                stage.rename(target)
        for name, text in {
            "plugin.yaml": definition.joinpath("plugin.yaml")
            .read_text(encoding="utf-8")
            .replace("ADAPTER_REQUIREMENT", requirement),
            "__init__.py": definition.joinpath("__init__.py").read_text(
                encoding="utf-8"
            ),
            ".fabric-owned": "nvidia.fabric.hermes\n",
        }.items():
            path = target / name
            if path.is_symlink():
                raise _support_error()
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                path.write_text(text, encoding="utf-8")
        # Hermes loads the effective project opt-in before guarded discovery.
        _verify_support_selection(target, include_project=False)
        section = plugins.read_native_section(home)
        if plugins.SUPPORT_PLUGIN not in section.get(
            "enabled", []
        ) or plugins.SUPPORT_PLUGIN in section.get("disabled", []):
            try:
                import yaml
            except ImportError:
                import hermes_yaml as yaml

            config_path = home / "config.yaml"
            config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
            section["enabled"] = list(
                dict.fromkeys([*section.get("enabled", []), plugins.SUPPORT_PLUGIN])
            )
            section["disabled"] = [
                name
                for name in section.get("disabled", [])
                if name != plugins.SUPPORT_PLUGIN
            ]
            config["plugins"] = section
            plugins.write_native_config(home, yaml.safe_dump(config, sort_keys=False))

        expected = {
            "nemo-fabric-adapters-hermes": version,
            "nemo-fabric-adapters-common": version,
            "nemo-fabric-adapter-contract": version,
            "nemo-fabric-evidence": version,
        }
        site = str(api.site_packages(selected))
        installed = {
            name: next(
                (
                    distribution.version
                    for distribution in importlib.metadata.distributions(
                        name=name, path=[site]
                    )
                ),
                None,
            )
            for name in expected
        }
        code = (
            "import importlib,importlib.metadata,json,sys;"
            "expected=json.loads(sys.argv[1]);"
            "assert all(importlib.metadata.version(k)==v for k,v in expected.items());"
            "importlib.import_module('nemo_fabric_adapters.hermes.adapter');"
            + (
                "importlib.import_module('nemo_relay');importlib.import_module('tomli_w');"
                if relay_enabled
                else ""
            )
        )

        def verify() -> bool:
            if selected is None:
                return False
            try:
                subprocess.run(
                    [
                        *api.venv_command(selected, ["-I"]),
                        "-c",
                        code,
                        json.dumps(expected),
                    ],
                    check=True,
                    timeout=15,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except (subprocess.SubprocessError, OSError):
                return False
            return True

        if installed != expected or not verify():
            api.sync_venv()
            selected = api.committed_venv()
            if not verify():
                raise _support_error()
    except LifecycleError:
        raise
    except Exception:
        raise _support_error() from None


class _RelaunchBlocked(BaseException):
    pass


class PluginPause(BaseException):
    """Leave the native loop only at its completed tool-batch boundary."""

    def __init__(self, observation: dict[str, Any]) -> None:
        self.observation = observation


def bootstrap() -> None:
    """A source update may not exec over Fabric's lifecycle protocol process."""
    original = os.execv
    lazy_installs = os.environ.get("HERMES_DISABLE_LAZY_INSTALLS")

    def refuse(*args: Any) -> None:
        raise _RelaunchBlocked()

    try:
        # Hermes documents this gate in prepare_launch; Fabric prepares the
        # selected environment itself and never completes a source update here.
        os.environ["HERMES_DISABLE_LAZY_INSTALLS"] = "1"
        os.execv = refuse
        importlib.import_module("hermes_bootstrap")
    except _RelaunchBlocked:
        raise _support_error() from None
    finally:
        os.execv = original
        if lazy_installs is None:
            os.environ.pop("HERMES_DISABLE_LAZY_INSTALLS", None)
        else:
            os.environ["HERMES_DISABLE_LAZY_INSTALLS"] = lazy_installs


def inspect_state(
    home: Path, *, loaded_selections: dict[str, set[str]] | None = None
) -> dict[str, Any]:
    """Read native declarations and registry observations; never load or repair."""
    from hermes_cli.plugins import collect_directory_manifests, get_plugin_manager
    from hermes_cli import plugins_loader

    missing_python_dependencies = getattr(
        plugins_loader, "missing_python_dependencies", None
    )
    installed_in_selected_environment = getattr(
        plugins_loader, "installed_in_selected_environment", None
    )
    from hermes_cli.plugins_discovery import gate_manifest, resolve_manifest_winners

    section = plugins.read_native_section(home)
    winners = resolve_manifest_winners(collect_directory_manifests())
    enabled = plugins.effective_enabled(section, winners)
    disabled = set(section.get("disabled", []))
    selected = disabled.union(enabled)
    deselected = {
        key
        for key, names in (loaded_selections or {}).items()
        if names.isdisjoint(selected)
    }
    manager = get_plugin_manager()
    listed = manager.list_plugins()
    observed = plugins.observed_plugins(enabled, listed, disabled=disabled | deselected)
    restart = any(
        row["loaded"] and not row["enabled"] and row["name"] != plugins.SUPPORT_PLUGIN
        for row in observed
    )
    registered = getattr(manager, "_plugins", {})
    by_key = {row.get("key", row.get("name")): row for row in listed}
    for name in enabled:
        for key, manifest in plugins._selected_manifests(name, winners):
            if disabled and plugins._manifest_selection_names(key, manifest) & disabled:
                continue
            row = by_key.get(key, {})
            previous = registered.get(key) if isinstance(registered, dict) else None
            if (
                row.get("enabled")
                and not row.get("error")
                and (
                    row.get("version", "") != manifest.version
                    or (previous is not None and previous.manifest != manifest)
                )
            ):
                # The native update runs in a different process, so this host
                # keeps its previous tools and hooks until cold resume.
                restart = True
            missing = (
                missing_python_dependencies(manifest)
                if callable(missing_python_dependencies)
                and callable(installed_in_selected_environment)
                else []
            )
            if missing:
                restart |= installed_in_selected_environment(missing)
            elif not row.get("enabled"):
                failure = row.get("error")
                if failure:
                    # Hermes also records an error string for an inactive
                    # selection. Restart for that placeholder after enablement,
                    # while leaving an actual import or registration failure visible.
                    inactive = {
                        gate_manifest(manifest, set(), set()).error,
                        gate_manifest(manifest, {key}, set()).error,
                        gate_manifest(manifest, {key}, {key}).error,
                    }
                    if (
                        failure not in inactive
                        or gate_manifest(manifest, set(), {key}).action == "placeholder"
                    ):
                        continue
                restart = True
    return {"plugins": observed, "restart_required": restart}


def _source_paths(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*.py") if path.is_file())


def _source_digest(root: Path) -> str:
    content = hashlib.sha256()
    for path in _source_paths(root):
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").digest()
        content.update(path.relative_to(root).as_posix().encode() + b"\0" + digest)
    return content.hexdigest()


class PluginMonitor:
    """Cache verification until native environment or plugin inputs change."""

    def __init__(self, home: Path, *, enabled: bool) -> None:
        self.home = home
        self.enabled = enabled
        self._verified: tuple[Any, ...] | None = None
        self.latest: dict[str, Any] | None = None
        self._loaded_sources: dict[Path, str] = {}
        self._loaded_selections: dict[str, set[str]] = {}

    def capture_loaded_sources(self) -> None:
        if not self.enabled:
            return
        from hermes_cli.plugins import get_plugin_manager
        from hermes_cli.plugins_discovery import gate_manifest

        manager = get_plugin_manager()
        enabled = set(plugins.effective_enabled(plugins.read_native_section(self.home)))
        enabled.discard(plugins.SUPPORT_PLUGIN)
        loaded = getattr(manager, "_plugins", {})
        self._loaded_sources = {}
        self._loaded_selections = {}
        if not enabled or not isinstance(loaded, dict):
            return
        rows = manager.list_plugins()
        for key, plugin in loaded.items():
            manifest = plugin.manifest
            names = plugins._manifest_selection_names(key, manifest)
            if not (names & enabled) or not any(
                row["loaded"] for row in plugins.observed_plugins([key], rows)
            ):
                continue
            if gate_manifest(manifest, set(), {key}).action == "load":
                self._loaded_selections[key] = names
            if manifest.source in {"user", "project"} and manifest.path:
                root = Path(manifest.path)
                self._loaded_sources[root] = _source_digest(root)
        self._verified = None

    def _signature(self) -> tuple[Any, ...]:
        paths = [
            self.home / "config.yaml",
            self.home / "plugins",
            self.home / "plugins/.install-metadata.json",
            self.home / "installs",
        ]
        paths.extend(self.home.glob("installs/*/facts.json"))
        paths.extend(self.home.glob("installs/*/publication.json"))
        roots = [self.home / "plugins"]
        try:
            from hermes_cli.plugins import get_bundled_plugins_dir, _env_enabled
        except ImportError:
            pass
        else:
            roots.append(get_bundled_plugins_dir())
            if _env_enabled("HERMES_ENABLE_PROJECT_PLUGINS"):
                roots.append(Path.cwd() / ".hermes/plugins")
        for root in roots:
            paths.append(root)
            for pattern in ("*", "*/*"):
                for directory in root.glob(pattern):
                    if directory.is_dir():
                        paths.extend(
                            directory / name
                            for name in (
                                "plugin.yaml",
                                "plugin.yml",
                                "plugin.json",
                                "pyproject.toml",
                                "__init__.py",
                            )
                        )
        for root in self._loaded_sources:
            paths.extend(_source_paths(root))
        result = []
        for path in sorted(set(paths)):
            try:
                value = path.stat()
                result.append(
                    (
                        str(path),
                        value.st_ino,
                        value.st_size,
                        value.st_mtime_ns,
                        value.st_ctime_ns,
                    )
                )
            except FileNotFoundError:
                result.append((str(path), None))
        return tuple(result)

    def _fingerprint(self, signature: tuple[Any, ...]) -> str:
        # File metadata invalidates the cache, but startup can rewrite identical
        # configuration. Retry identity must describe the committed contents.
        inputs = []
        for row in signature:
            path = Path(row[0])
            if path == self.home / "config.yaml":
                value = {
                    key: item
                    for key, item in plugins.read_native_section(self.home).items()
                    if item not in ([], {})
                }
                for field in ("enabled", "disabled"):
                    value[field] = sorted(set(value.get(field, [])))
            elif not path.is_file():
                continue
            elif path.name == "facts.json":
                facts = json.loads(path.read_text(encoding="utf-8"))
                value = facts.get("packages", {}).get("venv", {}).get("environment")
            else:
                with path.open("rb") as source:
                    inputs.append(
                        (str(path), hashlib.file_digest(source, "sha256").hexdigest())
                    )
                continue
            inputs.append((str(path), plugins.native_settings_digest(value)))
        return hashlib.sha256(json.dumps(inputs).encode()).hexdigest()

    def check(self) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        if any(self.home.glob("installs/*/publication.json")):
            return None
        before = self._signature()
        if before == self._verified:
            return self.latest
        result = inspect_state(self.home, loaded_selections=self._loaded_selections)
        if any(
            _source_digest(root) != digest
            for root, digest in self._loaded_sources.items()
        ):
            result["restart_required"] = True
        fingerprint = self._fingerprint(before)
        if before != self._signature() or any(
            self.home.glob("installs/*/publication.json")
        ):
            return None
        self._verified = before
        self.latest = {
            **result,
            "fingerprint": fingerprint,
        }
        return self.latest
