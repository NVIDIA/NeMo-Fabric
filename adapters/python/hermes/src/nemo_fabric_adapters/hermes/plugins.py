# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hermes plugin settings: the native section, mounted plugins, and the start checks.

``harness.settings.plugins`` names plugins by where they come from:

``bundled.entries.<id>``
    Plugins that ship with Hermes, turned on or off.
``external.paths`` and ``external.entries.<id>``
    Plugin folders that something else, such as a mounted volume, provides;
    each is linked into ``$HERMES_HOME/plugins`` before discovery.

Each entry takes ``enabled``, ``config`` and ``capabilities``. The adapter
translates them to Hermes's native ``plugins`` section: ``enabled`` true or
false joins ``plugins.enabled`` or ``plugins.disabled``, ``config`` becomes
``plugins.entries.<id>.settings``, and ``capabilities`` becomes
``plugins.entries.<id>.granted_capabilities``. Hermes's own plugin controls,
such as ``isolation`` and the timeouts, pass through. The older
``plugins_enabled`` joins ``plugins.enabled``. After Hermes discovers its
plugins, :func:`check_enabled` confirms that every plugin the configuration
turns on has loaded.
"""

from __future__ import annotations

import copy
from datetime import date, datetime
import hashlib
import tempfile
import json
import logging
import os
import re
import shlex
from collections.abc import Iterable
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nemo_fabric_adapter_contract.models import AgentConfig, RuntimeContext

import nemo_fabric_adapters.common.plugins as common_plugins
import nemo_fabric_adapters.common.utils as common_utils
from nemo_fabric_adapters.common.lifecycle import LifecycleError


LOGGER = logging.getLogger(__name__)
SETTINGS_FIELD = "harness.settings"
PLUGINS_FIELD = f"{SETTINGS_FIELD}.plugins"
HARNESS = "hermes"
LABEL = "Hermes"
MANIFEST_FILES = ("plugin.yaml", "plugin.yml")
SECTIONS = ("bundled", "external")
# Hermes's own plugin controls, written to ``plugins`` as they are.
CONTROLS = (
    "load_timeout_seconds",
    "hook_callback_timeout",
    "clone_timeout_seconds",
    "auto_update_check_hours",
    "auto_apply",
    "isolation",
    "host",
)
BUNDLED_SOURCE = "bundled"
SUPPORT_PLUGIN = "fabric-runtime-support"
SETTINGS_RECORD = ".nemo-fabric-plugin-settings.json"


@dataclass(frozen=True)
class PluginEntry:
    """One ``bundled`` or ``external`` entry from ``harness.settings.plugins``."""

    section: str
    plugin: str
    entry: Mapping[str, Any]

    @property
    def field(self) -> str:
        return f"{PLUGINS_FIELD}.{self.section}.entries.{self.plugin}"

    @property
    def enabled(self) -> bool | None:
        value = self.entry.get("enabled")
        return value if isinstance(value, bool) else None


def _authored(settings: Mapping[str, Any]) -> Mapping[str, Any]:
    value = settings.get("plugins")
    return value if isinstance(value, Mapping) else {}


def _section(settings: Mapping[str, Any], section: str) -> Mapping[str, Any]:
    value = _authored(settings).get(section)
    return value if isinstance(value, Mapping) else {}


def plugin_entries(settings: Mapping[str, Any]) -> list[PluginEntry]:
    """Every ``bundled`` and ``external`` entry, in that order.

    A plugin id may appear in only one section; otherwise fails with
    ``hermes_invalid_config``.
    """

    found: list[PluginEntry] = []
    sections: dict[str, str] = {}
    for section in SECTIONS:
        entries = _section(settings, section).get("entries")
        for plugin_id, entry in (
            entries if isinstance(entries, Mapping) else {}
        ).items():
            plugin = PluginEntry(
                section, plugin_id, entry if isinstance(entry, Mapping) else {}
            )
            if plugin_id in sections:
                raise LifecycleError(
                    "hermes_invalid_config",
                    f"Hermes plugin {plugin_id!r} is listed as both "
                    f"{sections[plugin_id]} and {section}",
                    metadata={"field": plugin.field, "plugin": plugin_id},
                )
            sections[plugin_id] = section
            found.append(plugin)
    return found


def external_paths(settings: Mapping[str, Any]) -> list[str]:
    """``plugins.external.paths``."""

    return common_utils.normalize_list(_section(settings, "external").get("paths"))


def enabled_ids(settings: Mapping[str, Any]) -> list[tuple[str, str]]:
    """``(field, id)`` for each plugin the configuration turns on.

    Reads the ``bundled`` and ``external`` entries with ``enabled: true``,
    then the older ``plugins_enabled``, without repeats.
    """

    ids = [
        (plugin.field, plugin.plugin)
        for plugin in plugin_entries(settings)
        if plugin.enabled is True
    ]
    seen = {plugin_id for _, plugin_id in ids}
    for index, plugin_id in enumerate(
        common_utils.normalize_list(settings.get("plugins_enabled"))
    ):
        if plugin_id not in seen:
            seen.add(plugin_id)
            ids.append((f"{SETTINGS_FIELD}.plugins_enabled[{index}]", plugin_id))
    return ids


def disabled_ids(settings: Mapping[str, Any]) -> list[str]:
    """Plugin ids whose entry sets ``enabled: false``."""

    return [
        plugin.plugin for plugin in plugin_entries(settings) if plugin.enabled is False
    ]


def native_section(settings: Mapping[str, Any]) -> dict[str, Any]:
    """The ``plugins`` section to write to ``config.yaml``.

    Empty lists and entries are left out, so a configuration without plugin
    settings writes no section.
    """

    authored = _authored(settings)
    if SUPPORT_PLUGIN in {
        *(plugin.plugin for plugin in plugin_entries(settings)),
        *common_utils.normalize_list(settings.get("plugins_enabled")),
    }:
        raise LifecycleError(
            "hermes_invalid_config", "fabric-runtime-support is reserved for Fabric"
        )
    section: dict[str, Any] = {
        name: copy.deepcopy(authored[name]) for name in CONTROLS if name in authored
    }
    enabled = [plugin_id for _, plugin_id in enabled_ids(settings)]
    disabled = disabled_ids(settings)
    if enabled:
        section["enabled"] = enabled
    if disabled:
        section["disabled"] = disabled
    entries: dict[str, Any] = {}
    for plugin in plugin_entries(settings):
        native: dict[str, Any] = {}
        if isinstance(plugin.entry.get("config"), Mapping):
            native["settings"] = copy.deepcopy(dict(plugin.entry["config"]))
        if plugin.entry.get("capabilities"):
            native["granted_capabilities"] = list(plugin.entry["capabilities"])
        if native:
            entries[plugin.plugin] = native
    if entries:
        section["entries"] = entries
    return section


def read_native_section(home: Path) -> dict[str, Any]:
    """Read retained choices without importing or activating Hermes."""
    try:
        source = (home / "config.yaml").read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeError):
        raise LifecycleError(
            "hermes_invalid_config", "Retained Hermes plugin settings are unreadable"
        ) from None
    return _parse_native_section(source)


def _parse_native_section(source: str) -> dict[str, Any]:
    try:
        value = json.loads(source)
    except json.JSONDecodeError:
        try:
            try:
                import yaml
            except ImportError:
                import hermes_yaml as yaml
            value = yaml.safe_load(source)
        except (ImportError, ValueError, OSError, TypeError):
            raise LifecycleError(
                "hermes_invalid_config",
                "Retained Hermes plugin settings are unreadable",
            ) from None
        except yaml.YAMLError:
            raise LifecycleError(
                "hermes_invalid_config",
                "Retained Hermes plugin settings are unreadable",
            ) from None
    try:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("invalid Hermes configuration")
        section = value.get("plugins", {})
        if not isinstance(section, dict):
            raise ValueError("invalid plugins section")
        for field in ("enabled", "disabled"):
            if field in section:
                selected = section[field]
                if selected is None:
                    section[field] = []
                elif not isinstance(selected, list) or any(
                    not isinstance(name, str) or not name.strip() for name in selected
                ):
                    raise ValueError("invalid plugin selection")
        if "entries" in section:
            entries = section["entries"]
            if entries is None:
                section["entries"] = {}
            elif not isinstance(entries, dict) or any(
                not isinstance(name, str) or not isinstance(entry, dict)
                for name, entry in entries.items()
            ):
                raise ValueError("invalid plugin entries")
        return section
    except (ValueError, AttributeError):
        raise LifecycleError(
            "hermes_invalid_config", "Retained Hermes plugin settings are unreadable"
        ) from None


def effective_enabled(
    section: Mapping[str, Any], manifests: Mapping[str, Any] | None = None
) -> list[str]:
    disabled = set(section.get("disabled", []))
    enabled = [name for name in section.get("enabled", []) if name not in disabled]
    if not enabled or not disabled:
        return enabled
    if manifests is None:
        manifests = _directory_manifest_winners()
    selected = []
    for name in enabled:
        matches = _selected_manifests(name, manifests)
        if not matches or any(
            _manifest_selection_names(key, item).isdisjoint(disabled)
            for key, item in matches
        ):
            selected.append(name)
    return selected


def _typed_setting(value: Any) -> Any:
    kind = type(value).__name__
    if isinstance(value, Mapping):
        pairs = [
            (_typed_setting(key), _typed_setting(item)) for key, item in value.items()
        ]
        return ["mapping", sorted(pairs, key=lambda pair: json.dumps(pair[0]))]
    if isinstance(value, (list, tuple)):
        return [kind, [_typed_setting(item) for item in value]]
    if isinstance(value, (set, frozenset)):
        return [kind, sorted((_typed_setting(item) for item in value), key=json.dumps)]
    if isinstance(value, (date, datetime)):
        return [kind, value.isoformat()]
    if isinstance(value, bytes):
        return [kind, value.hex()]
    return [kind, value]


def native_settings_digest(value: Any) -> str:
    """Hash native YAML with deterministic ordering and type-preserving keys."""
    try:
        encoded = json.dumps(_typed_setting(value), sort_keys=True)
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Hermes plugin settings could not be fingerprinted") from None
    return hashlib.sha256(encoded.encode()).hexdigest()


SETTINGS_PENDING = ".nemo-fabric-plugin-settings.pending.json"
_AGENT_SELECTIONS = "_agent_selections"


def _config_digest(home: Path) -> str:
    try:
        return hashlib.sha256((home / "config.yaml").read_bytes()).hexdigest()
    except FileNotFoundError:
        return "missing"


def _publication_digest(home: Path, pending: Mapping[str, Any]) -> str:
    if pending.get("plugin_section") is True:
        return native_settings_digest(read_native_section(home))
    return _config_digest(home)


def _private_json(path: Path, value: Any) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as output:
            json.dump(value, output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _pending_settings(home: Path) -> dict[str, Any] | None:
    try:
        pending = json.loads((home / SETTINGS_PENDING).read_text())
        if not isinstance(pending, dict) or not isinstance(
            pending.get("ownership"), dict
        ):
            raise ValueError("invalid publication record")
        if _publication_digest(home, pending) not in {
            pending["before"],
            pending["after"],
        }:
            raise ValueError("configuration changed during interrupted publication")
        return pending
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError):
        raise LifecycleError(
            "hermes_invalid_config",
            "Interrupted plugin configuration needs reconciliation",
        ) from None


def write_native_config(home: Path, text: str) -> None:
    """Publish complete UTF-8 config bytes without changing plugin ownership."""
    descriptor, temporary = tempfile.mkstemp(prefix="config.yaml.", dir=home)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            output.write(text)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, home / "config.yaml")
    finally:
        Path(temporary).unlink(missing_ok=True)


def publish_configuration(
    home: Path,
    text: str,
    settings: Mapping[str, Any],
    *,
    shadowed: Mapping[str, list[str]],
) -> None:
    """Commit native configuration before ownership, with recovery across interruption."""
    previous = _pending_settings(home)
    if previous is not None:
        if _publication_digest(home, previous) == previous["after"]:
            _private_json(home / SETTINGS_RECORD, previous["ownership"])
        (home / SETTINGS_PENDING).unlink()
    ownership = native_section(settings)
    if shadowed:
        ownership[_AGENT_SELECTIONS] = shadowed
    pending = {
        "plugin_section": True,
        "before": native_settings_digest(read_native_section(home)),
        "after": native_settings_digest(_parse_native_section(text)),
        "ownership": ownership,
    }
    _private_json(home / SETTINGS_PENDING, pending)
    write_native_config(home, text)
    # Retain an empty record too: its presence distinguishes managed homes
    # from legacy configuration whose selections had no ownership tracking.
    _private_json(home / SETTINGS_RECORD, ownership)
    (home / SETTINGS_PENDING).unlink()


def _legacy_agent_choices(home: Path, current: dict[str, Any]) -> dict[str, Any]:
    try:
        metadata = json.loads((home / "plugins/.install-metadata.json").read_text())
        if not isinstance(metadata, dict):
            raise ValueError("invalid install metadata")
    except FileNotFoundError:
        metadata = {}
    except (OSError, ValueError):
        raise LifecycleError(
            "hermes_invalid_config", "Retained plugin provenance is unreadable"
        ) from None
    verified = {
        name
        for name, entry in metadata.items()
        if isinstance(entry, dict)
        and entry.get("source")
        and name not in {".", ".."}
        and "/" not in name
        and "\\" not in name
        and not (home / "plugins" / name).is_symlink()
        and any(
            (home / "plugins" / name / manifest).is_file()
            for manifest in (*MANIFEST_FILES, "plugin.json")
        )
    }
    return {
        **{
            key: [name for name in current.get(key, []) if name in verified]
            for key in ("enabled", "disabled")
        },
        "entries": {
            name: value
            for name, value in current.get("entries", {}).items()
            if name in verified
        },
    }


def _directory_manifest_winners(*, include_project: bool = True) -> dict[str, Any]:
    from hermes_cli.plugins import collect_directory_manifests
    from hermes_cli.plugins_discovery import resolve_manifest_winners

    manifests = collect_directory_manifests()
    if not include_project:
        manifests = [manifest for manifest in manifests if manifest.source != "project"]
    return resolve_manifest_winners(manifests)


def _manifest_selection_names(key: str, manifest: Any) -> set[str]:
    from hermes_cli.left_core_migration import legacy_plugin_keys

    return {key, manifest.name, *legacy_plugin_keys(key)}


def _selected_manifests(
    name: str, manifests: Mapping[str, Any]
) -> list[tuple[str, Any]]:
    if name in manifests:
        return [(name, manifests[name])]
    return [
        (key, manifest)
        for key, manifest in manifests.items()
        if name in _manifest_selection_names(key, manifest)
    ]


def _retained_after_overrides(
    retained: dict[str, Any],
    authored: dict[str, Any],
    *,
    shadowed: dict[str, list[str]] | None = None,
) -> dict[str, list[str]]:
    fields = ("enabled", "disabled")
    choices = set(authored.get("enabled", [])) | set(authored.get("disabled", []))
    aliases: dict[str, set[str]] = {}
    if choices and any(retained.get(field) for field in fields):
        try:
            winners = _directory_manifest_winners()
        except ImportError:
            winners = {}
        for key, manifest in winners.items():
            for name in _manifest_selection_names(key, manifest):
                aliases.setdefault(name, set()).add(key)
    overridden = {key for choice in choices for key in aliases.get(choice, {choice})}
    updated = {}
    for field in fields:
        values = []
        for name in retained.get(field, []):
            selected = aliases.get(name, {name})
            if covered := selected & overridden:
                if shadowed is not None:
                    shadowed.setdefault(field, []).extend(
                        [name] if covered == selected else sorted(covered)
                    )
                # A bare native name can select several category plugins.
                values.extend(sorted(selected - overridden))
            else:
                values.append(name)
        values.extend(authored.get(field, []))
        updated[field] = list(dict.fromkeys(values))
    return updated


def merge_native_section(
    home: Path,
    settings: Mapping[str, Any],
    *,
    shadowed: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Replace Fabric-owned choices, retaining choices made through Hermes."""
    authored = native_section(settings)
    current = copy.deepcopy(read_native_section(home))
    record_path = home / SETTINGS_RECORD
    try:
        previous = json.loads(record_path.read_text(encoding="utf-8"))
        if not isinstance(previous, dict):
            raise ValueError("invalid ownership record")
    except FileNotFoundError:
        previous = None
    except (OSError, ValueError):
        raise LifecycleError(
            "hermes_invalid_config", "Fabric plugin ownership record is unreadable"
        ) from None
    pending = _pending_settings(home)
    if pending is not None and _publication_digest(home, pending) == pending["after"]:
        previous = pending["ownership"]
    if previous is None:
        previous = {}
        current = _legacy_agent_choices(home, current)

    def remove_owned(retained: dict[str, Any], owned: Mapping[str, Any]) -> None:
        for key, old in owned.items():
            if isinstance(old, dict) and isinstance(retained.get(key), dict):
                remove_owned(retained[key], old)
                if not retained[key]:
                    retained.pop(key)
            elif key in retained and _typed_setting(retained[key]) == _typed_setting(
                old
            ):
                retained.pop(key)

    prior_choices = previous.get(_AGENT_SELECTIONS, {})
    if not isinstance(prior_choices, dict) or any(
        key not in {"enabled", "disabled"}
        or not isinstance(names, list)
        or any(not isinstance(name, str) for name in names)
        for key, names in prior_choices.items()
    ):
        raise LifecycleError(
            "hermes_invalid_config", "Fabric plugin ownership record is unreadable"
        )
    still_authored = {}
    for key in ("enabled", "disabled"):
        retained = common_utils.normalize_list(current.get(key))
        authored_names = set(previous.get(key, []))
        still_authored[key] = [name for name in retained if name in authored_names]
        current[key] = [name for name in retained if name not in authored_names]
    remove_owned(
        current,
        {
            key: value
            for key, value in previous.items()
            if key not in {"enabled", "disabled", _AGENT_SELECTIONS}
        },
    )
    if prior_choices:
        # An uninstall removes the authored selection as well as the agent's choice.
        still_shadowed: dict[str, list[str]] = {}
        _retained_after_overrides(
            prior_choices, still_authored, shadowed=still_shadowed
        )
        current.update(_retained_after_overrides(still_shadowed, current))

    def overlay(retained: dict[str, Any], incoming: Mapping[str, Any]) -> None:
        for key, value in incoming.items():
            if isinstance(value, dict):
                if not isinstance(retained.get(key), dict):
                    retained[key] = {}
                overlay(retained[key], value)
            else:
                retained[key] = copy.deepcopy(value)

    current.update(_retained_after_overrides(current, authored, shadowed=shadowed))
    overlay(
        current,
        {
            key: value
            for key, value in authored.items()
            if key not in {"enabled", "disabled"}
        },
    )
    current = {key: value for key, value in current.items() if value not in ([], {})}
    return current


def validate_persistence(
    config: AgentConfig, context: RuntimeContext | None, enabled: Iterable[str]
) -> None:
    """A state directory is core's existing confirmation of keep_state."""
    if not any(name != SUPPORT_PLUGIN for name in enabled):
        return
    settings = config.harness.settings if config.harness else {}
    if (
        context is None
        or not context.state_dir
        or not context.artifacts.root
        or not settings.get("sdk", {}).get("enabled", True)
    ):
        raise LifecycleError(
            "hermes_plugin_persistence_required",
            "Hermes plugins require runtime.keep_state: true, retained artifact storage, and the SDK cold-resume path",
        )


def _enabling_shell_command(command: str) -> bool:
    """Inspect literal command boundaries, rather than text in quoted arguments."""
    separators = re.compile(
        r"""'[^']*'|"(?:\\.|[^"\\])*"|\\[\s\S]|(?<!\S)#[^\n]*|[;&|()\n]+"""
    )
    start = 0
    segments = []
    for match in separators.finditer(command):
        if match[0][0] in ";&|()\n":
            segments.append(command[start : match.start()])
            start = match.end()
    segments.append(command[start:])
    try:
        commands = [shlex.split(segment, comments=True) for segment in segments]
    except ValueError:
        return False
    for words in commands:
        while words and (
            re.match(r"^[A-Za-z_][A-Za-z_0-9]*=", words[0])
            or words[0] in {"env", "command", "exec"}
        ):
            words = words[1:]
        if not words:
            continue
        program = re.split(r"[/\\]", words[0])[-1]
        args = words[1:]
        if re.fullmatch(r"(?:python(?:[0-9.]+)?|py)(?:\.exe)?", program):
            if "-m" not in args:
                continue
            module = args.index("-m") + 1
            if module >= len(args) or args[module] not in {
                "hermes_cli",
                "hermes_cli.main",
            }:
                continue
            args = args[module + 1 :]
        elif program not in {"hermes", "hermes.exe"}:
            continue
        if args and args[0].startswith("-"):
            try:
                from hermes_cli._parser import top_level_value_flag_sets
            except ImportError:
                value_flags, optional_flags = set(), set()
            else:
                value_flags, optional_flags = top_level_value_flag_sets()
            value_flags = {*value_flags, "-p", "--profile"}
            while args and args[0].startswith("-"):
                flag = args[0]
                if flag == "--":
                    args = args[1:]
                    break
                if flag in {"-h", "--help", "-V", "--version"}:
                    break
                takes_value = flag in value_flags or (
                    flag in optional_flags
                    and len(args) > 1
                    and not args[1].startswith("-")
                )
                args = args[2 if takes_value else 1 :]
        if args[:1] != ["plugins"]:
            continue
        actions = args[1:]
        # Hermes removes its profile option before parsing the command, even
        # when the option appears between the plugins group and its action.
        while actions:
            flag = actions[0]
            if flag in {"-p", "--profile"}:
                actions = actions[2:]
            elif flag.startswith("--profile="):
                actions = actions[1:]
            else:
                break
        if actions and actions[0] in {"enable", "install", "update"}:
            return True
    return False


def validate_enabling_tool(
    config: AgentConfig,
    context: RuntimeContext | None,
    tool_name: str,
    arguments: Mapping[str, Any],
) -> dict[str, str] | None:
    """Refuse ordinary native enable/install commands through Hermes tool results."""
    command = arguments.get("command", "")
    enabling = (
        tool_name in {"plugins_manage", "plugin_manage"}
        and arguments.get("action") in {"enable", "install", "update"}
    ) or (
        tool_name == "terminal"
        and isinstance(command, str)
        and _enabling_shell_command(command)
    )
    if enabling:
        try:
            validate_persistence(config, context, ["agent-installed"])
        except LifecycleError as error:
            return {"action": "block", "message": f"{error.code}: {error.message}"}
    return None


def install_tool_guard(manager: Any, guard: Any) -> Any:
    """Keep Fabric admission outside the registry cleared by forced discovery."""
    original = manager.invoke_hook

    def invoke_hook(name: str, **kwargs: Any) -> list[Any]:
        if name == "pre_tool_call":
            refusal = guard(kwargs.get("tool_name", ""), kwargs.get("args") or {})
            if refusal is not None:
                return [refusal]
        return original(name, **kwargs)

    manager.invoke_hook = invoke_hook

    def restore() -> None:
        if manager.invoke_hook is invoke_hook:
            manager.invoke_hook = original

    return restore


def sanitize_native_diagnostics() -> Any:
    """Keep Hermes registry exceptions out of Fabric's retained diagnostics."""
    logger = logging.getLogger("hermes_cli.plugins")

    # The native loader logs arbitrary exception text, including error arguments
    # from third-party packages. Fabric reports the safe load status separately.
    def drop_native_diagnostic(_record: logging.LogRecord) -> bool:
        return False

    logger.addFilter(drop_native_diagnostic)

    def restore() -> None:
        logger.removeFilter(drop_native_diagnostic)

    return restore


def observed_plugins(
    enabled: Iterable[str],
    listed: Iterable[Mapping[str, Any]],
    *,
    disabled: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Report observations without copying arbitrary plugin exceptions into results."""
    listed = list(listed)
    enabled = set(enabled)
    disabled = set(disabled)
    result = []
    for name in sorted(enabled | disabled):
        matches = _matches(name, listed)
        loaded = any(row.get("enabled") and not row.get("error") for row in matches)
        selected = name in enabled and name not in disabled
        row: dict[str, Any] = {"name": name, "enabled": selected, "loaded": loaded}
        if selected and not loaded:
            row["error"] = {
                "code": "hermes_plugin_load_failed",
                "message": "Enabled plugin failed to load",
            }
        result.append(row)
    return result


def configured(settings: Mapping[str, Any]) -> bool:
    """Whether the configuration names any plugin the start checks cover."""

    return bool(enabled_ids(settings) or plugin_entries(settings))


def _matches(
    plugin_id: str, listed: Iterable[Mapping[str, Any]]
) -> list[Mapping[str, Any]]:
    """Hermes's entries for ``plugin_id``.

    ``plugins.enabled`` selects a plugin by its registry key (``disk-cleanup``,
    ``image_gen/openai``) or its bare manifest name, so both are matched.
    """

    by_key = [entry for entry in listed if entry.get("key") == plugin_id]
    if by_key:
        return by_key
    return [entry for entry in listed if entry.get("name") == plugin_id]


def check_enabled(
    enabled: list[tuple[str, str]],
    listed: Iterable[Mapping[str, Any]],
    disabled: Iterable[str] = (),
) -> None:
    """Fail unless every ``(field, id)`` in ``enabled`` is present, enabled, and
    loaded, and not also turned off.

    ``listed`` is Hermes's ``get_plugin_manager().list_plugins()`` after
    discovery. Hermes silently ignores an unknown ``plugins.enabled`` id and
    records a load failure only as the entry's ``error``, so both would
    otherwise go unnoticed until the agent misses the capability.
    """

    listed = list(listed)
    disabled = set(disabled)

    def lookup(plugin_id: str) -> str | None:
        if plugin_id in disabled:
            return "its entry also sets enabled: false"
        matches = _matches(plugin_id, listed)
        if not matches:
            return None
        if any(entry.get("enabled") and not entry.get("error") for entry in matches):
            return ""
        return (
            "native plugin load failed"
            if any(entry.get("error") for entry in matches)
            else "not enabled"
        )

    common_plugins.check_requested(enabled, lookup, harness=HARNESS, label=LABEL)


def check_bundled(
    entries: Iterable[PluginEntry], listed: Iterable[Mapping[str, Any]]
) -> None:
    """Fail when a ``bundled`` entry names a plugin Hermes doesn't ship."""

    listed = list(listed)
    for plugin in entries:
        if plugin.section != "bundled":
            continue
        matches = _matches(plugin.plugin, listed)
        if not matches:
            raise LifecycleError(
                common_plugins.not_found_code(HARNESS),
                f"{LABEL} plugin {plugin.plugin!r} was not found",
                metadata={"field": plugin.field, "plugin": plugin.plugin},
            )
        sources = {str(entry.get("source")) for entry in matches}
        if BUNDLED_SOURCE not in sources:
            raise LifecycleError(
                "hermes_invalid_config",
                f"Hermes plugin {plugin.plugin!r} doesn't ship with Hermes; "
                "list it under plugins.external",
                metadata={
                    "field": plugin.field,
                    "plugin": plugin.plugin,
                    "source": sorted(sources),
                },
            )


def check_loaded_plugins(settings: Mapping[str, Any]) -> None:
    """Run the start checks against Hermes's discovered plugins."""

    enabled = enabled_ids(settings)
    entries = plugin_entries(settings)
    if not enabled and not any(plugin.section == "bundled" for plugin in entries):
        return
    from hermes_cli.plugins import get_plugin_manager

    listed = get_plugin_manager().list_plugins()
    check_bundled(entries, listed)
    check_enabled(enabled, listed, disabled_ids(settings))


# --- External plugins -------------------------------------------------------


@dataclass(frozen=True)
class MountedPlugin:
    """One ``plugins.external.paths`` entry: the plugin's manifest name and its folder."""

    index: int
    name: str
    path: Path

    @property
    def field(self) -> str:
        return f"{PLUGINS_FIELD}.external.paths[{self.index}]"


def _manifest_name(folder: Path, field: str) -> str:
    """The plugin's name as Hermes reads it: ``name`` in the manifest, else the
    folder's name."""

    # Parse the manifest as Hermes does: its YAML helper, not PyYAML, which
    # a Hermes install doesn't ship.
    import hermes_yaml as yaml

    manifest = next(
        (folder / name for name in MANIFEST_FILES if (folder / name).is_file()), None
    )
    if manifest is None:
        raise LifecycleError(
            "hermes_plugin_invalid",
            f"Hermes plugin folder {str(folder)!r} has no plugin.yaml",
            metadata={
                "field": field,
                "path": str(folder),
                "reason": "missing_manifest",
            },
        )
    try:
        data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise LifecycleError(
            "hermes_plugin_invalid",
            f"Hermes plugin manifest {str(manifest)!r} can't be read: {error}",
            metadata={
                "field": field,
                "path": str(manifest),
                "reason": "invalid_manifest",
            },
        ) from error
    if not isinstance(data, dict):
        raise LifecycleError(
            "hermes_plugin_invalid",
            f"Hermes plugin manifest {str(manifest)!r} is not a mapping",
            metadata={
                "field": field,
                "path": str(manifest),
                "reason": "invalid_manifest",
            },
        )
    name = data.get("name", folder.name)
    if (
        not isinstance(name, str)
        or not name
        or name in {".", ".."}
        or "/" in name
        or "\\" in name
        or name.startswith((".", "__"))
    ):
        raise LifecycleError(
            "hermes_plugin_invalid",
            f"Hermes plugin manifest {str(manifest)!r} has an invalid name {name!r}",
            metadata={"field": field, "path": str(manifest), "reason": "invalid_name"},
        )
    return name


def plan_mounted(
    settings: Mapping[str, Any], base_dir: str | Path
) -> list[MountedPlugin]:
    """Check ``plugins.external.paths`` and read each plugin's name.

    A relative entry resolves against ``base_dir``. Fails with
    ``hermes_plugin_not_found`` for a missing folder or an ``external`` entry
    no folder provides, ``hermes_plugin_invalid`` for a folder without a
    readable manifest, and ``hermes_plugin_duplicate`` when two folders share
    a name.
    """

    mounted: list[MountedPlugin] = []
    names: dict[str, MountedPlugin] = {}
    for index, entry in enumerate(external_paths(settings)):
        field = f"{PLUGINS_FIELD}.external.paths[{index}]"
        resolved = common_plugins.resolve_plugin_path(
            entry, base_dir, harness=HARNESS, label=LABEL, field=field
        )
        path = Path(entry).expanduser()
        if not path.is_absolute():
            path = Path(base_dir) / path
        if not resolved.is_dir():
            raise LifecycleError(
                "hermes_plugin_invalid",
                f"Hermes plugin path {str(path)!r} is not a folder",
                metadata={"field": field, "path": str(path), "reason": "not_a_folder"},
            )
        plugin = MountedPlugin(index, _manifest_name(path, field), resolved)
        if (earlier := names.get(plugin.name)) is not None:
            raise LifecycleError(
                "hermes_plugin_duplicate",
                f"Hermes plugin {plugin.name!r} is in {earlier.field} and {field}",
                metadata={
                    "field": field,
                    "plugin": plugin.name,
                    "paths": [str(earlier.path), str(plugin.path)],
                },
            )
        names[plugin.name] = plugin
        mounted.append(plugin)
    for plugin in plugin_entries(settings):
        if plugin.section == "external" and plugin.plugin not in names:
            raise LifecycleError(
                common_plugins.not_found_code(HARNESS),
                f"Hermes plugin {plugin.plugin!r} is not in any "
                "plugins.external.paths folder",
                metadata={"field": plugin.field, "plugin": plugin.plugin},
            )
    return mounted


LINKS_RECORD = ".nemo-fabric-plugin-links.json"


def _read_links_record(hermes_home: Path) -> dict[str, str]:
    """The links an earlier start made, by plugin name, with their targets."""

    try:
        record = json.loads((hermes_home / LINKS_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(record, dict):
        return {}
    return {str(name): str(target) for name, target in record.items()}


def _write_links_record(hermes_home: Path, record: Mapping[str, str]) -> None:
    path = hermes_home / LINKS_RECORD
    if record:
        # Replace the record whole, so a failed write keeps the previous one.
        partial = path.with_name(f"{path.name}.partial")
        partial.write_text(json.dumps(dict(record), sort_keys=True), encoding="utf-8")
        os.replace(partial, path)
    else:
        path.unlink(missing_ok=True)


def _is_recorded_link(link: Path, record: Mapping[str, str]) -> bool:
    """Whether ``link`` is a symlink NeMo Fabric made and nothing has replaced."""

    try:
        return link.is_symlink() and os.readlink(link) == record.get(link.name)
    except OSError:
        return False


def stage_mounted(
    mounted: Iterable[MountedPlugin],
    hermes_home: Path,
    links: list[Path] | None = None,
) -> list[Path]:
    """Link each mounted plugin into ``$HERMES_HOME/plugins/<name>``.

    Each link is recorded in ``$HERMES_HOME/.nemo-fabric-plugin-links.json``. A link of that
    name that an earlier start recorded is replaced; anything else of that
    name, whether a folder or a symlink, belongs to the user or the agent, so
    start fails with ``hermes_plugin_duplicate`` rather than shadow it.
    Returns the links made, for :func:`remove_mounted`, appending each to
    ``links`` as it's made when given; links made before a failure are
    removed.
    """

    plugins_dir = hermes_home / "plugins"
    links = [] if links is None else links
    record = _read_links_record(hermes_home)
    try:
        for plugin in mounted:
            plugins_dir.mkdir(parents=True, exist_ok=True)
            link = plugins_dir / plugin.name
            if _is_recorded_link(link, record):
                link.unlink()
            elif link.is_symlink() or link.exists():
                raise LifecycleError(
                    "hermes_plugin_duplicate",
                    f"Hermes plugin {plugin.name!r} from {plugin.field} has the "
                    "name of a plugin already in the Hermes home",
                    metadata={
                        "field": plugin.field,
                        "plugin": plugin.name,
                        "paths": [str(link), str(plugin.path)],
                    },
                )
            record[plugin.name] = str(plugin.path)
            _write_links_record(hermes_home, record)
            link.symlink_to(plugin.path, target_is_directory=True)
            links.append(link)
    except BaseException:
        remove_mounted(links)
        raise
    return links


def remove_mounted(links: Iterable[Path]) -> None:
    """Remove the links :func:`stage_mounted` made; the plugin folders stay.

    A link the user or the agent replaced since start is left alone.
    """

    records: dict[Path, dict[str, str]] = {}
    for link in links:
        hermes_home = link.parent.parent
        record = records.setdefault(hermes_home, _read_links_record(hermes_home))
        try:
            if _is_recorded_link(link, record):
                link.unlink()
        except OSError:
            # Keep the entry, so a later start can still replace the link.
            LOGGER.warning(
                "Hermes plugin link %s could not be removed", link, exc_info=True
            )
            continue
        record.pop(link.name, None)
    for hermes_home, record in records.items():
        try:
            _write_links_record(hermes_home, record)
        except OSError:
            LOGGER.warning(
                "Hermes plugin link record in %s could not be updated",
                hermes_home,
                exc_info=True,
            )
