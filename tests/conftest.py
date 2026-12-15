# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
import types
import typing
import venv
from collections.abc import Callable
from collections.abc import Iterator
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest
import pytest_asyncio
import requests
from _utils.fail_on_skip import pytest_addoption  # noqa: F401
from _utils.fail_on_skip import pytest_runtest_makereport  # noqa: F401
from _utils.fail_on_skip import pytest_make_collect_report  # noqa: F401
from _utils.fail_on_skip import pytest_sessionfinish  # noqa: F401
from _utils.fail_on_skip import pytest_terminal_summary  # noqa: F401

CUR_DIR = Path(__file__).parent.resolve()
REPO_ROOT = CUR_DIR.parent.resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(name="deadline_millis")
def deadline_millis_fixture():
    return int((time.time() + 3600) * 1000)


@pytest.fixture(name="requires_harbor", scope="session")
def requires_harbor_fixture():
    try:
        version("harbor")
    except PackageNotFoundError:
        pytest.skip("Harbor is not installed")


@pytest.fixture(name="requires_hermes_agent", scope="session")
def requires_hermes_agent_fixture():
    try:
        import run_agent  # noqa: F401
    except ModuleNotFoundError:
        pytest.skip("Hermes Agent is not installed")


@pytest.fixture(name="python_adapter_environment")
def python_adapter_environment_fixture(tmp_path) -> Callable[[Path], Path]:
    """Register fixture sources in a separate Python environment."""
    environment = tmp_path / "adapter-python"
    venv.EnvBuilder(with_pip=False, symlinks=os.name != "nt").create(environment)
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    site_packages = Path(
        subprocess.check_output(
            [
                str(python),
                "-I",
                "-c",
                "import sysconfig; print(sysconfig.get_path('purelib'))",
            ],
            text=True,
        ).strip()
    )
    parent_site = sysconfig.get_path("purelib")
    paths = []

    def register(source: Path) -> Path:
        paths.append(str(source.resolve()))
        entries = [*paths, f"import site; site.addsitedir({parent_site!r})"]
        (site_packages / "fabric_test_sources.pth").write_text("\n".join(entries) + "\n")
        return python

    return register


@pytest.fixture(name="requires_freehand", scope="session")
def requires_freehand_fixture():
    pytest.importorskip("freehand", reason="FreeHand is installed separately")


@pytest.fixture(name="deepagents_extension")
def deepagents_extension_fixture(monkeypatch) -> str:
    """Make the custom tool and middleware fixture package importable.

    The package is added to ``sys.path`` for in-process adapter tests.
    Subprocess tests register the source with ``python_adapter_environment``.
    Returns the package name.
    """
    source = CUR_DIR / "fixtures" / "deepagents_extension" / "src"
    monkeypatch.syspath_prepend(str(source))
    return "fabric_test_extension"


@pytest.fixture(name="restore_environ", autouse=True)
def restore_environ_fixture():
    """
    Fixture to restore the environment variables after a test.
    Since many of the adapters rely on environment variables, this fixture ensures that any changes made to
    environment variables during a test are reverted back to their original state after the test completes.
    """
    orig_vars = os.environ.copy()
    yield os.environ

    for key, value in orig_vars.items():
        os.environ[key] = value

    # Delete any new environment variables
    # Iterating over a copy of the keys as we will potentially be deleting keys in the loop
    for key in list(os.environ.keys()):
        if key not in orig_vars:
            del os.environ[key]


@pytest.fixture(name="repo_root", scope="session")
def repo_root_fixture() -> Path:
    return CUR_DIR.parent.resolve()


@pytest.fixture(name="runtime_status_validator")
def runtime_status_validator_fixture(repo_root):
    import json
    from jsonschema import Draft202012Validator

    schema = json.loads(
        (repo_root / "schemas/sdk/runtime-status-report.schema.json").read_text()
    )
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


@pytest.fixture(name="default_skill")
def default_skill_fixture() -> Path:
    return CUR_DIR / "fixtures" / "default"


@pytest.fixture(name="alternate_skill")
def alternate_skill_fixture() -> Path:
    return CUR_DIR / "fixtures" / "alternate"


@pytest.fixture(name="make_read_only")
def make_read_only_fixture() -> Iterator[Callable[[Path], Path]]:
    """Remove write permission from a folder and everything in it, as a read-only
    mount does, and restore it after the test so the folder can be cleaned up.

    Use with ``_utils.utils.POSIX_PERMISSIONS``: Windows and root ignore it.
    """
    changed: list[Path] = []

    def make_read_only(root: Path) -> Path:
        for path in [root, *root.rglob("*")]:
            path.chmod(path.stat().st_mode & ~0o222)
            changed.append(path)
        return root

    try:
        yield make_read_only
    finally:
        for path in changed:
            path.chmod(path.stat().st_mode | 0o200)


@pytest.fixture(name="hermes_shim_agent_dir_src", scope="session")
def hermes_shim_agent_dir_src_fixture() -> Path:
    agent_dir = CUR_DIR / "fixtures" / "hermes-shim-agent"
    assert agent_dir.exists(), f"Missing Hermes shim agent directory: {agent_dir}"
    return agent_dir


def _copy_agent_dir(src_dir: Path, tmp_path: Path, agent_name: str) -> Path:
    """
    Creates a temporary copy of the specified agent directory for testing.
    This mirrors the behavior of the smoke tests.
    """
    assert src_dir.exists(), f"Missing directory: {src_dir}"
    agent_dir = tmp_path / agent_name
    shutil.copytree(src_dir, agent_dir, ignore=shutil.ignore_patterns("artifacts"))
    assert agent_dir.exists(), f"Missing {agent_name} directory: {agent_dir}"
    return agent_dir.resolve()


@pytest.fixture(name="hermes_shim_agent_dir")
def hermes_shim_agent_dir_fixture(
    hermes_shim_agent_dir_src: Path,
    tmp_path: Path,
    python_adapter_environment,
) -> Path:
    """Creates a temporary copy of the Hermes shim agent directory."""
    root = _copy_agent_dir(hermes_shim_agent_dir_src, tmp_path, "hermes-shim-agent")
    adapter = root / "adapters/hermes-shim"
    descriptor_path = adapter / "hermes-shim.fabric-adapter.json"
    descriptor = json.loads(descriptor_path.read_text())
    descriptor["runner"]["python"] = str(python_adapter_environment(adapter / "src"))
    descriptor["runner"].pop("env")
    descriptor_path.write_text(json.dumps(descriptor))
    return root


@pytest.fixture(name="code_review_agent_dir")
def code_review_agent_dir_fixture(repo_root: Path, tmp_path: Path) -> Path:
    """
    Creates a writable copy of the example's assets for runtime tests.
    """
    return _copy_agent_dir(
        repo_root / "examples" / "code_review_agent",
        tmp_path,
        "code-review-agent",
    )

@pytest.fixture(name="api_server_session", scope="session")
def api_server_session_fixture(unused_tcp_port_factory) -> Iterator[str]:
    from _utils.mock_api_server import mock_api_server

    with mock_api_server(unused_tcp_port_factory()) as base_url:
        yield base_url


@pytest.fixture(name="api_server")
def api_server_fixture(api_server_session: str) -> Iterator[str]:
    yield api_server_session

    requests.post(f"{api_server_session}/_reset", timeout=5)


@pytest.fixture(name="adapter_ids")
def adapter_ids_fixture() -> dict[str, str]:
    return {
        "deepagents": "nvidia.fabric.langchain.deepagents",
        "claude": "nvidia.fabric.claude",
        "codex": "nvidia.fabric.codex",
        "hermes": "nvidia.fabric.hermes",
        "openclaw": "nvidia.fabric.openclaw",
    }


def _mcp_server(
    transport: typing.Literal["sse", "streamable-http"],
    port: int,
    tmp_path: Path,
) -> Iterator[tuple[str, Path]]:
    endpoint = "sse" if transport == "sse" else "mcp"
    log_path = tmp_path / "log.jsonl"
    process = subprocess.Popen(
        [
            sys.executable,
            str(CUR_DIR / "_utils" / "logging_mcp_server.py"),
            "--port",
            str(port),
            "--transport",
            transport,
            "--log-requests",
            str(log_path),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 30
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(
                    f"MCP server exited with status {process.returncode} before becoming healthy"
                )
            try:
                response = requests.get(f"{base_url}/health", timeout=1)
                if response.status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(0.1)
        else:
            raise RuntimeError("MCP server did not become healthy within 30 seconds")

        yield f"{base_url}/{endpoint}", log_path
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@pytest.fixture(name="mcp_server", scope="session")
def mcp_server_fixture(
    unused_tcp_port_factory,
    tmpdir_factory: pytest.TempPathFactory,
) -> Iterator[tuple[str, Path]]:
    yield from _mcp_server("streamable-http", unused_tcp_port_factory(), tmpdir_factory.mktemp("mcp_server"))


@pytest.fixture(name="sse_mcp_server", scope="session")
def sse_mcp_server_fixture(
    unused_tcp_port_factory,
    tmpdir_factory: pytest.TempPathFactory,
) -> Iterator[tuple[str, Path]]:
    yield from _mcp_server("sse", unused_tcp_port_factory(), tmpdir_factory.mktemp("sse_mcp_server"))


@pytest.fixture(name="nemo_relay")
def nemo_relay_fixture(
    tmp_path: Path,
) -> types.ModuleType:
    os.environ["XDG_CONFIG_HOME"] = str(tmp_path / "xdg-config")
    return pytest.importorskip("nemo_relay", reason="nemo-relay extra is required")


@pytest.fixture(name="mock_nvidia_api_key")
def mock_nvidia_api_key_fixture() -> str:
    nak = "test123"
    os.environ["NVIDIA_API_KEY"] = nak
    return nak


@pytest_asyncio.fixture(name="server_sdk_bridge", loop_scope="function")
async def server_sdk_bridge_fixture(tmp_path):
    if sys.platform == "win32":
        yield None, None
        return
    from nemo_fabric.runtime_server.state import RuntimeServer
    from nemo_fabric.runtime_server import transport

    with tempfile.TemporaryDirectory(prefix="sdk-health-", dir="/tmp") as directory:
        socket_path = Path(directory) / "fabric.sock"
        provider = tmp_path / "check-provider"
        fixture = CUR_DIR / "fixtures/runtime_check_provider.py"
        provider.write_text(f"#!{sys.executable}\n" + fixture.read_text())
        provider.chmod(0o700)
        log = tmp_path / "check-commands.jsonl"
        os.environ["NEMO_FABRIC_OPEN_SHELL_PROVIDER"] = str(provider)
        os.environ["FABRIC_HOST_SOCKET"] = str(socket_path)
        os.environ["FABRIC_CHECK_COMMAND_LOG"] = str(log)
        host = RuntimeServer(directory=Path(directory))
        ready, stop = asyncio.Event(), asyncio.Event()
        serving = asyncio.create_task(
            transport.serve(
                host, socket_path=socket_path, ready_event=ready, stop_event=stop
            )
        )
        await asyncio.wait_for(ready.wait(), 5)
        try:
            yield host, log
        finally:
            stop.set()
            await asyncio.wait_for(serving, 5)
