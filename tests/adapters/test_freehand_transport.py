# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, build_opener

import pytest
from jsonschema import Draft202012Validator
from nemo_fabric_adapters.common.lifecycle import LifecycleError
from nemo_fabric_adapters.freehand.transport import (
    endpoint,
    protect_opener,
    resolve_endpoint,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "url,credentialed,allowed",
    [
        ("https://model.example/v1", True, True),
        ("http://model.example/v1", True, False),
        ("http://model.example/v1", False, True),
        ("http://127.0.0.1:8000/v1", True, True),
        ("http://localhost:8000/v1", True, True),
        ("http://inference.localhost/v1", True, True),
        ("http://[::1]:8000/v1", True, True),
        ("http://localhost.attacker.example/v1", True, False),
        ("http://127.0.0.1.attacker.example/v1", True, False),
        ("https://user:secret@model.example/v1", True, False),
    ],
)
def test_credential_endpoint_policy(url, credentialed, allowed):
    if allowed:
        endpoint(url, credentialed=credentialed, code="endpoint_error")
    else:
        with pytest.raises(LifecycleError):
            endpoint(url, credentialed=credentialed, code="endpoint_error")


@pytest.fixture(name="redirect_servers")
def redirect_servers_fixture():
    received = []
    redirects = []

    class RedirectHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            # Drain POST bodies before closing so macOS/Windows do not reset
            # the connection while urllib consumes the redirect response.
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if self.path.startswith("/redirect"):
                redirects.append(dict(self.headers))
                self.send_response(302)
                self.send_header(
                    "Location",
                    "/ok"
                    if self.path == "/redirect-same"
                    else f"http://127.0.0.1:{target.server_port}/ok",
                )
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            received.append(
                (
                    self.server.server_port,
                    self.headers.get("Authorization") or self.headers.get("X-Api-Key"),
                )
            )
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        do_POST = do_GET

        def log_message(self, *args):
            pass

    origin = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    target = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    threads = [
        threading.Thread(
            target=s.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        for s in (origin, target)
    ]
    for thread in threads:
        thread.start()
    try:
        yield (
            f"http://127.0.0.1:{origin.server_port}",
            received,
            origin.server_port,
            target.server_port,
            redirects,
        )
    finally:
        for server in (origin, target):
            server.shutdown()
            server.server_close()
        for thread in threads:
            thread.join()


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize(
    "path,credentialed,blocked",
    [
        ("/redirect-same", True, False),
        ("/redirect-cross", True, True),
        ("/redirect-cross", False, False),
    ],
)
def test_credentials_stay_on_origin(
    redirect_servers, native, path, credentialed, blocked, request
):
    url, received, origin, target, _ = redirect_servers
    if native:
        request.getfixturevalue("requires_freehand")
        from nemo_fabric_adapters.freehand import native as integration
        from freehand.runtime import providers

        opener = providers._abortable_opener(SimpleNamespace(track=lambda sock: sock))
    else:
        opener = protect_opener(build_opener())
    req = Request(
        url + path,
        data=b"{}",
        headers={"Authorization": "Bearer fixture"} if credentialed else {},
    )
    if blocked:
        with pytest.raises(HTTPError) as caught:
            opener.open(req, timeout=2)
        assert caught.value.code == 403
        assert received == []
    else:
        with opener.open(req, timeout=2) as response:
            assert response.status == 200
        assert received == [
            (
                origin if path.endswith("same") else target,
                "Bearer fixture" if credentialed else None,
            )
        ]


@pytest.mark.skipif(
    os.name != "posix",
    reason="Native FreeHand CLI qualification requires a supported POSIX adapter environment",
)
@pytest.mark.usefixtures("requires_freehand")
@pytest.mark.parametrize(
    "header", ["Authorization", "User-Agent", "session_id", "x-session-id"]
)
def test_native_mcp_cli_blocks_credential_redirect(redirect_servers, tmp_path, header):
    url, received, _, proxy, redirects = redirect_servers
    os.environ["http_proxy"] = f"http://127.0.0.1:{proxy}"
    os.environ["HTTP_PROXY"] = os.environ["http_proxy"]
    os.environ["no_proxy"] = os.environ["NO_PROXY"] = ""
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.json").write_text(
        json.dumps(
            {
                "mcp_servers": {
                    "docs": {
                        "url": url + "/redirect-cross",
                        "headers": {header: "Bearer fixture"},
                    }
                }
            }
        )
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "nemo_fabric_adapters.freehand.mcp_cli",
            "tools",
            "docs",
        ],
        env={**os.environ, "FREEHAND_HOME": str(home)},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert len(redirects) == 1, result.stderr
    assert {k.lower(): v for k, v in redirects[0].items()}[
        header.lower()
    ] == "Bearer fixture"
    assert "HTTP 403" in result.stderr + result.stdout
    assert received == []
    assert "fixture" not in result.stderr


@pytest.mark.parametrize(
    "provider,settings,url,valid",
    [
        ("openai-responses", {"auth": "none"}, None, False),
        ("openai-responses", {"auth": "none"}, "http://model.example/v1", True),
        ("openai-chat", {}, "http://model.example/v1", False),
        ("openai-chat", {}, "https://model.example/v1", True),
        ("openai-chat", {}, "http://127.0.0.1:8000/v1", True),
    ],
)
def test_model_endpoint_metadata_admission(provider, settings, url, valid):
    descriptor = json.loads(
        (ROOT / "adapters/python/freehand/freehand.fabric-adapter.json").read_text()
    )
    model = {
        "provider": provider,
        "model": "fixture",
        "settings": settings,
        "api_key_env": "FIXTURE_KEY",
    }
    if url:
        model["base_url"] = url
    assert Draft202012Validator(descriptor["model_schema"]).is_valid(model) is valid


@pytest.mark.parametrize("args", [[], ["--debug"]])
def test_http_mcp_arguments_metadata_admission(args):
    descriptor = json.loads(
        (ROOT / "adapters/python/freehand/freehand.fabric-adapter.json").read_text()
    )
    config = {
        "models": {"default": {}},
        "mcp": {
            "servers": {
                "docs": {
                    "transport": "streamable-http",
                    "url": "https://docs.example/mcp",
                    "args": args,
                }
            }
        },
    }
    assert Draft202012Validator(descriptor["config_schema"]).is_valid(config) is (
        not args
    )


@pytest.mark.usefixtures("requires_freehand")
@pytest.mark.parametrize(
    "path,blocked", [("/redirect-cross", True), ("/redirect-same", False)]
)
def test_anthropic_sdk_credentials_stay_on_origin(redirect_servers, path, blocked):
    from nemo_fabric_adapters.freehand import native as integration
    from freehand.runtime import providers

    url, received, origin, _, _ = redirect_servers
    client = providers.anthropic_client("fixture", url, timeout=2)
    try:
        if blocked:
            with pytest.raises(ValueError, match="Cross-origin"):
                client._client.get(url + path, headers={"X-Api-Key": "fixture"})
            assert received == []
        else:
            response = client._client.get(url + path, headers={"X-Api-Key": "fixture"})
            assert response.status_code == 200
            assert received == [(origin, "fixture")]
    finally:
        client.close()


@pytest.mark.parametrize(
    "value,expected",
    [
        ("${FREEHAND_TEST_ENDPOINT}", "https://example.test/v1"),
        ("https://example.test/v1/$USER", "https://example.test/v1/$USER"),
        ("https://example.test/v1/${USER}", "https://example.test/v1/${USER}"),
        ("${FREEHAND_TEST_MISSING_ENDPOINT}", "${FREEHAND_TEST_MISSING_ENDPOINT}"),
    ],
)
def test_endpoint_expansion_preserves_literal_url_paths(monkeypatch, value, expected):
    monkeypatch.setenv("USER", "alice")
    monkeypatch.setenv("FREEHAND_TEST_ENDPOINT", "https://example.test/v1")
    monkeypatch.delenv("FREEHAND_TEST_MISSING_ENDPOINT", raising=False)
    assert resolve_endpoint(value) == expected


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("credentialed", [False, True])
def test_loopback_credentials_bypass_environment_proxy(
    redirect_servers, native, credentialed, request
):
    url, received, origin, proxy, _ = redirect_servers
    os.environ["http_proxy"] = f"http://127.0.0.1:{proxy}"
    os.environ["HTTP_PROXY"] = os.environ["http_proxy"]
    os.environ["no_proxy"] = os.environ["NO_PROXY"] = ""
    if native:
        request.getfixturevalue("requires_freehand")
        from nemo_fabric_adapters.freehand import native as integration
        from freehand.runtime import providers

        opener = providers._abortable_opener(SimpleNamespace(track=lambda sock: sock))
    else:
        opener = protect_opener(build_opener())
    headers = {"Authorization": "Bearer fixture"} if credentialed else {}
    with opener.open(
        Request(url + "/ok", data=b"{}", headers=headers), timeout=3
    ) as response:
        assert response.status == 200
    assert received == [
        (origin if credentialed else proxy, "Bearer fixture" if credentialed else None)
    ]


@pytest.mark.usefixtures("requires_freehand")
@pytest.mark.parametrize(
    "hostname,blocked", [("127.0.0.1", False), ("inference.localhost", True)]
)
def test_anthropic_loopback_credentials_do_not_reach_proxy(
    redirect_servers, hostname, blocked
):
    from nemo_fabric_adapters.freehand import native as integration
    from freehand.runtime import providers

    url, received, origin, proxy, _ = redirect_servers
    url = url.replace("127.0.0.1", hostname)
    os.environ["http_proxy"] = f"http://127.0.0.1:{proxy}"
    os.environ["HTTP_PROXY"] = os.environ["http_proxy"]
    os.environ["no_proxy"] = os.environ["NO_PROXY"] = ""
    client = providers.anthropic_client("fixture", url, timeout=2)
    try:
        if blocked:
            with pytest.raises(ValueError, match="direct connection"):
                client._client.get(url + "/ok", headers={"X-Api-Key": "fixture"})
            assert received == []
        else:
            response = client._client.get(url + "/ok", headers={"X-Api-Key": "fixture"})
            assert response.status_code == 200
            assert received == [(origin, "fixture")]
    finally:
        client.close()


@pytest.mark.skipif(
    os.name != "posix",
    reason="Native FreeHand CLI qualification requires a supported POSIX adapter environment",
)
@pytest.mark.usefixtures("requires_freehand")
def test_mcp_gateway_credentials_are_scoped_to_selected_server(
    redirect_servers, tmp_path
):
    url, received, _, target, redirects = redirect_servers
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.json").write_text(
        json.dumps(
            {
                "mcp_servers": {
                    "private": {
                        "url": url + "/private",
                        "headers": {"User-Agent": "Bearer fixture"},
                    },
                    "public": {"url": url + "/redirect-cross"},
                }
            }
        )
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "nemo_fabric_adapters.freehand.mcp_cli",
            "tools",
            "public",
        ],
        env={**os.environ, "FREEHAND_HOME": str(home)},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert len(redirects) == 1, result.stderr
    assert received == [(target, None)]
    assert "HTTP 403" not in result.stderr + result.stdout
