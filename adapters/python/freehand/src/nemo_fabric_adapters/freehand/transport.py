# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Protect credentials in FreeHand's integrated model and MCP HTTP clients.

Resolve whole-value environment references and validate endpoints: credentials
require HTTPS except on canonical loopback HTTP addresses. Treat non-protocol
headers and explicitly configured MCP headers as potentially sensitive, and
block credential-bearing redirects across origins (scheme, hostname, or port).
Credentialed loopback HTTP bypasses urllib proxies; the Anthropic client rejects
proxy use and requires NO_PROXY instead.

These checks wrap existing native transports. They do not restrict arbitrary
bash commands; environment-level controls govern that network boundary.
"""

import os
import re
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import BaseHandler, HTTPRedirectHandler, ProxyHandler

from nemo_fabric_adapters.common.lifecycle import LifecycleError


# Shared with descriptor admission. HTTP credentials are permitted only on
# canonical loopback addresses (including RFC 6761 .localhost names).
CREDENTIAL_URL_PATTERN = (
    r"^([hH][tT][tT][pP][sS]://|[hH][tT][tT][pP]://"
    r"((([A-Za-z0-9-]+\.)*[lL][oO][cC][aA][lL][hH][oO][sS][tT])|127\.0\.0\.1|\[::1\])"
    r"(:[0-9]+)?([/?#]|$))"
)
_PROTOCOL_HEADERS = {
    "accept",
    "accept-encoding",
    "connection",
    "content-length",
    "content-type",
    "host",
    "user-agent",
    "session_id",
    "x-session-id",
    "mcp-session-id",
    "mcp-protocol-version",
}


def resolve_endpoint(value):
    value = value.strip()
    if re.fullmatch(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}", value):
        return os.path.expandvars(value).strip()
    return value


def endpoint(url, *, credentialed, code):
    try:
        parsed = urlsplit(url)
        parsed.port
        valid = (
            parsed.scheme in {"http", "https"}
            and parsed.hostname
            and not parsed.username
            and not parsed.password
        )
    except ValueError:
        valid = False
    if not valid:
        raise LifecycleError(
            code, "Use a valid HTTP(S) endpoint without URL credentials"
        )
    if credentialed and not re.match(CREDENTIAL_URL_PATTERN, url):
        raise LifecycleError(
            code,
            "Credentialed endpoints require HTTPS; HTTP is allowed only on loopback",
        )
    return parsed


def _credentialed(request, headers_by_origin=None):
    # Native protocol headers are public routing metadata. Any caller-supplied
    # extra header may carry a credential, regardless of its name.
    configured = (headers_by_origin or {}).get(_origin(request.full_url), ())
    return any(
        name.lower() in configured or name.lower() not in _PROTOCOL_HEADERS
        for name, _ in request.header_items()
    )


def _origin(url):
    parsed = urlsplit(url)
    return (
        parsed.scheme,
        parsed.hostname,
        parsed.port
        if parsed.port is not None
        else (443 if parsed.scheme == "https" else 80),
    )


class CredentialRequestPolicy(BaseHandler):
    def __init__(self, headers_by_origin=None):
        self.headers_by_origin = headers_by_origin

    def http_request(self, request):
        if _credentialed(request, self.headers_by_origin):
            try:
                endpoint(
                    request.full_url,
                    credentialed=True,
                    code="freehand_insecure_endpoint",
                )
            except LifecycleError:
                raise HTTPError(
                    request.full_url, 403, "Unsafe credential transport", {}, None
                ) from None
        return request

    https_request = http_request


class CredentialRedirectPolicy(HTTPRedirectHandler):
    handler_order = 499  # Run before urllib's default redirect handler.

    def __init__(self, headers_by_origin=None):
        self.headers_by_origin = headers_by_origin

    def redirect_request(self, request, fp, code, message, headers, newurl):
        if _credentialed(request, self.headers_by_origin) and _origin(
            request.full_url
        ) != _origin(newurl):
            raise HTTPError(
                request.full_url,
                403,
                "Cross-origin credential redirect blocked",
                headers,
                None,
            )
        return super().redirect_request(request, fp, code, message, headers, newurl)


def _direct_loopback_proxy(http_open, headers_by_origin):
    def open_proxy(request):
        if (
            request.type == "http"
            and _credentialed(request, headers_by_origin)
            and re.match(CREDENTIAL_URL_PATTERN, request.full_url)
        ):
            return None  # Connect directly; never expose a local credential to a proxy.
        return http_open(request)

    return open_proxy


def protect_opener(opener, *, headers_by_origin=None):
    for handler in opener.handlers:
        if isinstance(handler, ProxyHandler) and hasattr(handler, "http_open"):
            handler.http_open = _direct_loopback_proxy(
                handler.http_open, headers_by_origin
            )
    opener.add_handler(CredentialRequestPolicy(headers_by_origin))
    opener.add_handler(CredentialRedirectPolicy(headers_by_origin))
    return opener


def protect_anthropic_client(client, base_url):
    origin = _origin(base_url)

    def check_origin(request):
        # The SDK uses x-api-key, which HTTPX does not strip like Authorization.
        # Request hooks run before every hop, including followed redirects.
        if _origin(str(request.url)) != origin:
            raise ValueError("Cross-origin credential redirect blocked")
        if request.url.scheme == "http" and (
            client._client._transport_for_url(request.url)
            is not client._client._transport
        ):
            raise ValueError(
                "Credentialed loopback HTTP requires a direct connection; configure NO_PROXY"
            )

    client._client.event_hooks["request"].append(check_origin)
    return client


def mcp_header_origins(servers):
    origins = {}
    for spec in servers.values():
        if not spec.get("url") or not isinstance(spec.get("headers"), dict):
            continue
        try:
            origin = _origin(spec["url"])
        except ValueError:
            continue  # Let the native CLI diagnose a malformed selected server.
        origins.setdefault(origin, set()).update(
            name.lower() for name in spec["headers"]
        )
    return origins
