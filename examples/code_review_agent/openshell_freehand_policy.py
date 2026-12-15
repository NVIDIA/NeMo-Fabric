# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the example's OpenShell policy for an explicit unauthenticated endpoint."""

import argparse
import ipaddress
import json
from pathlib import Path
from urllib.parse import urlsplit


def model_policy(base_url):
    url = urlsplit(base_url)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username
        or url.password
    ):
        raise ValueError("Supply an HTTP(S) model URL without embedded credentials")
    endpoint = {
        "host": url.hostname,
        "port": url.port or (443 if url.scheme == "https" else 80),
        "protocol": "rest",
        "access": "read-write",
        "enforcement": "enforce",
    }
    try:
        address = ipaddress.ip_address(url.hostname)
    except ValueError:
        pass
    else:
        endpoint["allowed_ips"] = [str(address)]
    return {
        "version": 1,
        "filesystem_policy": {
            "include_workdir": False,
            "read_only": [
                "/usr",
                "/bin",
                "/sbin",
                "/lib",
                "/lib64",
                "/etc",
                "/opt",
                "/proc",
                "/dev/urandom",
            ],
            "read_write": ["/sandbox", "/tmp", "/dev/null", "/home/sandbox"],
        },
        "landlock": {"compatibility": "best_effort"},
        "process": {"run_as_user": "1000", "run_as_group": "1000"},
        "network_policies": {
            "model": {
                "name": "configured-model",
                "endpoints": [endpoint],
                # OpenShell also matches ancestors. Shell descendants of the
                # harness can still use this endpoint outside native accounting.
                "binaries": [
                    {"path": "/usr/local/bin/python3.13"},
                    {"path": "/usr/local/bin/python3.14"},
                    {"path": "/opt/fabric/bin/python"},
                ],
            }
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(model_policy(args.base_url), indent=2) + "\n")


if __name__ == "__main__":
    main()
