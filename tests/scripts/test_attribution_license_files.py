# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""License files the Python attribution generator collects from locked artifacts."""

from __future__ import annotations

import io
import sys
import tarfile
from pathlib import Path

LICENSING_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "licensing"
sys.path.insert(0, str(LICENSING_SCRIPTS))

import attributions_lockfile_md  # noqa: E402

DUAL_LICENSE = (
    "This software is made available under the terms of *either* of the licenses\n"
    "found in LICENSE.APACHE or LICENSE.BSD. Contributions to cryptography are made\n"
    "under the terms of *both* these licenses.\n"
)
APACHE = "Apache License\nVersion 2.0, January 2004\n" + "terms " * 40
BSD = "Copyright (c) Individual contributors.\nAll rights reserved.\n" + "terms " * 40


def sdist(files: dict[str, str], license_files: list[str]) -> bytes:
    metadata = "Metadata-Version: 2.4\nName: example\nVersion: 1.0\n"
    metadata += "License-Expression: Apache-2.0 OR BSD-3-Clause\n"
    metadata += "".join(f"License-File: {name}\n" for name in license_files)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, text in {"PKG-INFO": metadata, **files}.items():
            data = text.encode()
            info = tarfile.TarInfo(f"example-1.0/{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_dual_license_pointer_includes_the_named_license_files():
    files = {
        "LICENSE": DUAL_LICENSE,
        "LICENSE.APACHE": APACHE,
        "LICENSE.BSD": BSD,
    }

    _, texts = attributions_lockfile_md._sdist_metadata_from_bytes(
        sdist(files, list(files)), package_name="example"
    )

    assert [path for path, _ in texts] == ["LICENSE", "LICENSE.APACHE", "LICENSE.BSD"]
    assert texts[1][1].startswith("Apache License")
    assert texts[2][1].startswith("Copyright (c) Individual contributors.")


def test_unreferenced_license_files_are_not_added():
    files = {
        "LICENSE": APACHE,
        "vendor/LICENSE": BSD,
        "LICENSE.extra": BSD,
    }

    _, texts = attributions_lockfile_md._sdist_metadata_from_bytes(
        sdist(files, list(files)), package_name="example"
    )

    assert [path for path, _ in texts] == ["LICENSE"]
