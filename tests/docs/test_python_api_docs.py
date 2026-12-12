# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the committed Python SDK reference."""

from __future__ import annotations

import re
from inspect import (
    formatannotation,
    get_annotations,
    getdoc,
    getmembers,
    getattr_static,
    isclass,
    isfunction,
    ismethod,
)
from pathlib import Path
from urllib.parse import urlsplit

import nemo_fabric
import yaml
from pydantic import BaseModel


ROOT = Path(__file__).resolve().parents[2]
REFERENCE_DIR = ROOT / "docs" / "reference" / "api" / "python-library-reference"
LANDING_PAGE = ROOT / "docs" / "about-nemo-fabric" / "overview.mdx"
INSTALL_PAGE = ROOT / "docs" / "getting-started" / "install.mdx"
QUICKSTART_PAGE = ROOT / "docs" / "getting-started" / "quickstart.mdx"
NAVIGATION = ROOT / "docs" / "index.yml"
TYPED_FIELD_ROW = re.compile(
    r"^\| `(?P<name>[^`]+)` \| `(?P<annotation>[^`]*)` \|$",
    flags=re.MULTILINE,
)


def _class_section(page: Path, class_name: str) -> str:
    marker = f"## <kbd>class</kbd> `{class_name}`"
    section = page.read_text(encoding="utf-8").split(marker, maxsplit=1)[1]
    return section.split("\n## <kbd>class</kbd>", maxsplit=1)[0]


def _annotation_text(annotation: object) -> str:
    if isinstance(annotation, str):
        if (
            len(annotation) >= 2
            and annotation[0] == annotation[-1]
            and annotation[0] in {'"', "'"}
        ):
            annotation = annotation[1:-1]
        return annotation.replace("|", r"\|")
    return formatannotation(annotation).replace("|", r"\|")


def test_exported_sdk_classes_and_public_members_have_docstrings() -> None:
    for export_name in nemo_fabric.__all__:
        exported = getattr(nemo_fabric, export_name)
        assert getdoc(exported), export_name
        if not isclass(exported):
            continue

        for member_name, member in getmembers(exported):
            if member_name.startswith("_"):
                continue
            raw_member = getattr_static(exported, member_name)
            if not (
                isfunction(member)
                or ismethod(member)
                or isinstance(raw_member, property)
            ):
                continue
            if issubclass(exported, BaseModel) and hasattr(BaseModel, member_name):
                continue
            assert getdoc(member), f"{export_name}.{member_name}"


def test_generated_reference_uses_valid_heading_order() -> None:
    for page in REFERENCE_DIR.glob("*.md"):
        text = page.read_text(encoding="utf-8")
        assert "#### <kbd>property</kbd>" not in text, page


def test_generated_reference_documents_typed_mapping_fields():
    for export_name in nemo_fabric.__all__:
        exported = getattr(nemo_fabric, export_name)
        if not isclass(exported) or exported.__module__ != "nemo_fabric.types":
            continue

        annotations = get_annotations(exported, eval_str=False)
        page = REFERENCE_DIR / f"{exported.__module__}.md"
        section = _class_section(page, export_name)
        rows = {
            match.group("name"): match.group("annotation")
            for match in TYPED_FIELD_ROW.finditer(section)
        }
        assert set(rows) == set(annotations)
        for field_name, annotation in annotations.items():
            assert rows[field_name] == _annotation_text(annotation)
        assert "from_mapping(mapping: Mapping[str, Any]) -> Self" in section


def test_generated_reference_uses_markdown_spdx_comments():
    for page in REFERENCE_DIR.glob("*.md"):
        text = page.read_text(encoding="utf-8")
        assert "<!-- SPDX-FileCopyrightText:" in text, page
        assert "SPDX-License-Identifier: Apache-2.0 -->" in text, page
        assert "{/* SPDX-FileCopyrightText:" not in text, page


def test_generated_reference_uses_full_relay_name_once_per_page():
    for page in REFERENCE_DIR.glob("*.md"):
        text = page.read_text(encoding="utf-8")
        if "NeMo Relay" in text:
            assert text.count("NVIDIA NeMo Relay") == 1, page


def test_streaming_reference_hides_constructor_and_preserves_async_methods():
    reference = (REFERENCE_DIR / "nemo_fabric.streaming.md").read_text(encoding="utf-8")

    assert "### <kbd>method</kbd> `__init__`" not in reference
    assert "async def aclose()" in reference
    assert "async def result()" in reference


def test_generated_module_and_class_headings_have_blank_lines():
    heading = re.compile(
        r"^#{1,2} <kbd>(?:module|class)</kbd> `[^`]+`\n",
        flags=re.MULTILINE,
    )
    for page in REFERENCE_DIR.glob("*.md"):
        text = page.read_text(encoding="utf-8")
        for match in heading.finditer(text):
            assert text.startswith("\n", match.end()), (page, match.group())


def test_landing_page_routes_new_users_through_the_product():
    landing = LANDING_PAGE.read_text(encoding="utf-8")
    quickstart = QUICKSTART_PAGE.read_text(encoding="utf-8")
    navigation = yaml.safe_load(NAVIGATION.read_text(encoding="utf-8"))

    # These reader destinations survive each stage of the navigation reorganization.
    pending = list(navigation["navigation"])
    pages = set()
    while pending:
        item = pending.pop()
        pending.extend(item.get("contents", []))
        if "path" in item:
            pages.add((NAVIGATION.parent / item["path"]).resolve())

    for destination in (
        LANDING_PAGE,
        INSTALL_PAGE,
        QUICKSTART_PAGE,
        ROOT / "docs" / "sdk" / "python.mdx",
    ):
        assert destination.resolve() in pages

    for anchor, heading in (
        ("what-you-can-do-with-nemo-fabric", "What You Can Do with NeMo Fabric"),
        ("how-nemo-fabric-works", "How NeMo Fabric Works"),
    ):
        assert re.search(
            rf'<h2\b[^>]*\bid="{anchor}"[^>]*>\s*{re.escape(heading)}\s*</h2>',
            landing,
        )
    assert "## Skip Ahead" in landing

    for destination in (
        "../adapter-contract/tutorials/adapter-descriptor.md",
        "../integrations/consumer/overview.mdx",
    ):
        assert destination in landing

    assert '<Card title="Notebook Quickstart"' in landing
    # Card links must lead to real, published pages rather than source-only files.
    for href in re.findall(r'<Card\b[^>]*?href="([^"]+)"', landing):
        target = urlsplit(href)
        if target.scheme or target.netloc or not target.path:
            continue
        destination = (LANDING_PAGE.parent / target.path).resolve()
        assert destination.is_file(), href
        assert destination in pages, href

    assert "```python" in quickstart
