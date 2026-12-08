# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the committed Python SDK reference."""

from __future__ import annotations

import ast
import importlib
import re
from collections import defaultdict
from enum import Enum
from inspect import (
    Parameter,
    formatannotation,
    get_annotations,
    getdoc,
    getmembers,
    getattr_static,
    isclass,
    iscoroutinefunction,
    isfunction,
    ismethod,
    signature,
)
from pathlib import Path
from urllib.parse import urlsplit

import nemo_fabric
import pytest
import yaml
from pydantic import BaseModel


ROOT = Path(__file__).resolve().parents[2]
REFERENCE_DIR = ROOT / "docs" / "reference" / "api" / "python-library-reference"
LANDING_PAGE = ROOT / "docs" / "about-nemo-fabric" / "overview.mdx"
INSTALL_PAGE = ROOT / "docs" / "getting-started" / "install.mdx"
QUICKSTART_PAGE = ROOT / "docs" / "getting-started" / "quickstart.mdx"
NAVIGATION = ROOT / "docs" / "index.yml"
MODULE_SLUGS = {
    "nemo_fabric.cancel": "/reference/api/python-library-reference/cancel",
    "nemo_fabric.client": "/reference/api/python-library-reference/client",
    "nemo_fabric.capabilities": "/reference/api/python-library-reference/capabilities",
    "nemo_fabric.check": "/reference/api/python-library-reference/check",
    "nemo_fabric.runtime": "/reference/api/python-library-reference/runtime",
    "nemo_fabric.service": "/reference/api/python-library-reference/service",
    "nemo_fabric.streaming": "/reference/api/python-library-reference/streaming",
    "nemo_fabric.openai_streaming": (
        "/reference/api/python-library-reference/openai-streaming"
    ),
    "nemo_fabric.models": "/reference/api/python-library-reference/models",
    "nemo_fabric.types": "/reference/api/python-library-reference/types",
    "nemo_fabric.errors": "/reference/api/python-library-reference/errors",
}
MEMBER_SIGNATURE = re.compile(
    r"^### <kbd>(?:method|classmethod)</kbd> `([^`]+)`\n\n"
    r"```python\n(.*?)\n```",
    flags=re.MULTILINE | re.DOTALL,
)
MODEL_FIELD_ROW = re.compile(
    r"^\| `(?P<name>[^`]+)` \| `(?P<annotation>[^`]*)` \| "
    r"(?P<required>Yes|No) \| (?P<default>—|`[^`]*`) \| "
    r"(?P<constraints>—|`[^`]*`) \| (?P<description>.*?) \|$",
    flags=re.MULTILINE,
)
TYPED_FIELD_ROW = re.compile(
    r"^\| `(?P<name>[^`]+)` \| `(?P<annotation>[^`]*)` \|$",
    flags=re.MULTILINE,
)


def _exported_classes_by_module() -> dict[str, set[str]]:
    exports: dict[str, set[str]] = defaultdict(set)
    for name in nemo_fabric.__all__:
        exported = getattr(nemo_fabric, name)
        if isclass(exported):
            exports[exported.__module__].add(name)
    return dict(exports)


def _documented_classes(page: Path) -> set[str]:
    return set(
        re.findall(
            r"^## <kbd>class</kbd> `([^`]+)`$",
            page.read_text(encoding="utf-8"),
            flags=re.MULTILINE,
        )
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


def _default_factory_text(factory: object) -> str:
    name = getattr(factory, "__name__", type(factory).__name__)
    if name == "<lambda>":
        return "<generated>"
    return f"{name}()"


def _definition_ast(source: str) -> str:
    node = ast.parse(f"{source}:\n    pass\n").body[0]

    def normalize_annotation(annotation: ast.expr) -> ast.expr:
        while isinstance(annotation, ast.Constant) and isinstance(
            annotation.value, str
        ):
            annotation = ast.parse(annotation.value, mode="eval").body
        return annotation

    arguments = node.args
    for argument in (
        *arguments.posonlyargs,
        *arguments.args,
        *arguments.kwonlyargs,
    ):
        if argument.annotation is not None:
            argument.annotation = normalize_annotation(argument.annotation)
    for argument in (arguments.vararg, arguments.kwarg):
        if argument is not None and argument.annotation is not None:
            argument.annotation = normalize_annotation(argument.annotation)
    if node.returns is not None:
        node.returns = normalize_annotation(node.returns)

    return ast.dump(node, include_attributes=False)


def _documented_method_names(exported_class: type[object]) -> list[str]:
    return [
        name
        for name, member in getmembers(exported_class)
        if (not name.startswith("_") or name == "__init__")
        and (isfunction(member) or ismethod(member))
        and getattr(member, "__module__", None) == exported_class.__module__
        and "lazydocs: ignore" not in (getdoc(member) or "")
    ]


def test_python_reference_exactly_covers_exported_sdk_classes(
    matching_sdk_reference,
) -> None:
    if matching_sdk_reference:
        return
    exports = _exported_classes_by_module()
    expected_pages = {f"{module}.md" for module in exports}
    actual_pages = {page.name for page in REFERENCE_DIR.glob("nemo_fabric.*.md")}

    assert actual_pages == expected_pages
    for module, names in exports.items():
        page = REFERENCE_DIR / f"{module}.md"
        assert _documented_classes(page) == names
        assert f'slug: "{MODULE_SLUGS[module]}"' in page.read_text(encoding="utf-8")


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


def test_generated_signatures_preserve_python_callable_semantics(
    matching_sdk_reference,
):
    if matching_sdk_reference:
        return
    signature_count = 0
    async_count = 0
    for module_name, class_names in _exported_classes_by_module().items():
        module = importlib.import_module(module_name)
        page = REFERENCE_DIR / f"{module_name}.md"

        for class_name in class_names:
            exported_class = getattr(module, class_name)
            section = _class_section(page, class_name)
            documented_members = re.findall(
                r"^### <kbd>(?:method|classmethod)</kbd> `([^`]+)`$",
                section,
                flags=re.MULTILINE,
            )
            assert documented_members == _documented_method_names(exported_class)
            rendered_signatures = list(MEMBER_SIGNATURE.finditer(section))
            assert [
                match.group(1) for match in rendered_signatures
            ] == documented_members

            for match in rendered_signatures:
                member_name, rendered = match.groups()
                member = getattr(exported_class, member_name)
                member_signature = signature(member)
                signature_count += 1
                assert "→" not in rendered

                is_async = iscoroutinefunction(member)
                async_count += is_async
                expected_prefix = "async def " if is_async else "def "
                assert rendered.startswith(expected_prefix)

                expected_signature = member_signature.replace(
                    parameters=[
                        parameter
                        for parameter in member_signature.parameters.values()
                        if parameter.name not in {"self", "cls"}
                    ]
                )
                expected_declaration = (
                    f"{expected_prefix}{member_name}{expected_signature}"
                )
                assert _definition_ast(rendered) == _definition_ast(
                    expected_declaration
                )

                has_keyword_only = any(
                    parameter.kind is Parameter.KEYWORD_ONLY
                    for parameter in member_signature.parameters.values()
                )
                has_var_positional = any(
                    parameter.kind is Parameter.VAR_POSITIONAL
                    for parameter in member_signature.parameters.values()
                )
                if has_keyword_only and not has_var_positional:
                    assert re.search(r"(?:\(\*,|, \*,|\n    \*,)", rendered)

    assert signature_count > 0
    assert async_count > 0


def test_generated_reference_documents_pydantic_field_contracts():
    for export_name in nemo_fabric.__all__:
        exported = getattr(nemo_fabric, export_name)
        if not isclass(exported) or not issubclass(exported, BaseModel):
            continue
        if not exported.model_fields:
            continue

        page = REFERENCE_DIR / f"{exported.__module__}.md"
        section = _class_section(page, export_name)
        rows = {
            match.group("name"): match.groupdict()
            for match in MODEL_FIELD_ROW.finditer(section)
        }
        assert set(rows) == set(exported.model_fields)
        annotations = get_annotations(exported, eval_str=False)

        for field_name, field in exported.model_fields.items():
            row = rows[field_name]
            assert row["annotation"] == _annotation_text(
                annotations.get(field_name, field.annotation)
            )
            assert row["required"] == ("Yes" if field.is_required() else "No")
            if field.is_required():
                assert row["default"] == "—"
            elif field.default_factory is not None:
                assert row["default"] == (
                    f"`{_default_factory_text(field.default_factory)}`"
                )
            else:
                assert row["default"] == f"`{field.default!r}`"
            if field.metadata:
                constraints = ", ".join(repr(item) for item in field.metadata)
                assert row["constraints"] == f"`{constraints}`"
            else:
                assert row["constraints"] == "—"
            expected_description = " ".join((field.description or "—").split()).replace(
                "|", r"\|"
            )
            assert row["description"] == expected_description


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


def test_generated_reference_documents_error_bases_and_enum_values():
    for export_name in nemo_fabric.__all__:
        exported = getattr(nemo_fabric, export_name)
        if not isclass(exported):
            continue

        page = REFERENCE_DIR / f"{exported.__module__}.md"
        section = _class_section(page, export_name)
        if exported.__module__ == "nemo_fabric.errors":
            for base in exported.__bases__:
                assert f"`{base.__name__}`" in section
        if issubclass(exported, Enum):
            for member in exported:
                assert f"| `{member.name}` | `{member.value}` |" in section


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


@pytest.fixture(scope="module")
def matching_sdk_reference():
    # Keep the regular suite on this branch's SDK. Validate future references
    # in one required child process against the verified implementation source.
    import importlib.util
    import os
    import subprocess
    import sys

    spec = importlib.util.spec_from_file_location(
        "python_api_source", ROOT / "scripts/docs/python_api_source.py"
    )
    resolver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(resolver)
    selected = resolver.sdk_source(ROOT).resolve()
    imported = Path(nemo_fabric.__file__).resolve().parent.parent
    if selected == imported:
        return False
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(Path(__file__).resolve()),
            "-q",
            "-p",
            "no:cacheprovider",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(selected)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return True
