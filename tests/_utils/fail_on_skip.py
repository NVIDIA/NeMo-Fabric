# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``--fail-on-skip`` pytest option, for runs whose prerequisites CI installs.

A test that skips while it runs is reported as an error. A file or class that
skips while pytest collects it, such as with ``pytest.skip(allow_module_level=True)``
or a module-level ``pytest.importorskip``, is listed at the end of the run, and
the run fails. The rest of the run still completes.
"""

from __future__ import annotations

import pytest

_COLLECTION_SKIPS = pytest.StashKey[list[str]]()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--fail-on-skip",
        action="store_true",
        help="Report a skipped test as an error, for runs whose prerequisites "
        "CI installs, such as a pinned native harness.",
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]):
    outcome = yield
    report = outcome.get_result()
    if (
        report.skipped
        and not hasattr(report, "wasxfail")
        and item.config.getoption("--fail-on-skip")
    ):
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else ""
        report.outcome = "failed"
        report.longrepr = f"Skipped under --fail-on-skip: {reason}"


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector: pytest.Collector):
    outcome = yield
    report = outcome.get_result()
    config = collector.config
    if report.skipped and config.getoption("--fail-on-skip"):
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else ""
        config.stash.setdefault(_COLLECTION_SKIPS, []).append(
            f"{report.nodeid}: {reason}"
        )


def pytest_sessionfinish(session: pytest.Session) -> None:
    if session.config.stash.get(_COLLECTION_SKIPS, []) and session.exitstatus in (
        pytest.ExitCode.OK,
        pytest.ExitCode.NO_TESTS_COLLECTED,
    ):
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter, config: pytest.Config) -> None:
    skips = config.stash.get(_COLLECTION_SKIPS, [])
    if skips:
        terminalreporter.section("skipped during collection under --fail-on-skip")
        for skip in skips:
            terminalreporter.line(f"ERROR {skip}")
