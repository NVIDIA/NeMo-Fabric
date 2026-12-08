# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from nemo_fabric_adapter_contract import models as contract
from nemo_fabric_adapters.common.lifecycle import LifecycleError
from nemo_fabric_adapters.freehand.configuration import harness_settings


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"bash_timeout_s": 1},
        {"tool_output_max_chars": 100},
        {"request_max_retries": 0},
        {"retry_budget_s": 0.5},
        {"retry_budget_s": None},
        {"retry_budget_s": 100000},
        {"stream_max_retries": 0},
        {"stream_idle_timeout_ms": 900000},
        {"unbounded_connection_retries": True},
        {"unbounded_connection_retries": False},
    ],
)
def test_supported_settings(settings):
    config = contract.AgentConfig(
        harness=contract.AgentHarnessConfig(settings=settings)
    )
    assert harness_settings(config) == settings


@pytest.mark.parametrize(
    "settings",
    [
        {"bash_timeout_s": 0},
        {"bash_timeout_s": True},
        {"tool_output_max_chars": 1000001},
        {"request_max_retries": 101},
        {"request_max_retries": 1.5},
        {"retry_budget_s": -1},
        {"unknown": True},
        {"unbounded_connection_retries": 1},
        {"stream_idle_timeout_ms": 0},
        {"stream_max_retries": 101},
    ],
)
def test_unsupported_settings(settings):
    config = contract.AgentConfig(
        harness=contract.AgentHarnessConfig(settings=settings)
    )
    with pytest.raises(LifecycleError):
        harness_settings(config)


@pytest.mark.parametrize(
    "options,allowed",
    [
        ({}, True),
        ({"enabled": ["bash"]}, True),
        ({"enabled": []}, False),
        ({"blocked": ["bash"]}, False),
    ],
)
def test_native_tool_policy(options, allowed):
    from nemo_fabric_adapters.freehand.configuration import bash_enabled

    config = contract.AgentConfig(tools=contract.AgentToolsConfig(**options))
    assert bash_enabled(config) is allowed


def test_unknown_tool_is_rejected():
    from nemo_fabric_adapters.freehand.configuration import bash_enabled

    config = contract.AgentConfig(tools=contract.AgentToolsConfig(enabled=["read"]))
    with pytest.raises(LifecycleError, match="only the bash"):
        bash_enabled(config)
