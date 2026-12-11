# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Only new native user corrections provide application evidence."""

import pytest
from nemo_fabric_adapters.hermes.steering import ContextObservation


@pytest.fixture(name="old_correction")
def old_correction_fixture():
    return {
        "role": "user",
        "content": "Tuesday",
        "api_content": "[Context from the interrupted assistant response]\nTuesday",
        "message_uid": "old-guidance",
    }


@pytest.mark.parametrize("combined", [False, True])
def test_context_observation_requires_a_new_correction(old_correction, combined):
    messages = [old_correction]
    observation = ContextObservation.capture(messages)
    assert not observation.observe(messages, "Tuesday")
    content = (
        "Tuesday\n\n[Additional user correction]\nWednesday" if combined else "Tuesday"
    )
    messages.append(
        {**old_correction, "content": content, "message_uid": "new-guidance"}
    )
    selected = "Wednesday" if combined else "Tuesday"
    assert observation.observe(messages, selected)
    # Confirmation survives compression after the matching message was observed.
    assert observation.observe([], selected)


@pytest.mark.parametrize("role", ["assistant", "tool", "user"])
def test_regular_messages_do_not_confirm_steering(role):
    observation = ContextObservation.capture([])
    assert not observation.observe(
        [{"role": role, "content": "Tuesday", "message_uid": "new-message"}], "Tuesday"
    )


@pytest.mark.parametrize("message", ["Tuesday", "Wednesday", "Tuesday\nat noon"])
def test_native_tool_correction_can_contain_combined_guidance(message):
    observation = ContextObservation.capture([])
    messages = [
        {
            "role": "user",
            "display_kind": "steer",
            "message_uid": "tool-guidance",
            "content": "[OUT-OF-BAND USER MESSAGE — native user guidance]\n"
            + message
            + "\nFriday\n[/OUT-OF-BAND USER MESSAGE]",
        }
    ]
    assert observation.observe(messages, message)


def test_similar_or_rewritten_history_does_not_confirm(old_correction):
    observation = ContextObservation.capture([old_correction])
    assert not observation.observe(
        [{**old_correction, "content": "Wednesday"}], "Wednesday"
    )
    assert not observation.observe(
        [
            {
                **old_correction,
                "content": "Tuesday evening",
                "message_uid": "new-guidance",
            }
        ],
        "Tuesday",
    )


@pytest.mark.parametrize("messages", [None, [{"role": "user", "content": "Tuesday"}]])
def test_missing_native_message_identity_cannot_confirm(messages, old_correction):
    observation = ContextObservation.capture(messages)
    assert not observation.observe([old_correction], "Tuesday")


def test_redirect_text_can_contain_the_native_batch_separator(old_correction):
    message = "Tuesday\n\n[Additional user correction]\nWednesday"
    observation = ContextObservation.capture([])
    assert observation.observe([{**old_correction, "content": message}], message)


@pytest.mark.parametrize(
    "metadata",
    [
        {"_compressed_summary": True},
        {"display_metadata": {"compaction_inflight_task_restatement": True}},
    ],
)
def test_native_compaction_rows_do_not_disable_confirmation(old_correction, metadata):
    observation = ContextObservation.capture(
        [{"role": "user", "content": "compaction", **metadata}]
    )
    assert observation.observe([old_correction], "Tuesday")


def test_literal_batch_separator_matches_complete_correction(old_correction):
    message = "Use JSON\n\n[Additional user correction]\nKeep the keys"
    observation = ContextObservation.capture([])
    row = {
        **old_correction,
        "content": message + "\n\n[Additional user correction]\nSort by date",
    }
    assert observation.observe([row], message)
