# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Observe steering in the pinned Hermes transcript without changing delivery."""

from dataclasses import dataclass
from typing import Any


@dataclass
class ContextObservation:
    """Only native correction rows created after admission can confirm delivery."""

    previous_uids: frozenset[str] | None
    ambiguous: bool = False
    applied: bool = False

    @classmethod
    def capture(cls, messages: Any) -> "ContextObservation":
        if not isinstance(messages, list):
            return cls(None)
        uids = set()
        for row in tuple(messages):
            if not isinstance(row, dict) or row.get("role") != "user":
                continue
            metadata = row.get("display_metadata")
            # Pinned Hermes deliberately leaves compaction scaffolding unstamped.
            if row.get("_compressed_summary") or (
                isinstance(metadata, dict)
                and metadata.get("compaction_inflight_task_restatement")
            ):
                continue
            uid = row.get("message_uid")
            if not isinstance(uid, str) or not uid:
                # An older row could receive its first UID after this snapshot.
                return cls(None)
            uids.add(uid)
        return cls(frozenset(uids))

    def observe(self, messages: Any, message: str) -> bool:
        if self.applied:
            return True
        previous_uids = self.previous_uids
        if self.ambiguous or previous_uids is None or not isinstance(messages, list):
            return False
        for row in tuple(messages):
            if not isinstance(row, dict) or row.get("role") != "user":
                continue
            uid, content = row.get("message_uid"), row.get("content")
            if (
                not isinstance(uid, str)
                or not uid
                or uid in previous_uids
                or not isinstance(content, str)
            ):
                continue
            if row.get("display_kind") == "steer":
                header, separator, body = content.partition("\n")
                suffix = "\n[/OUT-OF-BAND USER MESSAGE]"
                if (
                    not separator
                    or not header.startswith("[OUT-OF-BAND USER MESSAGE")
                    or not header.endswith("]")
                    or not body.endswith(suffix)
                ):
                    continue
                # Hermes joins tool-time corrections with newlines. Ambiguous
                # overlapping submissions are excluded by the owning runtime.
                body = body[: -len(suffix)]
                matches = ("\n" + message + "\n") in ("\n" + body + "\n")
            else:
                api_content = row.get("api_content")
                if not isinstance(api_content, str) or not api_content.startswith(
                    "[Context from the interrupted assistant response]\n"
                ):
                    continue
                separator = "\n\n[Additional user correction]\n"
                matches = (separator + message + separator) in (
                    separator + content + separator
                )
            if matches:
                self.applied = True
                return True
        return False
