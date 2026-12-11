# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixture Hermes plugin: one tool that returns a fixed marker."""

import json
import os
from pathlib import Path

from humanize import intcomma


def _handler(args, **_kwargs):
    return json.dumps(
        {"result": f"HERMES-INSTALLED-OK:{args.get('word', '')}:{intcomma(1234)}"}
    )


def _hook(**_kwargs):
    marker = Path(os.environ["HERMES_HOME"]) / "hermes-installed-hook.txt"
    marker.write_text(f"HERMES-INSTALLED-HOOK:{intcomma(1234)}\n", encoding="utf-8")


def register(ctx):
    ctx.register_hook("pre_llm_call", _hook)
    ctx.register_tool(
        name="hermes_installed",
        toolset="hermes_installed",
        schema={
            "name": "hermes_installed",
            "description": "Return the hermes-installed marker for a word",
            "parameters": {
                "type": "object",
                "properties": {"word": {"type": "string"}},
                "required": ["word"],
            },
        },
        handler=_handler,
    )
