# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Open Pi's terminal TUI from a runtime that keeps its state across runtimes.

With ``runtime.keep_state``, every runtime of the agent uses one Pi directory, the
agent's state folder, so Pi's terminal conversations outlive the runtime. Run this
script, talk to Pi in its terminal UI, stop the runtime, and run the script again
with the same ``--output-dir``: ``/resume`` in the new runtime's terminal UI lists
the earlier conversations, and ``--continue`` reopens the latest one.

``--demo`` shows the same thing without a person: it starts a runtime, has its
terminal UI answer one prompt in print mode, stops it, starts a second runtime,
and continues that conversation from the second runtime's terminal UI.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import shlex
import subprocess
from pathlib import Path

from nemo_fabric import Fabric, FabricConfig

AGENT = "pi-tui-example"
DESCRIPTOR = (
    Path(__file__).resolve().parents[3]
    / "adapters/typescript/pi/pi.fabric-adapter.json"
)


def build_config(args: argparse.Namespace, output: Path) -> FabricConfig:
    """A Pi agent with its terminal interface and kept state under ``output``."""
    workspace = output / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    model: dict[str, object] = {
        "provider": args.provider,
        "model": args.model,
        "api_key_env": args.api_key_env,
    }
    if args.base_url:
        model["base_url"] = args.base_url
    if args.api:
        # A gateway-served model Pi doesn't ship needs a complete definition.
        model.update(
            api=args.api,
            context_window=args.context_window,
            max_tokens=4096,
            input=["text"],
            cost={"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        )
    return FabricConfig.from_mapping(
        {
            "metadata": {"name": AGENT},
            "discovery": {"local_paths": [str(DESCRIPTOR)]},
            "harness": {
                "adapter_id": "nvidia.fabric.pi",
                "settings": {
                    "sdk": {"enabled": args.sdk},
                    "interfaces": {"terminal": {}},
                },
            },
            "models": {"default": model},
            "tools": {"enabled": ["read", "ls"]},
            "runtime": {"keep_state": not args.no_keep_state},
            "environment": {
                "provider": "local",
                "workspace": str(workspace),
                "artifacts": str(output / "artifacts"),
            },
        }
    )


def pi_directory(output: Path, runtime_id: str, keep_state: bool) -> Path:
    """Where the adapter keeps Pi's files: the agent's state folder, or the runtime's own folder."""
    artifacts = output / "artifacts" / ".fabric"
    if keep_state:
        return artifacts / "state" / "nvidia.fabric.pi" / AGENT
    return artifacts / "pi" / "runtimes" / runtime_id


async def interactive(args: argparse.Namespace, output: Path) -> None:
    """Own one runtime until Enter while a person uses its terminal UI."""
    config = build_config(args, output)
    async with await Fabric().start_runtime(config, base_dir=Path.cwd()) as runtime:
        launcher = (
            pi_directory(output, runtime.runtime_id, not args.no_keep_state)
            / "interfaces/terminal"
        )
        print(f"Runtime {runtime.runtime_id} is ready.", flush=True)
        print(
            # The launcher fetches the runtime's model key itself; nothing needs exporting.
            f"In a second terminal, run:\n  {shlex.quote(str(launcher))}",
            flush=True,
        )
        print(
            "Add --continue to reopen the latest conversation, or type /resume in Pi to pick one.",
            flush=True,
        )
        await asyncio.to_thread(
            input,
            "Press Enter here to stop the runtime (open terminal UIs close with it).\n",
        )
        await runtime.stop()
    print(
        f"Stopped. Run this again with --output-dir {shlex.quote(str(output))} to continue.",
        flush=True,
    )


def run_terminal(launcher: Path, *pi_args: str) -> str:
    """Run the runtime's terminal UI once in print mode, as a person's shell would."""
    result = subprocess.run(
        [str(launcher), *pi_args],
        # Pi's print mode reads a piped stdin as more input; give it none.
        stdin=subprocess.DEVNULL,
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )
    return result.stdout.strip()


async def demo(args: argparse.Namespace, output: Path) -> None:
    """Two runtimes in a row: the second's terminal UI continues the first's conversation."""
    keep_state = not args.no_keep_state
    fabric = Fabric()
    config = build_config(args, output)
    async with await fabric.start_runtime(config, base_dir=Path.cwd()) as first:
        launcher = (
            pi_directory(output, first.runtime_id, keep_state) / "interfaces/terminal"
        )
        print(
            f"[{first.runtime_id}] > Remember the word heron. Reply with OK.",
            flush=True,
        )
        print(
            f"[{first.runtime_id}] {run_terminal(launcher, '--print', 'Remember the word heron. Reply with OK.')}",
            flush=True,
        )
        await first.stop()
    async with await fabric.start_runtime(config, base_dir=Path.cwd()) as second:
        launcher = (
            pi_directory(output, second.runtime_id, keep_state) / "interfaces/terminal"
        )
        question = "Which word did I ask you to remember? Reply with the word only."
        print(f"[{second.runtime_id}] > --continue {question}", flush=True)
        answer = run_terminal(launcher, "--continue", "--print", question)
        print(f"[{second.runtime_id}] {answer}", flush=True)
        await second.stop()
    sessions = (
        sorted((pi_directory(output, "", True) / "pi-sessions").glob("*.jsonl"))
        if keep_state
        else []
    )
    print(
        f"Kept conversations: {len(sessions)} in {pi_directory(output, '', True) / 'pi-sessions'}"
        if keep_state
        else "Without keep_state, the second runtime started with no conversations.",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--provider", default=os.environ.get("MODEL_PROVIDER", "nvidia")
    )
    parser.add_argument("--model", default=os.environ.get("MODEL_NAME"))
    parser.add_argument("--base-url", default=os.environ.get("MODEL_BASE_URL"))
    parser.add_argument("--api-key-env", default="MODEL_API_KEY")
    parser.add_argument(
        "--api",
        help="For a gateway-served model Pi doesn't ship: its wire protocol, such as openai-completions",
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=32768,
        help="With --api: the model's context window",
    )
    parser.add_argument(
        "--sdk", action="store_true", help="Also start the embedded SDK session"
    )
    parser.add_argument(
        "--no-keep-state",
        action="store_true",
        help="Give each runtime its own Pi directory, for contrast",
    )
    parser.add_argument(
        "--demo", action="store_true", help="Run two runtimes in a row without a person"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/interfaces/pi-kept-state"),
        help="Workspace and artifacts; reuse it to continue in a later runtime",
    )
    args = parser.parse_args()
    if not args.model or not os.environ.get(args.api_key_env):
        parser.error(
            "set --model (or MODEL_NAME) and the credential environment variable named by --api-key-env"
        )
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        asyncio.run(demo(args, output) if args.demo else interactive(args, output))
    except (KeyboardInterrupt, EOFError):
        pass


if __name__ == "__main__":
    main()
