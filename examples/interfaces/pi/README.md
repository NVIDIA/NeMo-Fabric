<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NVIDIA NeMo Fabric Pi Interface Examples

Experimental: Pi's terminal TUI as a native interface of a NeMo Fabric runtime, with its conversations kept across runtimes by `runtime.keep_state`. See the [Pi terminal TUI guide](../../../docs/integrations/harness/pi/pi-tui.mdx) for the interface itself.

## Set Up

Run commands from the NeMo Fabric repository root. Terminal execution requires a POSIX host with `/proc` or `ps`, and Node.js 22.19.0 or newer; refer to [Pi terminal installation](../../../docs/integrations/harness/pi/pi-tui.mdx#installation). Build the Python SDK, then the adapter contract, the shared adapter package, and the Pi adapter:

```bash
just build-python
just install-typescript-pi
npm run build --prefix adapter-contract/typescript
npm run build --prefix adapters/typescript --workspace nemo-fabric-adapters-common
npm run build --prefix adapters/typescript --workspace nemo-fabric-adapters-pi
```

Set the model and the variable that holds its key:

```bash
export MODEL_NAME="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
export MODEL_BASE_URL="https://integrate.api.nvidia.com/v1"
export MODEL_API_KEY="YOUR_MODEL_API_KEY"
```

The default provider is `nvidia`. For another model, pass these options to the script:

- `--provider` selects another provider.
- `--api openai-completions`, or another Pi wire protocol, declares a gateway-served model that Pi doesn't ship. The script declares it as a text model with `--context-window` (default 32768).

## Continue a Terminal Conversation in a New Runtime

`pi_tui.py` starts a terminal TUI runtime (`sdk.enabled: false` and `interfaces.terminal`) with `runtime.keep_state`, prints the launcher command, and stops the runtime when you press Enter:

```bash
.venv/bin/python -m examples.interfaces.pi.pi_tui
```

1. In a second terminal, run the printed launcher and talk to Pi. Ask it to remember something.
2. Press Enter in the first terminal. The runtime stops, and the open terminal UI closes with it.
3. Run the script again with the same `--output-dir` (the default is `outputs/interfaces/pi-kept-state`). A new runtime starts with a new runtime ID.
4. Run the new launcher with `--continue`, or type `/resume` in Pi. The earlier conversation is there.

Every runtime of the agent uses the same Pi directory, `<artifacts>/.fabric/state/nvidia.fabric.pi/pi-tui-example`:

| Path | Kept across runtimes |
| --- | --- |
| `pi-sessions/` | Yes. Terminal conversations. |
| `pi-agent/auth.json` | Yes. Logins that Pi saved itself, for example after `/login`, except a login for the configured provider, which each start removes so the runtime's key applies. |
| `pi-agent/settings.json`, `models.json`, `mcp.json`, `SYSTEM.md` | No. Rewritten from `FabricConfig` at each start; changes made in Pi's `/settings` don't survive. |
| `interfaces/` | No. The launcher, `tui.json` and `tui.clients` belong to the running runtime. When a runtime ended without stop, the next start removes them and closes that runtime's terminal UIs. |

## Run It Without a Person

`--demo` starts a runtime, has its terminal UI answer one prompt in print mode, stops the runtime, starts a second one, and continues the conversation from the second runtime's terminal UI:

```bash
.venv/bin/python -m examples.interfaces.pi.pi_tui --demo --output-dir "outputs/interfaces/pi-demo-$(date +%s)"
```

The second runtime should recall the word from the first runtime. The demo prints the response; inspect it to confirm recall. Add `--no-keep-state` for contrast: each runtime then has its own Pi directory, and `--continue` finds nothing to continue.
