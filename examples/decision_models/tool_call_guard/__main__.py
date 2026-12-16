# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a decision-model tool-call guard through Fabric's Pi harness."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from nemo_fabric import (
    DiscoveryConfig,
    EnvironmentConfig,
    Fabric,
    FabricConfig,
    HarnessConfig,
    MetadataConfig,
    ModelConfig,
    RuntimeConfig,
    ToolsConfig,
)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="Read README.md and summarize its purpose. Do not call other tools.",
    )
    parser.add_argument(
        "--model", default="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
    )
    parser.add_argument("--base-url", default="https://integrate.api.nvidia.com/v1")
    args = parser.parse_args()
    for name in ("NVIDIA_API_KEY", "SYSTEMONE_API_KEY"):
        if not os.environ.get(name):
            parser.error(f"{name} must be set")
    root = Path(__file__).resolve().parents[3]
    workspace = Path(__file__).resolve().parent
    config = FabricConfig(
        metadata=MetadataConfig(name="decision-model-tool-call-guard"),
        discovery=DiscoveryConfig(
            local_paths=[root / "adapters/typescript/pi/pi.fabric-adapter.json"]
        ),
        harness=HarnessConfig(
            adapter_id="nvidia.fabric.pi",
            resolution="preinstalled",
            settings={"extensions": ["decision-guard.ts"]},
        ),
        models={
            "default": ModelConfig(
                provider="nvidia",
                model=args.model,
                base_url=args.base_url,
                api_key_env="NVIDIA_API_KEY",
            )
        },
        tools=ToolsConfig(enabled=["read", "write"]),
        runtime=RuntimeConfig(timeout_seconds=120),
        environment=EnvironmentConfig(
            provider="local",
            workspace=workspace,
            env_names=[
                name
                for name in (
                    "NVIDIA_API_KEY",
                    "SYSTEMONE_API_KEY",
                    "SYSTEMONE_BASE_URL",
                    "SYSTEMONE_MODEL",
                )
                if name in os.environ
            ],
        ),
    )
    async with await Fabric().start_runtime(config, base_dir=root) as runtime:
        result = await runtime.invoke(input=args.input)
        print(json.dumps(result.to_mapping(), indent=2))


if __name__ == "__main__":
    asyncio.run(main())
