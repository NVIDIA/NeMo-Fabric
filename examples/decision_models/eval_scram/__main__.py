# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Apply consumer-owned Eval SCRAM to an existing Harbor job configuration."""

import argparse
import asyncio
import json
from pathlib import Path

from harbor.job import Job
from harbor.models.job.config import JobConfig
from nemo_fabric.integrations.harbor import (
    EvalScram,
    EvalScramError,
    configure_eval_scram,
)


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-config", type=Path, required=True)
    parser.add_argument("--shutdown-timeout", type=float, default=30)
    args = parser.parse_args()
    config = configure_eval_scram(
        JobConfig.model_validate_json(args.job_config.read_text())
    )
    job = await Job.create(config)
    controller = EvalScram(shutdown_timeout_seconds=args.shutdown_timeout)
    try:
        await controller.run_job(job)
    except EvalScramError as error:
        print(error.eval_error.model_dump_json(indent=2), flush=True)
        if error.eval_error.job_shutdown_status == "pending":
            # Keep ownership of cleanup when the first bounded wait expires.
            while not await controller.wait_for_shutdown():
                pass
        return 2
    print(json.dumps({"status": "completed", "job_dir": str(job.job_dir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
