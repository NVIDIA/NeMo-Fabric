# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


@pytest.fixture(name="wait_for_turn_start")
def wait_for_turn_start_fixture():
    """Surface setup failure and cancel unfinished work if a test turn cannot start."""
    import asyncio

    async def wait(started, task):
        signal = asyncio.create_task(started.wait())
        try:
            done, _ = await asyncio.wait(
                {signal, task}, timeout=2, return_when=asyncio.FIRST_COMPLETED
            )
            if task in done:
                await task
            if signal not in done and not started.is_set():
                raise TimeoutError("test invocation did not start")
        except BaseException:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise
        finally:
            signal.cancel()
            await asyncio.gather(signal, return_exceptions=True)

    return wait
