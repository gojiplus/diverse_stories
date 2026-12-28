#!/usr/bin/env python3
"""Concurrent requests in input order."""

from experiment_common import run_cli, run_trial


async def adapt_story_async(
    story_path, old_name, new_name, background, max_concurrent=5
):
    return await run_trial(
        "async",
        story_path,
        old_name,
        new_name,
        background,
        max_concurrent=max_concurrent,
    )


if __name__ == "__main__":
    run_cli("async", max_concurrent=5)
