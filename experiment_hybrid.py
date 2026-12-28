#!/usr/bin/env python3
"""Concurrent streamed responses."""

from experiment_common import run_cli, run_trial


async def adapt_story_hybrid(
    story_path, old_name, new_name, background, max_concurrent=5
):
    return await run_trial(
        "hybrid",
        story_path,
        old_name,
        new_name,
        background,
        max_concurrent=max_concurrent,
    )


if __name__ == "__main__":
    run_cli("hybrid", max_concurrent=5)
