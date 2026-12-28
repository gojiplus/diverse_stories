#!/usr/bin/env python3
"""Sequential baseline with a shared prompt."""

import asyncio

from experiment_common import run_cli, run_trial


def adapt_story_optimized(story_path, old_name, new_name, background):
    return asyncio.run(
        run_trial("optimized", story_path, old_name, new_name, background)
    )


if __name__ == "__main__":
    run_cli("optimized")
