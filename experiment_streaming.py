#!/usr/bin/env python3
"""Sequential streamed responses."""

import asyncio

from experiment_common import run_cli, run_trial


def adapt_story_streaming(story_path, old_name, new_name, background):
    return asyncio.run(
        run_trial("streaming", story_path, old_name, new_name, background)
    )


if __name__ == "__main__":
    run_cli("streaming")
