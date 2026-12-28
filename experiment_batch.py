#!/usr/bin/env python3
"""One request for a complete story."""

import asyncio

from experiment_common import MODEL, run_cli, run_trial


def adapt_story_batch(
    story_path, old_name, new_name, background, use_large_model=False
):
    return asyncio.run(
        run_trial(
            "batch",
            story_path,
            old_name,
            new_name,
            background,
            model="gpt-4o" if use_large_model else MODEL,
        )
    )


if __name__ == "__main__":
    run_cli("batch")
