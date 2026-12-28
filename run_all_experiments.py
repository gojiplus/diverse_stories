#!/usr/bin/env python3
"""Run the five request strategies on the two sources shipped here."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
TEST_STORIES = [
    {
        "file": "alice_in_wonderland.txt",
        "old_name": "Alice",
        "new_name": "Nayna",
        "background": "a girl from Mumbai who loves rhyme and the color blue",
    },
    {
        "file": "christmas_carol.txt",
        "old_name": "Scrooge",
        "new_name": "Laxmidas",
        "background": "a merchant in Mumbai in the 2010s",
    },
]

EXPERIMENTS = [
    (method, f"experiment_{method}.py")
    for method in ("optimized", "async", "batch", "streaming", "hybrid")
]


def run_experiment(experiment_name, script_path, story_config):
    """Require this invocation's successful record and nonempty output."""
    trial_id = uuid4().hex
    story = story_config["file"]
    command = [
        sys.executable,
        str(script_path),
        str(story),
        story_config["old_name"],
        story_config["new_name"],
        story_config["background"],
    ]
    log_path = Path("experiment_results.jsonl")
    try:
        start = log_path.stat().st_size if log_path.exists() else 0
        subprocess.run(
            command,
            env={**os.environ, "STORY_TRIAL_ID": trial_id},
            timeout=300,
            check=True,
        )
        with log_path.open("rb") as log:
            log.seek(start)
            for line in log:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("trial_id") == trial_id:
                    output = Path(row["output"])
                    return (
                        row.get("success") is True
                        and row.get("story") == str(story)
                        and row.get("method") == experiment_name
                        and row["chunks"] > 0
                        and row["failed_chunks"] == 0
                        and output.is_file()
                        and output.stat().st_size > 0
                    )
    except (subprocess.SubprocessError, OSError, ValueError, KeyError) as error:
        print(f"Failed {experiment_name} on {story}: {error}", file=sys.stderr)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="store_true", help="Send the two stories to the model API"
    )
    args = parser.parse_args()
    stories = [{**s, "file": str(ROOT / s["file"])} for s in TEST_STORIES]
    for item in stories:
        source = Path(item["file"])
        words = len(source.read_text(encoding="utf-8").split())
        if not words:
            parser.error(f"Empty input: {source}")
        print(f"{source.name}: {words:,} words")
    if not args.run:
        print("Input check complete. Use --run to send paid requests.")
        return 0

    results = []
    for story in stories:
        for name, script in EXPERIMENTS:
            success = run_experiment(name, ROOT / script, story)
            results.append({"story": story["file"], "method": name, "success": success})
            Path("experiment_summary.json").write_text(
                json.dumps(results, indent=2) + "\n", encoding="utf-8"
            )

    failures = sum(not row["success"] for row in results)
    print(f"{failures} of {len(results)} trials failed")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
