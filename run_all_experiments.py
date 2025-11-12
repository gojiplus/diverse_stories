#!/usr/bin/env python3
"""
Master script to run all experiments and compare performance
"""

import asyncio
import subprocess
import json
from datetime import datetime

# Test configurations
TEST_STORIES = [
    {
        "file": "test_stories/sherlock_holmes.txt",
        "old_name": "Sherlock Holmes",
        "new_name": "Rajesh Sharma",
        "background": "a brilliant detective from Delhi who drinks chai and practices meditation"
    },
    {
        "file": "test_stories/pride_prejudice.txt",
        "old_name": "Elizabeth Bennet",
        "new_name": "Aisha Patel",
        "background": "a witty young woman from a middle-class family in Ahmedabad"
    },
    {
        "file": "test_stories/metamorphosis.txt",
        "old_name": "Gregor Samsa",
        "new_name": "Wei Chen",
        "background": "a hardworking salesman from Shanghai supporting his family"
    },
    {
        "file": "test_stories/gift_of_magi.txt",
        "old_name": "Della",
        "new_name": "Fatima",
        "background": "a loving wife in Cairo during Ramadan"
    },
    {
        "file": "test_stories/yellow_wallpaper.txt",
        "old_name": "Jane",
        "new_name": "Keiko",
        "background": "a young woman in Tokyo struggling with postpartum depression"
    }
]

EXPERIMENTS = [
    ("async", "experiment_async.py"),
    ("batch", "experiment_batch.py"),
    ("streaming", "experiment_streaming.py"),
    ("optimized", "experiment_optimized.py"),
    ("hybrid", "experiment_hybrid.py")
]

def run_experiment(experiment_name, script_path, story_config):
    """Run a single experiment"""
    print(f"\n{'='*60}")
    print(f"Running {experiment_name} on {story_config['file']}")
    print(f"{'='*60}\n")

    cmd = [
        "python3",
        script_path,
        story_config["file"],
        story_config["old_name"],
        story_config["new_name"],
        story_config["background"]
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        print(f"✗ TIMEOUT (>5 minutes)")
        return False
    except Exception as e:
        print(f"✗ ERROR: {e}")
        return False

async def main():
    """Run all experiments"""
    print(f"Starting experiments at {datetime.now().isoformat()}")
    print(f"Testing {len(TEST_STORIES)} stories with {len(EXPERIMENTS)} methods")

    results_summary = []

    # Run each experiment on each story
    for story in TEST_STORIES:
        for exp_name, exp_script in EXPERIMENTS:
            success = run_experiment(exp_name, exp_script, story)
            results_summary.append({
                "story": story["file"],
                "method": exp_name,
                "success": success,
                "timestamp": datetime.now().isoformat()
            })

    # Save summary
    with open("experiment_summary.json", "w") as f:
        json.dump(results_summary, f, indent=2)

    print(f"\n{'='*60}")
    print("All experiments complete!")
    print("Results saved to:")
    print("  - experiment_results.jsonl (detailed)")
    print("  - experiment_summary.json (summary)")
    print(f"{'='*60}\n")

    # Print summary
    print("\nSUMMARY:")
    for story in TEST_STORIES:
        print(f"\n{story['file']}:")
        for exp_name, _ in EXPERIMENTS:
            success = any(r["success"] for r in results_summary
                         if r["story"] == story["file"] and r["method"] == exp_name)
            status = "✓" if success else "✗"
            print(f"  {status} {exp_name}")

if __name__ == "__main__":
    asyncio.run(main())
