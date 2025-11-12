#!/usr/bin/env python3
"""
EXPERIMENT 2: Batch Processing with Larger Context
Strategy: Use GPT-4's large context window to process entire stories at once
Expected improvement: Reduces API calls from N to 1, but may be slower per call
"""

import os
import json
import time
from datetime import datetime
from openai import OpenAI

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

def adapt_story_batch(story_path, old_name, new_name, background, use_large_model=False):
    """Adapt entire story in one API call using large context window"""
    start_time = time.time()

    with open(story_path, 'r', encoding='utf-8') as f:
        original_text = f.read()

    # Check token count (rough estimate: 1 token ≈ 4 chars)
    estimated_tokens = len(original_text) / 4
    print(f"Estimated input tokens: {estimated_tokens:.0f}")

    # Choose model based on size
    if use_large_model or estimated_tokens > 20000:
        model = "gpt-4o"  # 128k context
        print(f"Using gpt-4o for large context")
    else:
        model = "gpt-4o-mini"  # 128k context, cheaper
        print(f"Using gpt-4o-mini")

    prompt = f"""Rewrite this entire story replacing the main character "{old_name}" with "{new_name}", {background}.

Keep the plot, tone, structure, and pacing identical. Only change character names and cultural references naturally.

Original story:

{original_text}"""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a creative writer adapting stories while preserving their essence."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=16000,
            temperature=0.7
        )

        adapted_text = response.choices[0].message.content

    except Exception as e:
        print(f"Error: {e}")
        adapted_text = f"[ERROR: {e}]"

    elapsed = time.time() - start_time

    # Save adapted story
    output_path = story_path.replace('.txt', '.adapted_batch.txt')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(adapted_text)

    # Log performance
    log_data = {
        "timestamp": datetime.now().isoformat(),
        "method": "batch",
        "model": model,
        "story": story_path,
        "estimated_tokens": estimated_tokens,
        "elapsed_seconds": elapsed,
        "output": output_path
    }

    with open("experiment_results.jsonl", "a") as f:
        f.write(json.dumps(log_data) + "\n")

    print(f"✓ Completed in {elapsed:.2f}s (1 API call, model: {model})")
    return adapted_text, elapsed

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 5:
        print("Usage: python experiment_batch.py <story_path> <old_name> <new_name> <background>")
        sys.exit(1)

    adapt_story_batch(
        sys.argv[1],
        sys.argv[2],
        sys.argv[3],
        sys.argv[4]
    )
