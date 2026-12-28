"""Run the same adaptation task with different request schedules."""

import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import openai

from story_io import (
    chunk_story,
    combine,
    completed_text,
    response_text,
    save_adaptation,
)

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


async def stream_text(stream):
    parts = []
    reason = None
    async for event in stream:
        if not event.choices:  # A final usage report can have no choices.
            continue
        if len(event.choices) != 1 or reason is not None:
            raise ValueError("Unexpected stream continuation")
        choice = event.choices[0]
        if getattr(choice.delta, "refusal", None):
            raise ValueError("Model refused the request")
        if choice.delta.content:
            parts.append(choice.delta.content)
        reason = choice.finish_reason
    return completed_text("".join(parts), reason)


async def run_trial(
    method,
    story_path,
    old_name,
    new_name,
    background,
    *,
    max_concurrent=1,
    model=MODEL,
):
    """Measure time to a complete response. Keep failures out of timings."""
    start = perf_counter()
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "trial_id": os.getenv("STORY_TRIAL_ID"),
        "method": method,
        "story": str(story_path),
        "model": model,
        "max_concurrent": max_concurrent,
        "success": False,
        "chunks": 0,
        "failed_chunks": 0,
    }
    try:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be positive")
        if not all(value.strip() for value in (old_name, new_name, background)):
            raise ValueError("The character names and background are required")
        source = Path(story_path).read_text(encoding="utf-8")
        chunks = chunk_story(source, max_words=3000)
        if method == "batch":
            chunks = [source]
        record["chunks"] = len(chunks)
        prompt = (
            f'Rewrite this text replacing the main character "{old_name}" '
            f'with "{new_name}", {background}.\n'
            "Keep the plot, tone, and structure identical. Only change character "
            "names and cultural references naturally."
        )
        system = {
            "role": "system",
            "content": "You are a creative writer adapting stories.",
        }
        streaming = method in {"streaming", "hybrid"}
        limit = asyncio.Semaphore(max_concurrent)

        async def rewrite(chunk):
            async with limit:
                response = await client.chat.completions.create(
                    model=model,
                    messages=[
                        system,
                        {
                            "role": "user",
                            "content": f"{prompt}\n\nOriginal text:\n{chunk}",
                        },
                    ],
                    max_completion_tokens=16000 if method == "batch" else 4000,
                    temperature=0.7,
                    stream=streaming,
                )
                return (
                    await stream_text(response)
                    if streaming
                    else response_text(response)
                )

        async with openai.AsyncOpenAI() as client:
            parts = await asyncio.gather(
                *(rewrite(chunk) for chunk in chunks), return_exceptions=True
            )
        failures = [part for part in parts if isinstance(part, BaseException)]
        record["failed_chunks"] = len(failures)
        if failures:
            raise RuntimeError(
                f"{len(failures)} of {len(chunks)} chunks failed"
            ) from failures[0]
        result = combine(source, parts)
        elapsed = perf_counter() - start
        output_path = save_adaptation(story_path, result, method)
        record.update(success=True, elapsed_seconds=elapsed, output=str(output_path))
    except Exception as exc:
        record["error_type"] = type(exc).__name__
        raise
    finally:
        with open("experiment_results.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")

    print(f"Completed {method} in {elapsed:.2f}s ({len(chunks)} chunks)")
    return result, elapsed


def run_cli(method, *, max_concurrent=1):
    parser = argparse.ArgumentParser(description=f"Run the {method} adaptation")
    parser.add_argument("story_path")
    parser.add_argument("old_name")
    parser.add_argument("new_name")
    parser.add_argument("background")
    args = parser.parse_args()
    asyncio.run(run_trial(method, **vars(args), max_concurrent=max_concurrent))
