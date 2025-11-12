#!/usr/bin/env python3
"""
EXPERIMENT 1: Async/Concurrent Processing
Strategy: Process multiple chunks in parallel using asyncio
Expected improvement: 3-5x faster for stories with multiple chunks
"""

import asyncio
import os
import json
import time
from datetime import datetime
from openai import AsyncOpenAI

client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

async def rewrite_chunk_async(chunk, prompt, semaphore):
    """Rewrite a chunk asynchronously with concurrency control"""
    async with semaphore:
        try:
            response = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a creative writer adapting stories."},
                    {"role": "user", "content": f"{prompt}\n\nOriginal text:\n{chunk}"}
                ],
                max_tokens=4000,
                temperature=0.7
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error in chunk: {e}")
            return chunk

def chunk_story(text, max_words=3000):
    """Split story into chunks by paragraphs"""
    paragraphs = text.split('\n\n')
    chunks = []
    current_chunk = []
    current_word_count = 0

    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        word_count = len(paragraph.split())
        if current_word_count + word_count > max_words and current_chunk:
            chunks.append('\n\n'.join(current_chunk))
            current_chunk = [paragraph]
            current_word_count = word_count
        else:
            current_chunk.append(paragraph)
            current_word_count += word_count

    if current_chunk:
        chunks.append('\n\n'.join(current_chunk))

    return chunks

async def adapt_story_async(story_path, old_name, new_name, background, max_concurrent=5):
    """Adapt story using async processing"""
    start_time = time.time()

    with open(story_path, 'r', encoding='utf-8') as f:
        original_text = f.read()

    prompt = f"""Rewrite this text replacing the main character "{old_name}" with "{new_name}", {background}.
Keep the plot, tone, and structure identical. Only change character names and cultural references naturally."""

    # Chunk the story
    chunks = chunk_story(original_text)
    print(f"Processing {len(chunks)} chunks with max {max_concurrent} concurrent requests...")

    # Create semaphore for concurrency control
    semaphore = asyncio.Semaphore(max_concurrent)

    # Process chunks concurrently
    tasks = [rewrite_chunk_async(chunk, prompt, semaphore) for chunk in chunks]
    rewritten_chunks = await asyncio.gather(*tasks)

    # Combine results
    adapted_text = '\n\n'.join(rewritten_chunks)

    elapsed = time.time() - start_time

    # Save adapted story
    output_path = story_path.replace('.txt', '.adapted_async.txt')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(adapted_text)

    # Log performance
    log_data = {
        "timestamp": datetime.now().isoformat(),
        "method": "async",
        "story": story_path,
        "chunks": len(chunks),
        "max_concurrent": max_concurrent,
        "elapsed_seconds": elapsed,
        "output": output_path
    }

    with open("experiment_results.jsonl", "a") as f:
        f.write(json.dumps(log_data) + "\n")

    print(f"✓ Completed in {elapsed:.2f}s ({len(chunks)} chunks, {max_concurrent} concurrent)")
    return adapted_text, elapsed

if __name__ == "__main__":
    # Test with a story
    import sys
    if len(sys.argv) < 5:
        print("Usage: python experiment_async.py <story_path> <old_name> <new_name> <background>")
        sys.exit(1)

    asyncio.run(adapt_story_async(
        sys.argv[1],
        sys.argv[2],
        sys.argv[3],
        sys.argv[4]
    ))
