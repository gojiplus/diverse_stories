#!/usr/bin/env python3
"""
EXPERIMENT 5: Hybrid Approach (Best of All)
Strategy: Async + Streaming + Optimizations + Progress Tracking
Expected improvement: 3-5x faster with best UX
"""

import asyncio
import os
import json
import time
from datetime import datetime
from openai import AsyncOpenAI
from functools import lru_cache

client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

@lru_cache(maxsize=128)
def create_system_message():
    """Cache system message"""
    return {"role": "system", "content": "You are a creative writer adapting stories."}

def create_base_prompt(old_name, new_name, background):
    """Create base prompt once"""
    return f"""Rewrite this text replacing the main character "{old_name}" with "{new_name}", {background}.
Keep the plot, tone, and structure identical. Only change character names and cultural references naturally."""

def chunk_story_smart(text, max_words=3000):
    """Smart chunking optimized for performance"""
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    chunks = []
    current_chunk = []
    current_word_count = 0

    for paragraph in paragraphs:
        words = paragraph.split()
        word_count = len(words)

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

async def rewrite_chunk_hybrid(chunk, base_prompt, system_msg, semaphore, chunk_id, total_chunks):
    """Rewrite chunk with async, streaming, and progress"""
    async with semaphore:
        try:
            user_content = f"{base_prompt}\n\nOriginal text:\n{chunk}"

            # Use streaming for progressive output
            stream = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    system_msg,
                    {"role": "user", "content": user_content}
                ],
                max_tokens=4000,
                temperature=0.7,
                stream=True
            )

            chunk_text = []
            async for chunk_response in stream:
                if chunk_response.choices[0].delta.content:
                    chunk_text.append(chunk_response.choices[0].delta.content)

            result = ''.join(chunk_text)
            print(f"✓ Chunk {chunk_id}/{total_chunks}", flush=True)
            return result

        except Exception as e:
            print(f"✗ Chunk {chunk_id}/{total_chunks} failed: {e}", flush=True)
            return chunk

async def adapt_story_hybrid(story_path, old_name, new_name, background, max_concurrent=5):
    """Adapt story using hybrid approach"""
    start_time = time.time()

    # Read file
    with open(story_path, 'r', encoding='utf-8') as f:
        original_text = f.read()

    # Pre-create components
    system_msg = create_system_message()
    base_prompt = create_base_prompt(old_name, new_name, background)

    # Smart chunking
    chunks = chunk_story_smart(original_text)
    print(f"Processing {len(chunks)} chunks (max {max_concurrent} concurrent, streaming)...")

    # Process with concurrency control
    semaphore = asyncio.Semaphore(max_concurrent)
    tasks = [
        rewrite_chunk_hybrid(chunk, base_prompt, system_msg, semaphore, i+1, len(chunks))
        for i, chunk in enumerate(chunks)
    ]

    rewritten_chunks = await asyncio.gather(*tasks)

    # Join results
    adapted_text = '\n\n'.join(rewritten_chunks)

    elapsed = time.time() - start_time

    # Save adapted story
    output_path = story_path.replace('.txt', '.adapted_hybrid.txt')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(adapted_text)

    # Log performance
    log_data = {
        "timestamp": datetime.now().isoformat(),
        "method": "hybrid",
        "story": story_path,
        "chunks": len(chunks),
        "max_concurrent": max_concurrent,
        "elapsed_seconds": elapsed,
        "output": output_path
    }

    with open("experiment_results.jsonl", "a") as f:
        f.write(json.dumps(log_data) + "\n")

    print(f"✓ Completed in {elapsed:.2f}s ({len(chunks)} chunks, {max_concurrent} concurrent + streaming)")
    return adapted_text, elapsed

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 5:
        print("Usage: python experiment_hybrid.py <story_path> <old_name> <new_name> <background>")
        sys.exit(1)

    asyncio.run(adapt_story_hybrid(
        sys.argv[1],
        sys.argv[2],
        sys.argv[3],
        sys.argv[4]
    ))
