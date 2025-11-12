#!/usr/bin/env python3
"""
EXPERIMENT 4: Optimized Chunking with Caching
Strategy: Cache prompt construction, optimize string handling, smart chunking
Expected improvement: 20-30% faster through code optimizations
"""

import os
import json
import time
from datetime import datetime
from openai import OpenAI
from functools import lru_cache

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

@lru_cache(maxsize=128)
def create_system_message():
    """Cache system message"""
    return {"role": "system", "content": "You are a creative writer adapting stories."}

def create_base_prompt(old_name, new_name, background):
    """Create base prompt once and reuse"""
    return f"""Rewrite this text replacing the main character "{old_name}" with "{new_name}", {background}.
Keep the plot, tone, and structure identical. Only change character names and cultural references naturally."""

def chunk_story_optimized(text, max_words=3000):
    """Optimized chunking with fewer allocations"""
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    chunks = []
    current_chunk = []
    current_word_count = 0

    for paragraph in paragraphs:
        # Pre-split to avoid multiple calls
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

def rewrite_chunk_optimized(chunk, base_prompt, system_msg):
    """Rewrite chunk with cached/optimized components"""
    try:
        # Use pre-built prompt components
        user_content = f"{base_prompt}\n\nOriginal text:\n{chunk}"

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                system_msg,
                {"role": "user", "content": user_content}
            ],
            max_tokens=4000,
            temperature=0.7
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error: {e}")
        return chunk

def adapt_story_optimized(story_path, old_name, new_name, background):
    """Adapt story with optimized code paths"""
    start_time = time.time()

    # Read file once
    with open(story_path, 'r', encoding='utf-8') as f:
        original_text = f.read()

    # Pre-create reusable components
    system_msg = create_system_message()
    base_prompt = create_base_prompt(old_name, new_name, background)

    # Optimized chunking
    chunks = chunk_story_optimized(original_text)
    print(f"Processing {len(chunks)} chunks with optimizations...")

    # Process chunks
    rewritten_chunks = []
    for i, chunk in enumerate(chunks):
        print(f"Chunk {i+1}/{len(chunks)}...", end=' ', flush=True)
        rewritten = rewrite_chunk_optimized(chunk, base_prompt, system_msg)
        rewritten_chunks.append(rewritten)
        print("✓")

    # Join once at the end
    adapted_text = '\n\n'.join(rewritten_chunks)

    elapsed = time.time() - start_time

    # Save adapted story
    output_path = story_path.replace('.txt', '.adapted_optimized.txt')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(adapted_text)

    # Log performance
    log_data = {
        "timestamp": datetime.now().isoformat(),
        "method": "optimized",
        "story": story_path,
        "chunks": len(chunks),
        "elapsed_seconds": elapsed,
        "output": output_path
    }

    with open("experiment_results.jsonl", "a") as f:
        f.write(json.dumps(log_data) + "\n")

    print(f"✓ Completed in {elapsed:.2f}s ({len(chunks)} chunks, optimized)")
    return adapted_text, elapsed

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 5:
        print("Usage: python experiment_optimized.py <story_path> <old_name> <new_name> <background>")
        sys.exit(1)

    adapt_story_optimized(
        sys.argv[1],
        sys.argv[2],
        sys.argv[3],
        sys.argv[4]
    )
