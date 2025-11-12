#!/usr/bin/env python3
"""
EXPERIMENT 3: Streaming with Progressive Output
Strategy: Use OpenAI's streaming API for faster perceived performance
Expected improvement: User sees results immediately, better UX
"""

import os
import json
import time
from datetime import datetime
from openai import OpenAI

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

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

def rewrite_chunk_streaming(chunk, prompt):
    """Rewrite chunk with streaming for progressive output"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a creative writer adapting stories."},
            {"role": "user", "content": f"{prompt}\n\nOriginal text:\n{chunk}"}
        ],
        max_tokens=4000,
        temperature=0.7,
        stream=True
    )

    chunk_text = []
    for chunk_response in response:
        if chunk_response.choices[0].delta.content:
            content = chunk_response.choices[0].delta.content
            chunk_text.append(content)
            # Progressive output (uncomment to see streaming)
            # print(content, end='', flush=True)

    return ''.join(chunk_text)

def adapt_story_streaming(story_path, old_name, new_name, background):
    """Adapt story using streaming API"""
    start_time = time.time()

    with open(story_path, 'r', encoding='utf-8') as f:
        original_text = f.read()

    prompt = f"""Rewrite this text replacing the main character "{old_name}" with "{new_name}", {background}.
Keep the plot, tone, and structure identical. Only change character names and cultural references naturally."""

    chunks = chunk_story(original_text)
    print(f"Processing {len(chunks)} chunks with streaming...")

    rewritten_chunks = []
    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i+1}/{len(chunks)}...")
        rewritten = rewrite_chunk_streaming(chunk, prompt)
        rewritten_chunks.append(rewritten)

    adapted_text = '\n\n'.join(rewritten_chunks)

    elapsed = time.time() - start_time

    # Save adapted story
    output_path = story_path.replace('.txt', '.adapted_streaming.txt')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(adapted_text)

    # Log performance
    log_data = {
        "timestamp": datetime.now().isoformat(),
        "method": "streaming",
        "story": story_path,
        "chunks": len(chunks),
        "elapsed_seconds": elapsed,
        "output": output_path
    }

    with open("experiment_results.jsonl", "a") as f:
        f.write(json.dumps(log_data) + "\n")

    print(f"\n✓ Completed in {elapsed:.2f}s ({len(chunks)} chunks, streaming)")
    return adapted_text, elapsed

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 5:
        print("Usage: python experiment_streaming.py <story_path> <old_name> <new_name> <background>")
        sys.exit(1)

    adapt_story_streaming(
        sys.argv[1],
        sys.argv[2],
        sys.argv[3],
        sys.argv[4]
    )
