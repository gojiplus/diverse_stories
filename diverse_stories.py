import logging
import os
from datetime import datetime
from pathlib import Path
from textwrap import dedent

import openai

from story_io import append_record, chunk_story, combine, response_text, save_adaptation

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def save_user_input(story_path, old_name, new_name, background, cultural_elements):
    if not all(x.strip() for x in (old_name, new_name, background, cultural_elements)):
        raise ValueError("All fields must be non-empty")
    input_data = {
        "timestamp": datetime.now().isoformat(),
        "story_path": story_path,
        "old_name": old_name,
        "new_name": new_name,
        "background": background,
        "cultural_elements": cultural_elements,
    }

    append_record("story_user_input.jsonl", input_data)


def get_ideal_prompt(old_name, new_name, story_name, background, cultural_elements):
    return dedent(f"""
        You are a creative writer tasked with culturally adapting and rewriting
        the story "{story_name}". Replace the original protagonist "{old_name}"
        with "{new_name}", who has the following background: {background}.

        Cultural adaptation elements:
        {cultural_elements}

        Instructions:
        1. Replace cultural elements, festivals, traditions, and mythological
           references with appropriate equivalents
        2. Adapt the setting and environment to match the new cultural context
        3. Transform supporting characters to fit the new cultural setting
        4. Maintain the core moral/message while adapting it to the new
           cultural framework

        Make this a complete cultural adaptation while preserving the story's
        emotional impact and core themes.
        """)


def rewrite_chunk_with_ai(chunk, prompt):
    try:
        response = openai.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert in cultural adaptation "
                        "and creative writing."
                    ),
                },
                {"role": "user", "content": f"{prompt}\n\nOriginal text:\n{chunk}"},
            ],
            temperature=0.7,
        )
        return response_text(response)
    except openai.BadRequestError as e:
        # The SDK handles transient failures. Retrying context errors
        # only makes sense if each new piece is strictly shorter.
        words = len(chunk.split())
        if words < 2 or (
            getattr(e, "code", None) != "context_length_exceeded"
            and "maximum context length" not in str(e).lower()
        ):
            raise
        smaller_chunks = chunk_story(chunk, max_words=words // 2)
        return "\n\n".join(
            rewrite_chunk_with_ai(part, prompt) for part in smaller_chunks
        )


def process_story(file_path, old_name, new_name, background, cultural_elements):
    if not all(x.strip() for x in [old_name, new_name, background, cultural_elements]):
        raise ValueError("All fields must be non-empty")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Story file not found: {file_path}")

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()
    except Exception as e:
        raise RuntimeError(f"Error reading the story file: {e}")

    story_name = Path(file_path).stem
    prompt = get_ideal_prompt(
        old_name, new_name, story_name, background, cultural_elements
    )
    chunks = chunk_story(text)

    return combine(text, [rewrite_chunk_with_ai(chunk, prompt) for chunk in chunks])


def main():
    logger.info("Welcome to the Cultural Story Adaptation Tool!")
    story_path = input("Enter the path to the story file: ").strip()
    if not os.path.exists(story_path):
        raise SystemExit("Story file not found")

    old_name = input("Enter the name of the original protagonist: ").strip()
    new_name = input("Enter the new name of the protagonist: ").strip()
    background = input(f"Describe the background for {new_name}: ").strip()

    print("\nSpecify cultural elements to adapt (e.g., 'Replace Christmas with Diwali,")
    print("replace ghosts with atmas, adapt Victorian London to modern Mumbai')")
    cultural_elements = input("Cultural adaptations: ").strip()

    logger.info("Processing your story... This might take a few minutes.")
    try:
        save_user_input(story_path, old_name, new_name, background, cultural_elements)
        rewritten_story = process_story(
            story_path, old_name, new_name, background, cultural_elements
        )
        output_path = save_adaptation(story_path, rewritten_story)
        logger.info(f"Adapted story saved to: {output_path}")
    except Exception as e:
        raise SystemExit(f"Error processing the story: {e}") from e


if __name__ == "__main__":
    main()
