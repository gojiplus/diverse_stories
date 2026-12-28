"""Chunk boundaries and publication checks shared by every adaptation route."""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory


def chunk_story(story, max_words=4000):
    """Keep paragraphs together where possible and split oversized paragraphs."""
    if max_words < 1:
        raise ValueError("max_words must be positive")
    chunks = []
    current = []
    size = 0
    for paragraph in story.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        # Slice at word boundaries to retain punctuation and interior whitespace.
        starts = [match.start() for match in re.finditer(r"\S+", paragraph)]
        if current and size + len(starts) > max_words:
            chunks.append("\n\n".join(current))
            current, size = [], 0
        for end in range(max_words, len(starts), max_words):
            left, right = starts[end - max_words], starts[end]
            chunks.append(paragraph[left:right].rstrip())
        offset = (len(starts) - 1) // max_words * max_words
        start = starts[offset]
        current.append(paragraph[start:])
        size += len(starts) - offset
    if current:
        chunks.append("\n\n".join(current))
    if not chunks:
        raise ValueError("Story contains no text")
    return chunks


def completed_text(text, reason):
    """Require a normal completion and some text, including for streaming."""
    if reason != "stop":
        raise ValueError(f"Incomplete response (finish_reason={reason!r})")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty response")
    return text.strip()


def response_text(response):
    if len(response.choices) != 1:
        raise ValueError("Expected one completion")
    choice = response.choices[0]
    if getattr(choice.message, "refusal", None):
        raise ValueError("Model refused the request")
    return completed_text(choice.message.content, choice.finish_reason)


def combine(source, parts):
    result = "\n\n".join(parts)
    if result.split() == source.split():
        raise ValueError("The entire story is unchanged")
    return result


def save_adaptation(source, text, method=None):
    """Publish only after the whole story is available, beside the source."""
    path = Path(source)
    suffix = f".adapted_{method}.txt" if method else ".adapted.txt"
    output = (
        path.with_suffix(suffix)
        if path.suffix == ".txt"
        else path.with_name(path.name + suffix)
    )
    with TemporaryDirectory(dir=path.parent) as stage:
        temporary = Path(stage) / "story"
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(output)
    return output


def append_record(path, record):
    """Keep a prior interrupted write separate from the next JSON record."""
    with open(path, "a+b") as log:
        if log.tell():
            log.seek(-1, 2)
            if log.read(1) != b"\n":
                log.write(b"\n")
        log.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
