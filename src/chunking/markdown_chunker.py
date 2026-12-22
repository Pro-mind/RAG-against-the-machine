
"""Markdown chunking using heading boundaries."""

from .common import Span, pack_spans


def chunk_markdown(text: str, max_size: int) -> list[Span]:
    """Split Markdown using headings outside code blocks."""
    cuts: set[int] = set()
    in_fence = False
    offset = 0

    for line in text.split("\n"):
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence

        elif not in_fence:
            content = line.lstrip("#")
            level = len(line) - len(content)

            if 1 <= level <= 6 and content and content[0].isspace():
                cuts.add(offset)

        offset += len(line) + 1

    return pack_spans(text, cuts, max_size)
