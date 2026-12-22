"""Shared helpers: pack text into spans of at most ``max_size`` chars."""
from typing import Iterable, List, Tuple

Span = Tuple[int, int]


def line_starts(text: str) -> List[int]:
    """Return the character offset of every line start."""
    starts = [0]

    for i, ch in enumerate(text):
        if ch == "\n" and i + 1 < len(text):
            starts.append(i + 1)
    return starts


def split_oversized(
    text: str, start: int, end: int, max_size: int
) -> list[Span]:
    """Split a large region into smaller chunks."""
    spans: list[Span] = []

    while start < end:
        cut = min(start + max_size, end)

        if cut < end:
            window = text[start:cut]

            for separator in ("\n\n", "\n", " "):
                idx = window.rfind(separator)

                if idx >= max(1, max_size // 4):
                    cut = start + idx + len(separator)
                    break

        spans.append((start, cut))
        start = cut

    return spans


def pack_spans(
    text: str, cuts: Iterable[int], max_size: int
) -> list[Span]:
    """Merge small regions and split oversized regions."""
    bounds = sorted({0, len(text), *(
        cut for cut in cuts if 0 < cut < len(text)
    )})

    chunks: list[Span] = []
    start = end = 0

    for left, right in zip(bounds, bounds[1:]):
        if right - start > max_size:
            if start < end:
                chunks.append((start, end))

            start = left

        if right - left > max_size:
            chunks.extend(
                split_oversized(text, left, right, max_size)
            )
            start = right

        end = right

    if start < end:
        chunks.append((start, end))

    return [
        (start, end)
        for start, end in chunks
        if text[start:end].strip()
    ]
