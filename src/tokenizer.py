"""Tokenizer shared by indexing and querying (they MUST match)."""
from typing import List

STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on",
    "and", "or", "for", "how", "what", "which", "does", "do", "can", "it",
    "this", "that", "with", "by", "be", "as", "at", "from", "i", "you",
})


def _is_word_char(c: str) -> bool:
    return c.isascii() and (c.isalnum() or c == "_")


def _split_words(text: str) -> List[str]:
    """Split text into runs of letters/digits/underscore."""
    words, current = [], []
    for c in text:
        if _is_word_char(c):
            current.append(c)
        elif current:
            words.append("".join(current))
            current = []
    if current:
        words.append("".join(current))
    return words


def _split_parts(word: str) -> List[str]:
    """Split an identifier into parts: snake_case, camelCase, digits."""

    parts, current = [], ""
    for i, c in enumerate(word):
        if c == "_":
            if current:
                parts.append(current)
            current = ""
            continue
        if current:
            prev = current[-1]
            nxt = word[i + 1] if i + 1 < len(word) else ""
            boundary = (
                c.isdigit() != prev.isdigit()
                or (c.isupper() and prev.islower())
                or (c.isupper() and prev.isupper() and nxt.islower())
            )
            if boundary:
                parts.append(current)
                current = ""
        current += c
    if current:
        parts.append(current)
    return parts


def _merge_acronyms(parts: List[str]) -> List[str]:
    """Capitalized part followed by an ALLCAPS part."""
    merged = []
    for a, b in zip(parts, parts[1:]):
        if a[0].isupper() and a[1:].islower() and b.isupper() and len(b) > 1:
            merged.append(a + b)
    return merged


def tokenize(text: str) -> List[str]:
    """Lowercase tokens; identifiers are kept whole AND split in parts."""
    tokens: List[str] = []
    for word in _split_words(text):
        whole = word.strip("_").lower()
        if not whole:
            continue
        tokens.append(whole)
        parts = _split_parts(word)
        if len(parts) > 1:
            tokens.extend(p.lower() for p in parts)
            tokens.extend(m.lower() for m in _merge_acronyms(parts))
    return [t for t in tokens if t not in STOPWORDS]
