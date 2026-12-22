"""Python-aware chunking: cut before functions/classes/methods."""
import ast
from typing import List, Set

from .common import Span, line_starts, pack_spans

_DEF_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _comments_offst(text: str, starts: List[int], lineno: int) -> int:
    """Get a definition's start offset, including preceding comments."""
    idx = lineno - 1
    s = starts
    while idx > 0 and text[s[idx - 1]:s[idx]].lstrip().startswith("#"):
        idx -= 1
    return s[idx]


def _definition_cuts(text: str, starts: List[int]) -> Set[int]:
    """Find top-level class and function boundaries."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return set()

    cuts = set()

    for node in tree.body:
        if not isinstance(node, _DEF_TYPES):
            continue

        first_line = min(
            [node.lineno]
            + [decorator.lineno for decorator in node.decorator_list]
        )

        if first_line - 1 < len(starts):
            cuts.add(
                _comments_offst(text, starts, first_line)
            )

    return cuts


def chunk_python(text: str, max_size: int) -> List[Span]:
    """Split Python source while preserving definition boundaries."""

    starts = line_starts(text)
    cuts = _definition_cuts(text, starts)

    return pack_spans(text, cuts, max_size)
