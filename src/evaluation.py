"""Own recall@k implementation (the official one is the moulinette)."""
from typing import Dict, Sequence

from .models import (
    AnsweredQuestion, MinimalSource, RagDataset, StudentSearchResults,
)

IOU_THRESHOLD = 0.05


def iou(a: MinimalSource, b: MinimalSource) -> float:
    """Intersection-over-union of two character ranges (same file only)."""
    if a.file_path != b.file_path:
        return 0.0
    inter = min(a.last_character_index, b.last_character_index) - max(
        a.first_character_index, b.first_character_index
    )
    if inter <= 0:
        return 0.0
    union = (
        (a.last_character_index - a.first_character_index)
        + (b.last_character_index - b.first_character_index)
        - inter
    )
    return inter / union if union > 0 else 0.0


def is_found(
    truth: MinimalSource,
    retrieved: Sequence[MinimalSource],
    threshold: float = IOU_THRESHOLD,
) -> bool:
    """True if one retrieved source overlaps ``truth`` enough."""
    return any(iou(truth, r) > threshold for r in retrieved)


def recall_at_k(
    results: StudentSearchResults,
    ground_truth: RagDataset,
    ks: Sequence[int] = (1, 3, 5, 10),
) -> Dict[int, float]:
    """Mean per-question recall@k.

    Per question: share of reference sources found in the top-k.

    Raises:
        ValueError: if no question of the results has a ground truth.
    """
    truth: Dict[str, AnsweredQuestion] = {
        q.question_id: q
        for q in ground_truth.rag_questions
        if isinstance(q, AnsweredQuestion) and q.sources
    }
    scored = [r for r in results.search_results if r.question_id in truth]
    if not scored:
        raise ValueError(
            "No question_id of the results matches the ground truth."
        )
    totals = {k: 0.0 for k in ks}
    for res in scored:
        sources = truth[res.question_id].sources
        for k in ks:
            top = res.retrieved_sources[:k]
            found = sum(is_found(s, top) for s in sources)
            totals[k] += found / len(sources)
    return {k: totals[k] / len(scored) for k in ks}
