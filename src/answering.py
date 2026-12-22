"""Glue between retrieval and generation (single query and datasets)."""
from typing import List, Optional

from tqdm import tqdm

from .corpus import TextReader
from .generator import (
    AnswerGenerator, GenerationError, ModelLoadError, Passage,
)
from .models import (
    MinimalAnswer, MinimalSearchResults, MinimalSource,
    StudentSearchResults, StudentSearchResultsAndAnswer,
)

FAILED_ANSWER = "The answer could not be generated for this question."


def passages_for(
    sources: List[MinimalSource], reader: TextReader
) -> List[Passage]:
    """Attach the corpus text to each source (unreadable ones dropped)."""
    passages: List[Passage] = []
    for source in sources:
        try:
            passages.append(Passage(source, reader.read(source)))
        except OSError:
            continue
    return passages


def answer_results(
    results: StudentSearchResults,
    generator: AnswerGenerator,
    reader: Optional[TextReader] = None,
) -> StudentSearchResultsAndAnswer:
    """Generate an answer for every question of ``results``.

    A model failure on one question gives a placeholder answer for that
    question only; a failure to *load* the model aborts (it would fail
    for every question).

    Raises:
        ModelLoadError: if the model cannot be loaded.
    """
    reader = reader or TextReader()
    answered: List[MinimalAnswer] = []
    for item in tqdm(results.search_results, desc="Answering",
                     unit="question"):
        answered.append(answer_one(item, generator, reader))
    return StudentSearchResultsAndAnswer(
        search_results=answered, k=results.k)


def answer_one(
    item: MinimalSearchResults,
    generator: AnswerGenerator,
    reader: TextReader,
) -> MinimalAnswer:
    """Answer one question from its retrieved sources."""
    passages = passages_for(item.retrieved_sources, reader)
    try:
        text = generator.answer(item.question, passages)
    except ModelLoadError:
        raise
    except GenerationError:
        text = FAILED_ANSWER
    return MinimalAnswer(
        question_id=item.question_id, question=item.question,
        retrieved_sources=item.retrieved_sources, answer=text)
