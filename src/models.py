"""Pydantic data models exchanged between the RAG stages."""
import uuid
from typing import List

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """A source location inside the corpus."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """A question without ground truth."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with its reference sources and answer."""

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset of RAG questions."""

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Retrieved sources for one question."""

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Retrieved sources plus the generated answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """Output of ``search_dataset``."""

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Output of ``answer_dataset``."""

    search_results: List[MinimalAnswer]
    k: int


class Chunk(BaseModel):
    """One indexed chunk. Range is [first, last) over the file text."""

    chunk_id: int
    file_path: str
    first_character_index: int
    last_character_index: int
    text: str

    def to_source(self) -> MinimalSource:
        """Convert to the minimal source expected by the grader."""
        return MinimalSource(
            file_path=self.file_path,
            first_character_index=self.first_character_index,
            last_character_index=self.last_character_index,
        )


class SearchResponse(BaseModel):
    """Body returned by the HTTP ``/search`` endpoint."""

    question: str
    k: int
    mode: str
    cached: bool
    retrieved_sources: List[MinimalSource]


class AnswerResponse(SearchResponse):
    """Body returned by the HTTP ``/answer`` endpoint."""

    answer: str
