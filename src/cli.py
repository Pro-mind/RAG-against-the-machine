"""Command-line interface (Python Fire)."""
import sys
from pathlib import Path
from typing import NoReturn, Optional

from tqdm import tqdm

from .answering import answer_results, passages_for
from .config import (
    DEFAULT_HOST, DEFAULT_MAX_CONTEXT_CHARS, DEFAULT_MAX_CONTEXT_PASSAGES,
    DEFAULT_MAX_NEW_TOKENS, DEFAULT_MAX_CHUNK_SIZE, DEFAULT_MODE,
    DEFAULT_MODEL, DEFAULT_PORT, DEFAULT_PROCESSED_DIR, DEFAULT_RAW_DIR,
    HYBRID_SEMANTIC_WEIGHT,
)
from .corpus import TextReader
from .dataset_io import load_dataset, load_student_results, save_model
from .evaluation import recall_at_k
from .generator import AnswerGenerator
from .indexer import Indexer
from .models import MinimalSearchResults, StudentSearchResults
from .retriever import Retriever
from .server import RagService, serve

DEFAULT_SEARCH_DIR = "data/output/search_results"
DEFAULT_ANSWER_DIR = "data/output/search_results_and_answer"


def _fail(message: str) -> NoReturn:
    """Print a clean error and exit with status 1 (no traceback)."""
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(1)


def _check_k(k: object) -> int:
    """Validate ``k`` (must be a positive integer)."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        _fail(f"k must be a positive integer, got {k!r}")
    return k


def _make_generator(
    model: str, max_new_tokens: int, max_context_chars: int,
    max_passages: int,
) -> AnswerGenerator:
    """Build the answer generator (the model loads on first use)."""
    return AnswerGenerator(
        model_name=model, max_new_tokens=max_new_tokens,
        max_context_chars=max_context_chars, max_passages=max_passages)


class RagCLI:
    """Commands: index, update, search, search_dataset, answer,
    answer_dataset, evaluate, serve."""

    def index(
        self,
        max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
        raw_dir: str = str(DEFAULT_RAW_DIR),
        processed_dir: str = str(DEFAULT_PROCESSED_DIR),
        semantic: bool = False,
    ) -> None:
        """Ingest the corpus and build the index.

        ``--semantic`` also builds the dense (MiniLM) index (bonus).
        """
        try:
            indexer = Indexer(Path(raw_dir), Path(processed_dir),
                              max_chunk_size)
            count = indexer.build_search_index(semantic=bool(semantic))
        except (ValueError, OSError, RuntimeError) as exc:
            _fail(str(exc))
        print(f"Ingestion complete! Indexed {count} chunks under "
              f"{processed_dir}/")
        if semantic:
            print("Semantic index built (use --mode semantic or hybrid).")

    def update(
        self,
        max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
        raw_dir: str = str(DEFAULT_RAW_DIR),
        processed_dir: str = str(DEFAULT_PROCESSED_DIR),
        semantic: Optional[bool] = None,
    ) -> None:
        """Incremental indexing: re-index only new/changed/deleted files.

        Falls back to a full build if there is no index yet. The dense
        index is kept in sync if it exists (``--semantic`` creates it).
        """
        try:
            report = Indexer(
                Path(raw_dir), Path(processed_dir), max_chunk_size
            ).update_search_index(semantic=semantic)
        except (ValueError, OSError, RuntimeError) as exc:
            _fail(str(exc))
        if report.rebuilt:
            print(f"No usable index: full build, {report.total_chunks} "
                  f"chunks under {processed_dir}/")
            return
        print(f"Update complete in {report.seconds:.2f}s: "
              f"{report.added} added, {report.modified} modified, "
              f"{report.deleted} deleted, {report.unchanged} unchanged "
              f"files -> {report.total_chunks} chunks.")

    def search(
        self,
        query: str,
        k: int = 10,
        processed_dir: str = str(DEFAULT_PROCESSED_DIR),
        mode: str = DEFAULT_MODE,
        use_cache: bool = False,
        semantic_weight: float = HYBRID_SEMANTIC_WEIGHT,
    ) -> None:
        """Print the top-k sources for a single query.

        ``--mode`` is bm25 (default), semantic or hybrid; ``--use_cache``
        enables the persistent query cache and the fast index snapshot;
        ``--semantic_weight`` (hybrid only) weighs the dense ranking.
        """
        k = _check_k(k)
        query = str(query)
        if not query.strip():
            _fail("the query must not be empty")
        try:
            retriever = Retriever(Path(processed_dir), mode=mode,
                                  use_cache=bool(use_cache),
                                  semantic_weight=semantic_weight)
            sources = retriever.search(query, k)
            retriever.save_query_cache()
        except (ValueError, OSError, RuntimeError) as exc:
            _fail(str(exc))
        if not sources:
            print("No results found.")
        for s in sources:
            print(f"{s.file_path} "
                  f"[{s.first_character_index}:{s.last_character_index}]")

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 10,
        save_directory: str = DEFAULT_SEARCH_DIR,
        processed_dir: str = str(DEFAULT_PROCESSED_DIR),
        mode: str = DEFAULT_MODE,
        use_cache: bool = False,
        semantic_weight: float = HYBRID_SEMANTIC_WEIGHT,
    ) -> None:
        """Search every question of a dataset and save the results."""
        k = _check_k(k)
        try:
            dataset = load_dataset(Path(dataset_path))
            retriever = Retriever(Path(processed_dir), mode=mode,
                                  use_cache=bool(use_cache),
                                  semantic_weight=semantic_weight)
            retriever.load_search_index()
            results = [
                MinimalSearchResults(
                    question_id=q.question_id,
                    question=q.question,
                    retrieved_sources=retriever.search(q.question, k),
                )
                for q in tqdm(dataset.rag_questions, desc="Searching",
                              unit="question")
            ]
            retriever.save_query_cache()
            out_path = save_model(
                StudentSearchResults(search_results=results, k=k),
                Path(save_directory), Path(dataset_path).name,
            )
        except (ValueError, OSError, RuntimeError) as exc:
            _fail(str(exc))
        print(f"Saved student_search_results to {out_path}")

    def answer(
        self,
        query: str,
        k: int = 5,
        processed_dir: str = str(DEFAULT_PROCESSED_DIR),
        mode: str = DEFAULT_MODE,
        use_cache: bool = False,
        semantic_weight: float = HYBRID_SEMANTIC_WEIGHT,
        model: str = DEFAULT_MODEL,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        max_passages: int = DEFAULT_MAX_CONTEXT_PASSAGES,
    ) -> None:
        """Answer a single query using the retrieved context."""
        k = _check_k(k)
        query = str(query)
        if not query.strip():
            _fail("the query must not be empty")
        try:
            retriever = Retriever(Path(processed_dir), mode=mode,
                                  use_cache=bool(use_cache),
                                  semantic_weight=semantic_weight)
            sources = retriever.search(query, k)
            retriever.save_query_cache()
            generator = _make_generator(
                model, max_new_tokens, max_context_chars, max_passages)
            text = generator.answer(
                query, passages_for(sources, TextReader()))
        except (ValueError, OSError, RuntimeError) as exc:
            _fail(str(exc))
        print(f"Answer:\n{text}\n\nSources:")
        for s in sources:
            print(f"  {s.file_path} "
                  f"[{s.first_character_index}:{s.last_character_index}]")

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = DEFAULT_ANSWER_DIR,
        model: str = DEFAULT_MODEL,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        max_passages: int = DEFAULT_MAX_CONTEXT_PASSAGES,
    ) -> None:
        """Generate answers for a saved ``StudentSearchResults`` file."""
        try:
            results = load_student_results(
                Path(student_search_results_path))
            print(f"Loaded {len(results.search_results)} questions")
            generator = _make_generator(
                model, max_new_tokens, max_context_chars, max_passages)
            answered = answer_results(results, generator)
            out_path = save_model(
                answered, Path(save_directory),
                Path(student_search_results_path).name)
        except (ValueError, OSError, RuntimeError) as exc:
            _fail(str(exc))
        print(f"Saved student_search_results_and_answer to {out_path}")

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        """Print recall@k against a ground-truth (answered) dataset."""
        try:
            results = load_student_results(Path(student_search_results_path))
            truth = load_dataset(Path(dataset_path))
            scores = recall_at_k(results, truth)
        except (ValueError, OSError) as exc:
            _fail(str(exc))
        print("Evaluation Results")
        print("=" * 40)
        print(" ".join(f"Recall@{k}: {v:.3f}" for k, v in scores.items()))

    def serve(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        processed_dir: str = str(DEFAULT_PROCESSED_DIR),
        mode: str = DEFAULT_MODE,
        use_cache: bool = True,
        semantic_weight: float = HYBRID_SEMANTIC_WEIGHT,
    ) -> None:
        """Start the local HTTP API (/health, /search, /answer)."""
        if isinstance(port, bool) or not isinstance(port, int) \
                or not 0 <= port <= 65535:
            _fail(f"port must be an integer in [0, 65535], got {port!r}")
        try:
            service = RagService(Path(processed_dir), default_mode=mode,
                                 use_cache=bool(use_cache),
                                 semantic_weight=semantic_weight)
            serve(service, str(host), port)
        except (ValueError, OSError, RuntimeError) as exc:
            _fail(str(exc))
