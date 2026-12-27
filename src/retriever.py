"""Load the persisted index and answer top-k queries.

Three retrieval modes are available:

* ``bm25``     - lexical Okapi BM25 (the mandatory method, the default),
* ``semantic`` - dense sentence embeddings + cosine similarity (bonus),
* ``hybrid``   - Reciprocal Rank Fusion of both rankings (bonus).
"""
import json
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

from .bm25 import BM25Index
from .cache import QueryCache, load_index_cache, save_index_cache
from .config import (
    BM25_FILE, CHUNKS_FILE, DEFAULT_MODE, DEFAULT_PROCESSED_DIR,
    HYBRID_POOL, HYBRID_SEMANTIC_WEIGHT, RETRIEVAL_MODES, RRF_K,
)
from .embeddings import (
    Embedder, EmbeddingIndex, SentenceEmbedder,
)
from .models import MinimalSource
from .tokenizer import tokenize

ChunkMeta = Tuple[str, int, int]


class Retriever:
    """Top-k retrieval over the chunks saved by the Indexer."""

    def __init__(
        self,
        processed_dir: Path = DEFAULT_PROCESSED_DIR,
        mode: str = DEFAULT_MODE,
        use_cache: bool = False,
        embedder: Optional[Embedder] = None,
        semantic_weight: float = HYBRID_SEMANTIC_WEIGHT,
    ) -> None:
        """Check that the index exists; the heavy loading is lazy.

        Args:
            processed_dir: directory written by the ``index`` command.
            mode: ``bm25`` (default), ``semantic`` or ``hybrid``.
            use_cache: use the persistent query cache and the fast index
                snapshot (bonus). Results are identical, only faster.
            embedder: custom query embedder (default: MiniLM on CPU).
            semantic_weight: weight of the semantic ranking in the
                ``hybrid`` fusion (the lexical ranking has weight 1).
                Below 1 favours BM25; 0 gives back the BM25 order.

        Raises:
            ValueError: unknown mode or negative / non-finite weight.
            FileNotFoundError: the index (or the semantic index for the
                ``semantic``/``hybrid`` modes) has not been built yet.
        """
        if mode not in RETRIEVAL_MODES:
            raise ValueError(
                f"mode must be one of {', '.join(RETRIEVAL_MODES)}, "
                f"got {mode!r}")
        if (isinstance(semantic_weight, bool)
                or not isinstance(semantic_weight, (int, float))
                or not 0 <= semantic_weight < float("inf")):
            raise ValueError(
                f"semantic_weight must be a number >= 0, "
                f"got {semantic_weight!r}")
        self.semantic_weight = float(semantic_weight)
        self.processed_dir = processed_dir
        self.mode = mode
        self.use_cache = use_cache
        self._embedder = embedder
        if (not (processed_dir / CHUNKS_FILE).is_file()
                or not (processed_dir / BM25_FILE).is_file()):
            raise FileNotFoundError(
                f"No index found in {processed_dir}. "
                f"Run the `index` command first.")
        if mode != "bm25" and not EmbeddingIndex.exists(processed_dir):
            raise FileNotFoundError(
                f"No semantic index in {processed_dir}. "
                f"Run `index --semantic` first.")
        self._meta: Optional[List[ChunkMeta]] = None
        self._bm25: Optional[BM25Index] = None
        self._dense: Optional[EmbeddingIndex] = None
        self._cache: Optional[QueryCache] = (
            QueryCache.for_index(processed_dir) if use_cache else None)

    def load_search_index(self) -> None:
        """Load the index into memory (idempotent).

        Raises:
            ValueError: if the index files are corrupted.
        """
        if self._meta is None:
            self._load_bm25_index()
        if self.mode != "bm25" and self._dense is None:
            assert self._meta is not None
            self._dense = EmbeddingIndex.load_embedding_index(
                self.processed_dir, expected_rows=len(self._meta))

    def _load_bm25_index(self) -> None:
        """Load chunk locations and the BM25 index (snapshot if cached)."""
        if self.use_cache:
            snap = load_index_cache(self.processed_dir)
            if snap is not None:
                self._meta, self._bm25 = snap
                return
        chunks_path = self.processed_dir / CHUNKS_FILE
        try:
            meta: List[ChunkMeta] = []
            with open(chunks_path, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    meta.append((row["file_path"],
                                 int(row["first_character_index"]),
                                 int(row["last_character_index"])))
            bm25 = BM25Index.load_bm25_index(self.processed_dir / BM25_FILE)
        except (pickle.UnpicklingError, EOFError, KeyError, TypeError,
                AttributeError, IndexError, ValueError) as exc:
            raise ValueError(
                f"Corrupted index in {self.processed_dir}: "
                f"re-run `index`.") from exc
        if len(bm25.doc_len) != len(meta):
            raise ValueError(
                f"Inconsistent index in {self.processed_dir}: "
                f"re-run `index`.")
        self._meta, self._bm25 = meta, bm25
        if self.use_cache:
            save_index_cache(self.processed_dir, meta, bm25)

    @property
    def num_chunks(self) -> int:
        """Number of indexed chunks (loads the index if needed)."""
        self.load_search_index()
        assert self._meta is not None
        return len(self._meta)

    def _bm25_rank(self, query: str, k: int) -> List[Tuple[int, float]]:
        """Lexical ranking as ``(chunk_id, score)``."""
        tokens = tokenize(query)
        if not tokens or self._bm25 is None:
            return []
        return self._bm25.search(tokens, k)

    def _semantic_rank(self, query: str, k: int) -> List[Tuple[int, float]]:
        """Dense ranking as ``(chunk_id, cosine)``."""
        if self._dense is None:
            return []
        if self._embedder is None:
            self._embedder = SentenceEmbedder()
        vector = self._embedder.encode([query])[0]
        return self._dense.search(vector, k)

    def _rank(self, query: str, k: int) -> List[Tuple[int, float]]:
        """Top-k ``(chunk_id, score)`` for the configured mode."""
        if k <= 0 or not query.strip():
            return []
        self.load_search_index()
        if self.mode == "bm25":
            return self._bm25_rank(query, k)
        if self.mode == "semantic":
            return self._semantic_rank(query, k)
        pool = max(k, HYBRID_POOL)
        lexical = [i for i, _ in self._bm25_rank(query, pool)]
        if self.semantic_weight == 0:
            return self._bm25_rank(query, k)
        semantic = [i for i, _ in self._semantic_rank(query, pool)]
        scores: dict[int, float] = {}
        if RRF_K < 0 :
            raise ValueError(f"RRF_K must be positive got : {RRF_K}")
        for ranking, weight in (
            (lexical, 1.0), (semantic, self.semantic_weight)
        ):
            for rank, chunk_id in enumerate(ranking, start=1):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + (
                    weight / (RRF_K + rank))
        return sorted(
            scores.items(), key=lambda item: (-item[1], item[0])
        )[:k]

    def _get_chunk_source(self, chunk_id: int) -> MinimalSource:
        """Location of chunk ``chunk_id``."""
        assert self._meta is not None
        path, first, last = self._meta[chunk_id]
        return MinimalSource(file_path=path, first_character_index=first,
                             last_character_index=last)

    def search_with_info(
        self, query: str, k: int
    ) -> Tuple[List[MinimalSource], bool]:
        """Top-k sources and whether they came from the query cache."""
        if k <= 0 or not query.strip():
            return [], False
        label = (f"hybrid:{self.semantic_weight}"
                 if self.mode == "hybrid" else self.mode)
        key = QueryCache.create_cache_key(label, k, query)
        if self._cache is not None:
            hit = self._cache.get_cached_result(key)
            if hit is not None:
                return hit, True
        sources = [self._get_chunk_source(i) for i, _ in self._rank(query, k)]
        if self._cache is not None:
            self._cache.put(key, sources)
        return sources, False

    def search(self, query: str, k: int) -> List[MinimalSource]:
        """Return the top-k sources (path + character range)."""
        return self.search_with_info(query, k)[0]

    def save_query_cache(self) -> None:
        """Persist the query cache (no-op when caching is disabled)."""
        if self._cache is not None:
            self._cache.save_cache()
