"""Persistent query and index caching."""

import hashlib
import json
import pickle
import threading
import tempfile

from collections import OrderedDict
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from .bm25 import BM25Index
from .config import (
    BM25_FILE, CACHE_DIRNAME, CHUNKS_FILE, EMBEDDINGS_FILE,
    QUERY_CACHE_FILE, QUERY_CACHE_MAX_ENTRIES, INDEX_CACHE_FILE,
)
from .models import MinimalSource


ChunkMeta = Tuple[str, int, int]

_RANKING_MODULES = (
    "bm25.py",
    "tokenizer.py",
    "retriever.py",
    "embeddings.py",
    "config.py",
)


def code_fingerprint() -> str:
    """Hash the source code of ranking-related modules."""
    digest = hashlib.sha1()
    here = Path(__file__).resolve().parent

    for name in _RANKING_MODULES:
        try:
            digest.update((here / name).read_bytes())
        except OSError:
            digest.update(name.encode())

    return digest.hexdigest()


def _get_file_signature(path: Path) -> str:
    """Return the file size and modification time."""
    try:
        st = path.stat()
    except OSError:
        return "missing"

    return f"{st.st_size}:{st.st_mtime_ns}"


def index_fingerprint(processed_dir: Path) -> str:
    """Identify the current index and ranking code."""
    parts = [code_fingerprint()] + [
        _get_file_signature(processed_dir / name)
        for name in (CHUNKS_FILE, BM25_FILE, EMBEDDINGS_FILE)
    ]

    return hashlib.sha1("|".join(parts).encode()).hexdigest()


def cache_dir(processed_dir: Path) -> Path:
    """Return the cache directory."""
    return processed_dir / CACHE_DIRNAME


def _write_file_safely(path: Path, data: Any) -> None:
    """Write JSON or pickle data without partial destination files."""
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.suffix not in (".json", ".pkl"):
        raise ValueError("Unsupported cache file format")

    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False
    ) as fh:
        tmp = Path(fh.name)

    try:
        if path.suffix == ".json":
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=4)
        else:
            with open(tmp, "wb") as fh:
                pickle.dump(
                    data, fh, protocol=pickle.HIGHEST_PROTOCOL
                )

        tmp.replace(path)

    finally:
        tmp.unlink(missing_ok=True)


class QueryCache:
    """Persistent LRU cache for query results."""

    def __init__(self, path: Path, fingerprint: str) -> None:
        """Initialize and load the query cache."""
        self.path = path
        self.fingerprint = fingerprint
        self.max_entries = QUERY_CACHE_MAX_ENTRIES

        if type(self.max_entries) is not int or self.max_entries <= 0:
            self.max_entries = 1

        self._lock = threading.Lock()
        self._needs_saving = False
        self._entries: OrderedDict[str, List[List[Any]]] = OrderedDict()

        self._load_query_cache()

    @classmethod
    def for_index(cls, processed_dir: Path) -> "QueryCache":
        """Create a query cache for the current index."""
        return cls(
            cache_dir(processed_dir) / QUERY_CACHE_FILE,
            index_fingerprint(processed_dir),
        )

    @staticmethod
    def create_cache_key(mode: str, k: int, query: str) -> str:
        """Create a key for a search request."""
        return f"{mode}:{k}:{query}"

    def _load_query_cache(self) -> None:
        """Load cached query results from disk."""
        try:
            with open(self.path, encoding="utf-8") as fh:
                data = json.load(fh)

            if not isinstance(data, dict):
                return

            if data.get("fingerprint") != self.fingerprint:
                return

            entries = data.get("entries")

            if not isinstance(entries, dict):
                return

            self._entries.update(entries)

            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
                self._needs_saving = True

        except (OSError, ValueError):
            self._entries.clear()

    def get_cached_result(
        self, key: str
    ) -> Optional[List[MinimalSource]]:
        """Return cached sources or None."""
        with self._lock:
            rows = self._entries.get(key)

            if rows is None:
                return None

            try:
                if not isinstance(rows, list):
                    raise ValueError("Invalid cached rows")

                sources = [
                    MinimalSource(
                        file_path=r[0],
                        first_character_index=r[1],
                        last_character_index=r[2],
                    )
                    for r in rows
                ]

            except (ValueError, IndexError, TypeError, KeyError):
                del self._entries[key]
                self._needs_saving = True
                return None

            self._entries.move_to_end(key)
            self._needs_saving = True

            return sources

    def put(
        self, key: str, sources: Sequence[MinimalSource]
    ) -> None:
        """Cache query results and remove the oldest entries."""
        with self._lock:
            self._entries[key] = [
                [s.file_path, s.first_character_index, s.last_character_index]
                for s in sources
            ]

            self._entries.move_to_end(key)

            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

            self._needs_saving = True

    def save_cache(self) -> None:
        """Save cached query results to disk."""
        with self._lock:
            if not self._needs_saving:
                return

            state = {
                "fingerprint": self.fingerprint,
                "entries": self._entries,
            }

            try:
                _write_file_safely(self.path, state)
                self._needs_saving = False
            except OSError:
                pass


def save_index_cache(
    processed_dir: Path,
    chunks: Sequence[ChunkMeta],
    bm25: BM25Index,
) -> None:
    """Save chunk locations and the BM25 index."""
    state = {
        "stamp": index_fingerprint(processed_dir),
        "chunks": list(chunks),
        "bm25": bm25,
    }

    try:
        _write_file_safely(
            cache_dir(processed_dir) / INDEX_CACHE_FILE,
            state,
        )
    except OSError:
        pass


def load_index_cache(
    processed_dir: Path,
) -> Optional[Tuple[List[ChunkMeta], BM25Index]]:
    """Load the cached index if it is still valid."""
    path = cache_dir(processed_dir) / INDEX_CACHE_FILE

    try:
        with open(path, "rb") as fh:
            state = pickle.load(fh)

        if not isinstance(state, dict):
            return None

        if state.get("stamp") != index_fingerprint(processed_dir):
            return None

        chunks = state.get("chunks")
        bm25 = state.get("bm25")

        if not isinstance(chunks, list):
            return None

        if not isinstance(bm25, BM25Index):
            return None

        return chunks, bm25

    except (OSError, pickle.UnpicklingError, EOFError,
            ValueError, TypeError, AttributeError, ImportError):
        return None
