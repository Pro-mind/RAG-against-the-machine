"""Caching: persistent query-result cache and a fast index snapshot."""
import hashlib
import json
import os
import pickle
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .bm25 import BM25Index
from .config import (
    BM25_FILE, CACHE_DIRNAME, CHUNKS_FILE, EMBEDDINGS_FILE,
    QUERY_CACHE_FILE, QUERY_CACHE_MAX_ENTRIES, SNAPSHOT_FILE,
)
from .models import MinimalSource

ChunkMeta = Tuple[str, int, int]


_RANKING_MODULES = ("bm25.py", "tokenizer.py", "retriever.py",
                    "embeddings.py", "config.py")


def code_fingerprint() -> str:
    """Hash of the source of the ranking-related modules."""
    digest = hashlib.sha1()
    here = Path(__file__).resolve().parent
    for name in _RANKING_MODULES:
        try:
            digest.update((here / name).read_bytes())
        except OSError:
            digest.update(name.encode())
    return digest.hexdigest()


def _stat_stamp(path: Path) -> str:
    """``size:mtime_ns`` of a file, or ``missing``."""
    try:
        st = path.stat()
    except OSError:
        return "missing"
    return f"{st.st_size}:{st.st_mtime_ns}"


def index_fingerprint(processed_dir: Path) -> str:
    """Identify the exact index + ranking code a cached value belongs to."""
    parts = [code_fingerprint()] + [
        _stat_stamp(processed_dir / name)
        for name in (CHUNKS_FILE, BM25_FILE, EMBEDDINGS_FILE)
    ]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()


def cache_dir(processed_dir: Path) -> Path:
    """Where cache files live (inside the git-ignored processed dir)."""
    return processed_dir / CACHE_DIRNAME


def _safe_write(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` without ever leaving a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


class QueryCache:
    """LRU cache of ``(mode, k, query) -> sources``, persisted as JSON.

    Every entry is tied to an index fingerprint: if the index or the
    ranking code changes, the whole file is silently discarded. The
    cache can never raise: a corrupted file just means an empty cache.
    """

    def __init__(
        self, path: Path, fingerprint: str,
        max_entries: int = QUERY_CACHE_MAX_ENTRIES,
    ) -> None:
        """Load ``path`` if it matches ``fingerprint``."""
        self.path = path
        self.fingerprint = fingerprint
        self.max_entries = max_entries
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()
        self._dirty = False
        self._entries: "OrderedDict[str, List[List[Any]]]" = OrderedDict()
        self._load_cache()

    @classmethod
    def for_index(cls, processed_dir: Path) -> "QueryCache":
        """Cache bound to the index currently in ``processed_dir``."""
        return cls(cache_dir(processed_dir) / QUERY_CACHE_FILE,
                   index_fingerprint(processed_dir))

    @staticmethod
    def create_cache_key(mode: str, k: int, query: str) -> str:
        """Stable key; whitespace differences do not matter."""
        norm = " ".join(query.split())
        return hashlib.sha1(f"{mode}\0{k}\0{norm}".encode()).hexdigest()

    def _load_cache(self) -> None:
        """Read the cache file, ignoring anything invalid."""
        try:
            with open(self.path, encoding="utf-8") as fh:
                data = json.load(fh)
            if data.get("fingerprint") != self.fingerprint:
                return
            for key, rows in data["entries"].items():
                self._entries[str(key)] = [list(r) for r in rows]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            self._entries.clear()

    def get_cached_result(self, key: str) -> Optional[List[MinimalSource]]:
        """Cached sources for ``key`` or ``None``."""
        with self._lock:
            rows = self._entries.get(key)
            if rows is None:
                self.misses += 1
                return None
            try:
                sources = [MinimalSource(
                    file_path=r[0], first_character_index=r[1],
                    last_character_index=r[2]) for r in rows]
            except (ValueError, IndexError, TypeError):
                del self._entries[key]
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return sources

    def put(self, key: str, sources: Sequence[MinimalSource]) -> None:
        """Store ``sources`` (evicting the oldest entries when full)."""
        with self._lock:
            self._entries[key] = [
                [s.file_path, s.first_character_index,
                 s.last_character_index] for s in sources]
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
            self._dirty = True

    def save_cache(self) -> None:
        """Persist new entries (best effort: errors are swallowed)."""
        with self._lock:
            if not self._dirty:
                return
            payload = json.dumps({
                "fingerprint": self.fingerprint,
                "entries": self._entries,
            }).encode("utf-8")
            try:
                _safe_write(self.path, payload)
                self._dirty = False
            except OSError:
                pass


def _snapshot_stamp(processed_dir: Path) -> str:
    """Stamp that must match for a snapshot to be reusable."""
    return hashlib.sha1("|".join([
        code_fingerprint(),
        _stat_stamp(processed_dir / CHUNKS_FILE),
        _stat_stamp(processed_dir / BM25_FILE),
    ]).encode()).hexdigest()


def save_snapshot(
    processed_dir: Path, chunks: Sequence[ChunkMeta], bm25: BM25Index,
) -> None:
    """Write a compact, fast-to-load copy of the index (best effort).

    The snapshot keeps chunk *locations* and the BM25 postings as a few
    large arrays, but not the chunk text: loading it skips the JSON
    parsing and the pydantic validation of ~14k chunks and the creation
    of ~100k small numpy arrays.
    """
    state = {
        "stamp": _snapshot_stamp(processed_dir),
        "chunks": list(chunks),
        "bm25": bm25.index_to_arrays(),
    }
    try:
        _safe_write(
            cache_dir(processed_dir) / SNAPSHOT_FILE,
            pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL),
        )
    except OSError:
        pass


def load_snapshot(
    processed_dir: Path,
) -> Optional[Tuple[List[ChunkMeta], BM25Index]]:
    """Load the snapshot if it exists and still matches the index."""
    path = cache_dir(processed_dir) / SNAPSHOT_FILE
    try:
        with open(path, "rb") as fh:
            state: Dict[str, Any] = pickle.load(fh)
        if state.get("stamp") != _snapshot_stamp(processed_dir):
            return None
        chunks: List[ChunkMeta] = [
            (str(p), int(a), int(b)) for p, a, b in state["chunks"]]
        return chunks, BM25Index.index_from_arrays(state["bm25"])
    except (OSError, pickle.UnpicklingError, EOFError, KeyError,
            ValueError, TypeError, AttributeError):
        return None
