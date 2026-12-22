"""Corpus ingestion: files -> chunks -> BM25 (+ optional dense) index."""
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Set

import numpy as np
from tqdm import tqdm

from .bm25 import BM25Index
from .chunking import chunk_markdown, chunk_python
from .config import (
    BM25_FILE, CHUNKS_FILE, DEFAULT_MAX_CHUNK_SIZE, DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR, EMBEDDINGS_FILE, EMBEDDINGS_META_FILE,
    HARD_MAX_CHUNK_SIZE, IGNORED_DIRS, MANIFEST_FILE, META_FILE,
    MARKDOWN_SUFFIXES, PYTHON_SUFFIXES,
)
from .corpus import read_text
from .embeddings import (
    Embedder, EmbeddingIndex, SentenceEmbedder,
    encode_batches,
)
from .models import Chunk
from .tokenizer import tokenize

SUPPORTED_SUFFIXES = PYTHON_SUFFIXES | MARKDOWN_SUFFIXES
PATH_WEIGHT = 3

Manifest = Dict[str, Any]


class UpdateReport(NamedTuple):
    """What an incremental update did."""

    added: int
    modified: int
    deleted: int
    unchanged: int
    total_chunks: int
    rebuilt: bool
    seconds: float


def _sha1(text: str) -> str:
    """Content fingerprint of a decoded file."""
    return hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()


def _write_text_safely(path: Path, text: str) -> None:
    """Write ``text`` through a temp file so readers never see a half file."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


class Indexer:
    """Chunk the corpus and persist a searchable index."""

    def __init__(
        self,
        raw_dir: Path = DEFAULT_RAW_DIR,
        processed_dir: Path = DEFAULT_PROCESSED_DIR,
        max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
        embedder: Optional[Embedder] = None,
    ) -> None:
        """Initialize the indexer."""
        if type(max_chunk_size) is not int:
            raise ValueError("Chunk size must be an integer")

        if not 200 <= max_chunk_size <= HARD_MAX_CHUNK_SIZE:
            raise ValueError("Chunk size must be between 200 and 2000")

        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        self.max_chunk_size = max_chunk_size
        self.embedder = embedder

    def collect_files(self) -> List[Path]:
        """List every .py / .md file under the raw directory."""
        if not self.raw_dir.is_dir():
            raise FileNotFoundError(
                f"Corpus directory not found: {self.raw_dir}"
            )
        files: List[Path] = []
        for dirpath, dirnames, filenames in os.walk(self.raw_dir):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
            for name in sorted(filenames):
                if Path(name).suffix in SUPPORTED_SUFFIXES:
                    files.append(Path(dirpath) / name)
        return files

    def _split_file_into_chunks(self, path: Path, text: str) -> List[Chunk]:
        """Cut already-read ``text`` with the right strategy."""
        if path.suffix in PYTHON_SUFFIXES:
            spans = chunk_python(text, self.max_chunk_size)
        else:
            spans = chunk_markdown(text, self.max_chunk_size)
        file_path = path.as_posix()
        return [
            Chunk(chunk_id=-1, file_path=file_path,
                  first_character_index=s, last_character_index=e,
                  text=text[s:e])
            for s, e in spans
        ]

    def build_search_tokens(self, chunk: Chunk) -> List[str]:
        """Searchable tokens: path tokens (boosted) + content tokens.

        The path (below ``raw/``) is repeated ``PATH_WEIGHT`` times so a
        question naming a module or class matches its files.
        """
        try:
            rel = Path(chunk.file_path).relative_to(self.raw_dir).as_posix()
        except ValueError:
            rel = chunk.file_path
        return tokenize(rel) * PATH_WEIGHT + tokenize(chunk.text)

    def embedding_text(self, chunk: Chunk) -> str:
        """Text embedded for the semantic index (path + content)."""
        try:
            rel = Path(chunk.file_path).relative_to(self.raw_dir).as_posix()
        except ValueError:
            rel = chunk.file_path
        return f"{rel}\n{chunk.text}"

    def _get_embedder(self) -> Embedder:
        """The configured embedder (MiniLM on CPU by default)."""
        if self.embedder is None:
            self.embedder = SentenceEmbedder()
        return self.embedder

    def _save_search_index(
        self,
        chunks: List[Chunk],
        index: BM25Index,
        manifest_files: Dict[str, Dict[str, Any]],
        num_files: int,
        started: float,
        embeddings: Optional[EmbeddingIndex] = None,
    ) -> None:
        """Write chunks, BM25, optional dense index, meta and manifest."""

        self.processed_dir.mkdir(parents=True, exist_ok=True)

        path = self.processed_dir / CHUNKS_FILE
        _write_text_safely(
            path,
            "".join(c.model_dump_json() + "\n" for c in chunks)
        )

        path = self.processed_dir / BM25_FILE
        index.save_bm25_index(path.with_name(path.name + ".tmp"))
        os.replace(path.with_name(path.name + ".tmp"), path)

        if embeddings is not None:
            embeddings.save_embedding_index(self.processed_dir)

        meta = {
            "max_chunk_size": self.max_chunk_size,
            "num_files": num_files,
            "num_chunks": len(chunks),
            "build_seconds": round(time.perf_counter() - started, 2),
            "semantic": EmbeddingIndex.exists(self.processed_dir),
        }

        _write_text_safely(
            self.processed_dir / META_FILE,
            json.dumps(meta, indent=2)
        )

        manifest = {
            "max_chunk_size": self.max_chunk_size,
            "files": manifest_files,
        }

        _write_text_safely(
            self.processed_dir / MANIFEST_FILE,
            json.dumps(manifest)
        )

    def build_search_index(self, semantic: bool = False) -> int:
        """Run the full ingestion and return the number of chunks.

        Args:
            semantic: also build the dense (embedding) index (bonus).

        Raises:
            FileNotFoundError: if the corpus directory is missing.
            ValueError: if nothing indexable was found.
            EmbeddingError: if ``semantic`` and the model cannot load.
        """
        start = time.perf_counter()
        files = self.collect_files()
        chunks: List[Chunk] = []
        manifest_files: Dict[str, Dict[str, Any]] = {}
        for path in tqdm(files, desc="Chunking", unit="file"):
            try:
                text = read_text(path)
                new_chunks = self._split_file_into_chunks(path, text)

                st = path.stat()
                entry = {
                    "size": st.st_size,
                    "mtime_ns": st.st_mtime_ns,
                    "sha1": _sha1(text),
                    "chunks": len(new_chunks)
                }
            except OSError:
                raise OSError(f"can't read this file : {path}")

            manifest_files[path.as_posix()] = entry
            for chunk in new_chunks:
                chunk.chunk_id = len(chunks)
                chunks.append(chunk)
        if not chunks:
            raise ValueError(f"No indexable files found in {self.raw_dir}")

        tokenized = [
            self.build_search_tokens(c)
            for c in tqdm(chunks, desc="Tokenizing", unit="chunk")
        ]
        index = BM25Index()
        index.build(tokenized)

        semantic_index: Optional[EmbeddingIndex] = None
        if semantic:
            embedder = self._get_embedder()
            matrix = encode_batches(
                embedder, [self.embedding_text(c) for c in chunks])
            semantic_index = EmbeddingIndex(matrix, embedder.name)
        elif EmbeddingIndex.exists(self.processed_dir):
            for file_name in (EMBEDDINGS_FILE, EMBEDDINGS_META_FILE):
                (self.processed_dir / file_name).unlink(missing_ok=True)
        self._save_search_index(chunks, index, manifest_files,
                                len(files), start, semantic_index)
        return len(chunks)

    def _load_manifest(self) -> Optional[Manifest]:
        """Read the manifest written by the last build/update."""
        try:
            with open(self.processed_dir / MANIFEST_FILE,
                      encoding="utf-8") as fh:
                data: Manifest = json.load(fh)
            if (isinstance(data, dict)
                    and isinstance(data.get("files"), dict)
                    and isinstance(data.get("max_chunk_size"), int)):
                return data
        except (OSError, ValueError):
            pass
        return None

    def _load_indexed_chunks(self) -> List[Chunk]:
        """Load the chunks of the current index."""
        with open(self.processed_dir / CHUNKS_FILE,
                  encoding="utf-8") as fh:
            return [Chunk.model_validate_json(line)
                    for line in fh if line.strip()]

    def update_search_index(
        self, semantic: Optional[bool] = None
    ) -> UpdateReport:
        """Bring the index up to date, re-indexing only changed files.

        Files are compared with the manifest (size + mtime first, then a
        content hash). Only added/modified files are re-read, re-chunked,
        re-tokenized (and re-embedded); deleted and modified files are
        removed from the BM25 postings and the embedding matrix in
        place. A full rebuild happens only when there is no usable
        index yet or ``max_chunk_size`` changed.

        Args:
            semantic: ``None`` keeps the dense index in sync only if one
                exists; ``True`` also creates it when missing.

        Raises:
            FileNotFoundError: if the corpus directory is missing.
            ValueError: if nothing indexable was found.
        """
        start = time.perf_counter()
        manifest = self._load_manifest()
        usable = (
            manifest is not None
            and manifest["max_chunk_size"] == self.max_chunk_size
            and (self.processed_dir / CHUNKS_FILE).is_file()
            and (self.processed_dir / BM25_FILE).is_file()
        )
        if not usable or manifest is None:
            total = self.build_search_index(semantic=bool(semantic))
            return UpdateReport(total, 0, 0, 0, total, True,
                                time.perf_counter() - start)

        old_files: Dict[str, Dict[str, Any]] = manifest["files"]
        current = {self.display_path(p): p for p in self.collect_files()}
        new_files: Dict[str, Dict[str, Any]] = {}
        new_chunks: List[Chunk] = []
        added: List[str] = []
        modified: List[str] = []
        unchanged = 0
        for rel, path in tqdm(current.items(), desc="Scanning",
                              unit="file"):
            entry = old_files.get(rel)
            try:
                st = path.stat()
                if (entry is not None and entry["size"] == st.st_size
                        and entry["mtime_ns"] == st.st_mtime_ns):
                    new_files[rel] = entry
                    unchanged += 1
                    continue
                text = read_text(path)
            except OSError:
                continue
            sha = _sha1(text)
            if entry is not None and entry["sha1"] == sha:
                new_files[rel] = dict(entry, size=st.st_size,
                                      mtime_ns=st.st_mtime_ns)
                unchanged += 1
                continue
            chunks = self._split_file_into_chunks(path, text)
            new_files[rel] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns,
                              "sha1": sha, "chunks": len(chunks)}
            (modified if entry is not None else added).append(rel)
            new_chunks.extend(chunks)
        deleted = sorted(set(old_files) - set(new_files))

        if not (added or modified or deleted):
            if new_files != old_files:
                _write_text_safely(
                    self.processed_dir / MANIFEST_FILE,
                    json.dumps({"max_chunk_size": self.max_chunk_size,
                                "files": new_files}))

            if semantic and not EmbeddingIndex.exists(self.processed_dir):
                old_chunks = self._load_indexed_chunks()
                dense = self._update_dense(
                    semantic, old_chunks, [], [], old_chunks)
                if dense is not None:
                    dense.save_embedding_index(self.processed_dir)
                    meta_path = self.processed_dir / META_FILE
                    meta = json.loads(
                        meta_path.read_text(encoding="utf-8"))
                    meta["semantic"] = True
                    _write_text_safely(
                        meta_path, json.dumps(meta, indent=2))

            total = sum(int(e["chunks"]) for e in new_files.values())
            return UpdateReport(0, 0, 0, unchanged, total, False,
                                time.perf_counter() - start)

        stale: Set[str] = set(deleted) | set(modified)
        try:
            old_chunks = self._load_indexed_chunks()
            index = BM25Index.load_bm25_index(
                self.processed_dir / BM25_FILE)
            in_sync = int(index.doc_len.size) == len(old_chunks)
        except (ValueError, OSError):
            in_sync = False
        if not in_sync:
            total = self.build_search_index(semantic=bool(semantic))
            return UpdateReport(total, 0, 0, 0, total, True,
                                time.perf_counter() - start)

        removed_ids = [i for i, c in enumerate(old_chunks)
                       if c.file_path in stale]
        kept = [c for c in old_chunks if c.file_path not in stale]
        tokenized = [self.build_search_tokens(c) for c in tqdm(
            new_chunks, desc="Tokenizing", unit="chunk")]
        index.update_bm25_search_index(removed_ids, tokenized)
        all_chunks = kept + new_chunks
        for i, chunk in enumerate(all_chunks):
            chunk.chunk_id = i

        if not all_chunks:
            for name in (EMBEDDINGS_FILE, EMBEDDINGS_META_FILE):
                (self.processed_dir / name).unlink(missing_ok=True)
            self._save_search_index(
                [], index, new_files, len(new_files), start)
            return UpdateReport(len(added), len(modified), len(deleted),
                                unchanged, 0, False,
                                time.perf_counter() - start)

        dense = self._update_dense(
            semantic, old_chunks, removed_ids, new_chunks, all_chunks)
        self._save_search_index(all_chunks, index, new_files,
                                len(new_files), start, dense)
        return UpdateReport(len(added), len(modified), len(deleted),
                            unchanged, len(all_chunks), False,
                            time.perf_counter() - start)

    def _update_dense(
        self,
        semantic: Optional[bool],
        old_chunks: List[Chunk],
        removed_ids: List[int],
        new_chunks: List[Chunk],
        all_chunks: List[Chunk],
    ) -> Optional[EmbeddingIndex]:
        """Keep the embedding matrix aligned with the updated chunks.

        Only the new chunks are embedded; rows of removed chunks are
        dropped. Returns ``None`` when there is no dense index to keep.
        """
        exists = EmbeddingIndex.exists(self.processed_dir)
        if not exists and not semantic:
            return None
        embedder = self._get_embedder()
        old: Optional[EmbeddingIndex] = None
        if exists:
            try:
                old = EmbeddingIndex.load_embedding_index(
                    self.processed_dir, expected_rows=len(old_chunks))
            except ValueError:
                old = None
        if old is not None and old.model_name != embedder.name:
            old = None

        if old is None:
            matrix = encode_batches(
                embedder, [self.embedding_text(c) for c in all_chunks])
            return EmbeddingIndex(matrix, embedder.name)
        keep = np.ones(len(old_chunks), dtype=bool)
        keep[np.array(removed_ids, dtype=np.int64)] = False
        matrix = old.matrix[keep]
        if new_chunks:
            fresh = encode_batches(
                embedder, [self.embedding_text(c) for c in new_chunks])
            matrix = np.vstack([matrix, fresh]).astype(np.float32)
        return EmbeddingIndex(matrix, old.model_name)
