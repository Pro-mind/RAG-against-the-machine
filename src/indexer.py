"""Corpus ingestion: files -> chunks -> BM25 (+ optional dense) index."""
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional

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
    EmbeddingIndex, SentenceEmbedder,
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


def _content_hash(text: str) -> str:
    """Generate a fingerprint of file content."""
    return hashlib.sha1(text.encode()).hexdigest()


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
        embedder: Optional[SentenceEmbedder] = None,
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
        """Split a file into chunks using its file type."""
        if path.suffix in PYTHON_SUFFIXES:
            spans = chunk_python(text, self.max_chunk_size)
        else:
            spans = chunk_markdown(text, self.max_chunk_size)
        file_path = path.as_posix()
        return [
            Chunk(chunk_id=-1, file_path=file_path,
                  first_character_index=start, last_character_index=end,
                  text=text[start:end])
            for start, end in spans
        ]

    def build_search_tokens(self, chunk: Chunk) -> list[str]:
        """Tokenize the chunk content and boost its file path."""
        path = Path(chunk.file_path)

        if path.is_relative_to(self.raw_dir):
            path = path.relative_to(self.raw_dir)

        return tokenize(path.as_posix()) * PATH_WEIGHT + tokenize(chunk.text)


    def embedding_text(self, chunk: Chunk) -> str:
        """Prepare text for semantic embeddings."""
        path = Path(chunk.file_path)

        if path.is_relative_to(self.raw_dir):
            path = path.relative_to(self.raw_dir)

        return f"{path.as_posix()}\n{chunk.text}"

    def _get_embedder(self) -> SentenceEmbedder:
        """The configured embedder (MiniLM on CPU by default)."""
        if self.embedder is None:
            self.embedder = SentenceEmbedder()
        return self.embedder

    def _save_search_index(
        self,
        chunks: list[Chunk],
        index: BM25Index,
        manifest_files: dict[str, dict[str, Any]],
        num_files: int,
        started: float,
        embeddings: Optional[EmbeddingIndex] = None,
    ) -> None:
        """Save the lexical and semantic indexes and their metadata."""
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        chunks_text = "".join(
            chunk.model_dump_json() + "\n"
            for chunk in chunks
        )
        _write_text_safely(
            self.processed_dir / CHUNKS_FILE,
            chunks_text
        )

        path = self.processed_dir / BM25_FILE
        tmp = path.with_name(path.name + ".tmp")

        try:
            index.save_bm25_index(tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

        if embeddings is not None:
            embeddings.save_embedding_index(self.processed_dir)

        meta = {
            "max_chunk_size": self.max_chunk_size,
            "num_files": num_files,
            "num_chunks": len(chunks),
            "build_seconds": round(time.perf_counter() - started, 2),
            "semantic": EmbeddingIndex.exists(self.processed_dir),
        }

        manifest = {
            "max_chunk_size": self.max_chunk_size,
            "files": manifest_files,
        }

        _write_text_safely(
            self.processed_dir / META_FILE,
            json.dumps(meta, indent=4)
        )

        _write_text_safely(
            self.processed_dir / MANIFEST_FILE,
            json.dumps(manifest)
        )

    def build_search_index(self, semantic: bool = False) -> int:
        """Build and save the complete search index."""
        start = time.perf_counter()
        files = self.collect_files()
        chunks: list[Chunk] = []
        manifest_files: dict[str, dict[str, Any]] = {}

        for path in tqdm(files, desc="Chunking", unit="file"):
            try:
                text = read_text(path)
                new_chunks = self._split_file_into_chunks(path, text)
                st = path.stat()
            except OSError as exc:
                raise OSError(f"Cannot read file: {path}") from exc

            manifest_files[path.as_posix()] = {
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "sha1": _content_hash(text),
                "chunks": len(new_chunks)
            }

            for chunk in new_chunks:
                chunk.chunk_id = len(chunks)
                chunks.append(chunk)

        if not chunks:
            raise ValueError(
                f"No indexable files found in {self.raw_dir}"
            )

        tokenized = [
            self.build_search_tokens(chunk)
            for chunk in tqdm(chunks, desc="Tokenizing", unit="chunk")
        ]

        index = BM25Index()
        index.build(tokenized)

        semantic_index: Optional[EmbeddingIndex] = None

        if semantic:
            embedder = self._get_embedder()
            matrix = encode_batches(
                embedder,
                [self.embedding_text(chunk) for chunk in chunks]
            )
            semantic_index = EmbeddingIndex(matrix, embedder.name)
        else:
            for file_name in (EMBEDDINGS_FILE, EMBEDDINGS_META_FILE):
                (self.processed_dir / file_name).unlink(missing_ok=True)

        self._save_search_index(
            chunks,
            index,
            manifest_files,
            len(files),
            start,
            semantic_index
        )

        return len(chunks)

    def _load_manifest(self) -> Optional[Manifest]:
        """Load and validate the previous index manifest."""
        try:
            path = self.processed_dir / MANIFEST_FILE
            data = json.loads(path.read_text(encoding="utf-8"))

            if not isinstance(data, dict):
                return None

            if not isinstance(data.get("files"), dict):
                return None

            if type(data.get("max_chunk_size")) is not int:
                return None

            return data

        except (OSError, ValueError):
            return None

    def _load_indexed_chunks(self) -> List[Chunk]:
        """Load the chunks of the current index."""
        with open(self.processed_dir / CHUNKS_FILE,
                  encoding="utf-8") as f:
            return [Chunk.model_validate_json(line)
                    for line in f if line.strip()]

    def update_search_index(self, semantic: bool | None = None) -> UpdateReport:
        """Update the index by re-indexing changed files."""
        start = time.perf_counter()
        if semantic is None:
            semantic = EmbeddingIndex.exists(self.processed_dir)

        manifest = self._load_manifest()

        if (
            manifest is None
            or manifest["max_chunk_size"] != self.max_chunk_size
            or not (self.processed_dir / CHUNKS_FILE).is_file()
            or not (self.processed_dir / BM25_FILE).is_file()):

            total = self.build_search_index(semantic)
            end = time.perf_counter()
            return UpdateReport(0, 0, 0, 0, total, True, end - start)

        old_files = manifest["files"]

        new_files: dict[str, dict[str, Any]] = {}
        new_chunks: list[Chunk] = []

        added: list[str] = []
        modified: list[str] = []
        unchanged = 0
        files = self.collect_files()
        for path in tqdm(files,desc="Scanning",unit="file"):
            file_path = path.as_posix()
            entry = old_files.get(file_path)

            try:
                st = path.stat()

                if (
                    entry is not None
                    and entry["size"] == st.st_size
                    and entry["mtime_ns"] == st.st_mtime_ns
                ):
                    new_files[file_path] = entry
                    unchanged += 1
                    continue

                text = read_text(path)

            except OSError as exc:
                raise OSError(f"Cannot read file: {path}") from exc

            content_hash = _content_hash(text)

            if entry is not None and entry["sha1"] == content_hash:
                new_files[file_path] = {
                    **entry,
                    "size": st.st_size,
                    "mtime_ns": st.st_mtime_ns
                }

                unchanged += 1
                continue

            chunks = self._split_file_into_chunks(path, text)

            new_files[file_path] = {
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "sha1": content_hash,
                "chunks": len(chunks)
            }

            if entry is None:
                added.append(file_path)
            else:
                modified.append(file_path)

            new_chunks.extend(chunks)

        deleted = sorted(set(old_files) - set(new_files))

        if not (added or modified or deleted):
            if new_files != old_files:
                _write_text_safely(
                    self.processed_dir / MANIFEST_FILE,
                    json.dumps({
                        "max_chunk_size": self.max_chunk_size,
                        "files": new_files
                    })
                )

            total = sum(entry["chunks"] for entry in new_files.values())

            if semantic and total and not EmbeddingIndex.exists(
                self.processed_dir
            ):
                old_chunks = self._load_indexed_chunks()

                dense = self._update_embedding_index(
                    len(old_chunks), [], [], old_chunks
                )

                dense.save_embedding_index(self.processed_dir)

            elif not semantic:
                for name in (EMBEDDINGS_FILE, EMBEDDINGS_META_FILE):
                    (self.processed_dir / name).unlink(missing_ok=True)

            meta_path = self.processed_dir / META_FILE
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

            semantic_exists = EmbeddingIndex.exists(self.processed_dir)

            if meta["semantic"] != semantic_exists:
                meta["semantic"] = semantic_exists
                _write_text_safely(
                    meta_path, json.dumps(meta, indent=4)
                )

            return UpdateReport(
                0, 0, 0, unchanged, total, False,
                time.perf_counter() - start
            )

        outdated_files = set(deleted) | set(modified)

        try:
            old_chunks = self._load_indexed_chunks()

            index = BM25Index.load_bm25_index(
                self.processed_dir / BM25_FILE
            )

            if len(index.doc_len) != len(old_chunks):
                raise ValueError

        except (ValueError, OSError):
            total = self.build_search_index(semantic)

            return UpdateReport(
                len(added), len(modified), len(deleted),
                unchanged, total, True,
                time.perf_counter() - start
            )

        removed_ids: list[int] = []
        kept_chunks: list[Chunk] = []

        for i, chunk in enumerate(old_chunks):

            if chunk.file_path in outdated_files:
                removed_ids.append(i)
            else:
                kept_chunks.append(chunk)

        tokenized = [
            self.build_search_tokens(chunk)
            for chunk in tqdm(
                new_chunks, desc="Tokenizing", unit="chunk"
            )
        ]

        index.update_bm25_search_index(removed_ids, tokenized)

        all_chunks = kept_chunks + new_chunks

        for i, chunk in enumerate(all_chunks):
            chunk.chunk_id = i

        dense: EmbeddingIndex | None = None

        if not all_chunks or not semantic:
            for name in (EMBEDDINGS_FILE, EMBEDDINGS_META_FILE):
                (self.processed_dir / name).unlink(missing_ok=True)
        else:
            dense = self._update_embedding_index(
                len(old_chunks), removed_ids, new_chunks, all_chunks
            )

        self._save_search_index(
            all_chunks, index, new_files,
            len(new_files), start, dense
        )

        return UpdateReport(
            len(added), len(modified), len(deleted),
            unchanged, len(all_chunks), False,
            time.perf_counter() - start
        )

    def _update_embedding_index(
        self,
        old_chunk_count: int,
        removed_ids: list[int],
        new_chunks: list[Chunk],
        all_chunks: list[Chunk],
    ) -> EmbeddingIndex:
        """Update embeddings while preserving unchanged vectors."""
        embedder = self._get_embedder()
        old_index: EmbeddingIndex | None = None

        if EmbeddingIndex.exists(self.processed_dir):
            try:
                old_index = EmbeddingIndex.load_embedding_index(
                    self.processed_dir, old_chunk_count
                )
            except ValueError:
                old_index = None

        if old_index is not None and old_index.model_name != embedder.name:
            old_index = None

        if old_index is None:
            matrix = encode_batches(
                embedder,
                [self.embedding_text(chunk) for chunk in all_chunks]
            )
            return EmbeddingIndex(matrix, embedder.name)

        keep = np.ones(old_chunk_count, dtype=bool)
        keep[removed_ids] = False
        matrix = old_index.matrix[keep]

        if new_chunks:
            new_embeddings = encode_batches(
                embedder,
                [self.embedding_text(chunk) for chunk in new_chunks]
            )

            matrix = np.vstack([matrix, new_embeddings])

        return EmbeddingIndex(matrix, embedder.name)
