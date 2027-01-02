"""Semantic (dense) retrieval: sentence embeddings + cosine similarity."""
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray
from tqdm import tqdm

from .config import EMBEDDING_MODEL, EMBEDDINGS_FILE, EMBEDDINGS_META_FILE

Matrix = NDArray[np.float32]


class SentenceEmbedder:
    """Lightweight CPU embedder (default: all-MiniLM-L6-v2).

    The model is loaded lazily on the first call so that commands which
    do not need it (``index`` without ``--semantic``, BM25 search) never
    import torch.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL,
                 batch_size: int = 64) -> None:
        """Remember the model name; nothing is loaded yet."""
        self.name = model_name
        self.batch_size = batch_size
        self._model: Any = None

    def _load_embedding_model(self) -> Any:
        """Load the embedding model only when needed."""
        if self._model is None:
            try:

                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.name, device="cpu")

            except Exception as exc:
                raise RuntimeError(
                    f"Cannot load embedding model: {exc}"
                ) from exc

        return self._model

    def encode(self, texts: Sequence[str]) -> Matrix:
        """Generate normalized float32 embedding vectors."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        model = self._load_embedding_model()

        try:
            vectors = model.encode(
                list(texts),
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as exc:
            raise RuntimeError(f"Embedding failed: {exc}") from exc

        return np.asarray(vectors, dtype=np.float32)


def encode_batches(embedder: SentenceEmbedder,texts: Sequence[str]) -> Matrix:
    """Generate embeddings in groups with a progress bar."""
    parts: list[Matrix] = []
    slab = 512
    n = len(texts)
    for start in tqdm(range(0, n, slab), desc="Embedding", unit="slab"):
        parts.append(embedder.encode(texts[start:start + slab]))

    if not parts:
        return np.zeros((0, 0), dtype=np.float32)

    return np.vstack(parts)


class EmbeddingIndex:
    """A dense matrix whose row ``i`` embeds chunk ``i``."""

    def __init__(self, matrix: Matrix, model_name: str) -> None:
        """Wrap a ``(n_chunks, dim)`` matrix of normalised vectors."""
        self.matrix = matrix
        self.model_name = model_name

    def search(
        self, query_vector: Matrix, k: int
    ) -> list[tuple[int, float]]:
        """Return the top-k chunks ranked by cosine similarity."""
        if k <= 0 or len(self.matrix) == 0:
            return []

        if query_vector.shape != (self.matrix.shape[1],):
            raise ValueError("Query and index dimensions do not match")

        scores = self.matrix @ query_vector
        top = np.argsort(-scores)[:k]

        return [(int(i), float(scores[i])) for i in top]

    def save_embedding_index(self, directory: Path) -> None:
        """Save the embedding matrix and model name."""
        directory.mkdir(parents=True, exist_ok=True)

        tmp = directory / ("tmp_" + EMBEDDINGS_FILE)

        try:
            np.save(tmp, self.matrix)
            tmp.replace(directory / EMBEDDINGS_FILE)
        finally:
            tmp.unlink(missing_ok=True)

        with open(directory / EMBEDDINGS_META_FILE, "w",
                encoding="utf-8") as file:
            json.dump({"model": self.model_name}, file, indent=4)

    @staticmethod
    def exists(directory: Path) -> bool:
        """Check whether both embedding files exist."""
        return ((directory / EMBEDDINGS_FILE).is_file()
                and (directory / EMBEDDINGS_META_FILE).is_file())

    @classmethod
    def load_embedding_index(
        cls, directory: Path, expected_rows: int | None = None
    ) -> "EmbeddingIndex":
        """Load and validate the saved embedding index."""
        if not cls.exists(directory):
            raise FileNotFoundError("Semantic index does not exist")

        try:
            with open(directory / EMBEDDINGS_META_FILE,
                    encoding="utf-8") as file:
                meta = json.load(file)

            matrix = np.load(directory / EMBEDDINGS_FILE)

        except (OSError, ValueError, EOFError) as exc:
            raise ValueError("Corrupted semantic index") from exc

        if not isinstance(meta, dict):
            raise ValueError("Invalid embedding metadata")

        model_name = meta.get("model")

        if not isinstance(model_name, str) or not model_name:
            raise ValueError("Invalid embedding model name")

        if not isinstance(matrix, np.ndarray) or matrix.ndim != 2:
            raise ValueError("Invalid embedding matrix")

        if expected_rows is not None and matrix.shape[0] != expected_rows:
            raise ValueError("Embedding rows do not match indexed chunks")

        if matrix.dtype != np.float32:
            raise ValueError("Invalid embedding data type")

        return cls(matrix, model_name)
