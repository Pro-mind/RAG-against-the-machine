"""A small BM25 inverted index backed by numpy."""

import math
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

Posting = Tuple[NDArray[np.int32], NDArray[np.float32]]


class BM25Index:
    """Okapi BM25 over pre-tokenized documents."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        """Initialize the BM25 index."""
        self.k1 = k1
        self.b = b
        self.postings: Dict[str, Posting] = {}
        self.idf: Dict[str, float] = {}
        self.doc_len: NDArray[np.float32] = np.zeros(0, dtype=np.float32)
        self.avg_len = 1.0

    def build(self, docs: Sequence[Sequence[str]]) -> None:
        """Build postings, idf and length statistics."""
        n = len(docs)
        ids: Dict[str, List[int]] = defaultdict(list)
        tfs: Dict[str, List[int]] = defaultdict(list)
        lengths = np.zeros(n, dtype=np.float32)
        for doc_id, tokens in enumerate(docs):
            lengths[doc_id] = len(tokens)
            for term, tf in Counter(tokens).items():
                ids[term].append(doc_id)
                tfs[term].append(tf)
        self.doc_len = lengths
        self.avg_len = float(lengths.mean()) if n and lengths.any() else 1.0
        self.postings = {
            t: (np.array(ids[t], dtype=np.int32),
                np.array(tfs[t], dtype=np.float32))
            for t in ids
        }
        self.idf = {
            t: math.log(1.0 + (n - len(ids[t]) + 0.5) / (len(ids[t]) + 0.5))
            for t in ids
        }

    def search(
        self, query_tokens: Sequence[str], k: int
    ) -> List[Tuple[int, float]]:
        """Return the top-k ``(doc_id, score)`` pairs, best first."""
        n = len(self.doc_len)
        if k <= 0 or n == 0:
            return []
        scores = np.zeros(n, dtype=np.float32)
        for term in set(query_tokens):
            posting = self.postings.get(term)
            if posting is None:
                continue
            doc_ids, tf = posting
            norm = self.k1 * (
                1.0 - self.b + self.b * self.doc_len[doc_ids] / self.avg_len
            )
            scores[doc_ids] += self.idf[term] * tf * (self.k1 + 1.0) / (
                tf + norm
            )
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]


    def update_bm25_search_index(
        self,
        removed: Sequence[int],
        new_docs: Sequence[Sequence[str]],
    ) -> None:
        """Remove deleted documents and index new documents."""
        n_old = len(self.doc_len)

        keep = np.ones(n_old, dtype=bool)
        valid = [d for d in removed if 0 <= d < n_old]
        keep[valid] = False

        remap = np.cumsum(keep, dtype=np.int32) - 1
        n_kept = int(keep.sum())

        additions: dict[str, tuple[list[int], list[int]]] = {}

        new_len = np.array(
            [len(tokens) for tokens in new_docs],
            dtype=np.float32
        )

        for doc_id, tokens in enumerate(new_docs, start=n_kept):
            for term, count in Counter(tokens).items():
                ids, tfs = additions.setdefault(term, ([], []))
                ids.append(doc_id)
                tfs.append(count)

        postings: dict[str, Posting] = {}

        for term in self.postings.keys() | additions.keys():
            if term in self.postings:
                ids, tfs = self.postings[term]

                mask = keep[ids]
                ids = remap[ids[mask]]
                tfs = tfs[mask]
            else:
                ids = np.array([], dtype=np.int32)
                tfs = np.array([], dtype=np.float32)

            if term in additions:
                new_ids, new_tfs = additions[term]

                ids = np.concatenate([
                    ids, np.array(new_ids, dtype=np.int32)
                ])
                tfs = np.concatenate([
                    tfs, np.array(new_tfs, dtype=np.float32)
                ])

            if len(ids) > 0:
                postings[term] = (ids, tfs)

        self.doc_len = np.concatenate([
            self.doc_len[keep], new_len
        ])

        n = len(self.doc_len)

        self.avg_len = (
            float(self.doc_len.mean())
            if n and self.doc_len.any()
            else 1.0
        )

        self.postings = postings
        self.idf = {}

        for term, (ids, _) in postings.items():
            df = len(ids)
            self.idf[term] = math.log(1 + (n - df + 0.5) / (df + 0.5))


    def index_to_arrays(self) -> Dict[str, Any]:
        """Flatten the postings into a few big arrays (fast to reload).

        Returns a dict with ``terms``, ``offsets``, ``ids``, ``tfs`` (a
        CSR-like layout) plus the scalar statistics.
        """
        terms = list(self.postings)
        sizes = [len(self.postings[t][0]) for t in terms]
        offsets = np.cumsum([0] + sizes, dtype=np.int64)
        ids = (np.concatenate([self.postings[t][0] for t in terms])
               if terms else np.zeros(0, dtype=np.int32))
        tfs = (np.concatenate([self.postings[t][1] for t in terms])
               if terms else np.zeros(0, dtype=np.float32))
        return {
            "k1": self.k1, "b": self.b, "terms": terms,
            "offsets": offsets, "ids": ids, "tfs": tfs,
            "idf": np.array([self.idf[t] for t in terms], dtype=np.float64),
            "doc_len": self.doc_len, "avg_len": self.avg_len,
        }

    @classmethod
    def index_from_arrays(cls, state: Dict[str, Any]) -> "BM25Index":
        """Rebuild an index from :meth:`to_arrays` output."""
        index = cls(state["k1"], state["b"])
        offsets = state["offsets"]
        ids, tfs = state["ids"], state["tfs"]
        idf = state["idf"]
        for i, term in enumerate(state["terms"]):
            lo, hi = int(offsets[i]), int(offsets[i + 1])
            index.postings[term] = (ids[lo:hi], tfs[lo:hi])
            index.idf[term] = float(idf[i])
        index.doc_len = state["doc_len"]
        index.avg_len = float(state["avg_len"])
        return index

    def save_bm25_index(self, path: Path) -> None:
        """Persist the index with pickle."""
        state: Dict[str, Any] = {
            "k1": self.k1, "b": self.b, "postings": self.postings,
            "idf": self.idf, "doc_len": self.doc_len,
            "avg_len": self.avg_len,
        }
        with open(path, "wb") as fh:
            pickle.dump(state, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load_bm25_index(cls, path: Path) -> "BM25Index":
        """Load an index saved with :meth:`save_bm25_index`."""
        try:
            with open(path, "rb") as fh:
                state: Dict[str, Any] = pickle.load(fh)
            index = cls(state["k1"], state["b"])
            index.postings = state["postings"]
            index.idf = state["idf"]
            index.doc_len = state["doc_len"]
            index.avg_len = state["avg_len"]
        except (pickle.UnpicklingError, EOFError, KeyError, TypeError,
                AttributeError, IndexError, ImportError) as exc:
            raise ValueError(
                f"Corrupted BM25 index {path}: re-run `index`.") from exc
        return index
