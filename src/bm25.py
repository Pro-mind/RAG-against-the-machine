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
        """Store the BM25 hyper-parameters."""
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
        n = int(self.doc_len.size)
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
        k = min(k, n)
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]

    def update_bm25_search_index(
        self,
        removed: Sequence[int],
        new_docs: Sequence[Sequence[str]],
    ) -> None:
        """Remove documents and append new ones without a full rebuild.

        Surviving documents are renumbered contiguously (as if the
        removed ones never existed) and ``new_docs`` take the last ids,
        so the result is equivalent to a fresh :meth:`build` over
        ``[kept docs] + new_docs``. Only the postings are touched: no
        document is re-tokenized.

        Args:
            removed: ids (in the current numbering) of documents to drop.
            new_docs: tokenized documents to append.
        """
        n_old = int(self.doc_len.size)
        keep = np.ones(n_old, dtype=bool)
        valid = [d for d in set(removed) if 0 <= d < n_old]
        if valid:
            keep[np.array(valid, dtype=np.int64)] = False
        remap = (np.cumsum(keep, dtype=np.int64) - 1).astype(np.int32)
        n_kept = int(keep.sum())

        add_ids: Dict[str, List[int]] = defaultdict(list)
        add_tfs: Dict[str, List[int]] = defaultdict(list)
        new_len = np.zeros(len(new_docs), dtype=np.float32)
        for j, tokens in enumerate(new_docs):
            new_len[j] = len(tokens)
            for term, count in Counter(tokens).items():
                add_ids[term].append(n_kept + j)
                add_tfs[term].append(count)

        postings: Dict[str, Posting] = {}
        for term, (old_ids, old_tf) in self.postings.items():
            if valid:
                mask = keep[old_ids]
                old_ids, old_tf = remap[old_ids[mask]], old_tf[mask]
            if term in add_ids:
                old_ids = np.concatenate(
                    [old_ids, np.array(add_ids[term], dtype=np.int32)])
                old_tf = np.concatenate(
                    [old_tf, np.array(add_tfs[term], dtype=np.float32)])
            if old_ids.size:
                postings[term] = (old_ids, old_tf)
        for term in add_ids:
            if term not in self.postings:
                postings[term] = (
                    np.array(add_ids[term], dtype=np.int32),
                    np.array(add_tfs[term], dtype=np.float32),
                )

        self.doc_len = np.concatenate([self.doc_len[keep], new_len])
        n = int(self.doc_len.size)
        self.avg_len = (float(self.doc_len.mean())
                        if n and self.doc_len.any() else 1.0)
        self.postings = postings
        self.idf = {
            t: math.log(1.0 + (n - len(p[0]) + 0.5) / (len(p[0]) + 0.5))
            for t, p in postings.items()
        }

    def index_to_arrays(self) -> Dict[str, Any]:
        """Flatten the postings into a few big arrays (fast to reload).

        Returns a dict with ``terms``, ``offsets``, ``ids``, ``tfs`` (a
        CSR-like layout) plus the scalar statistics.
        """
        terms = list(self.postings)
        sizes = np.array([self.postings[t][0].size for t in terms],
                         dtype=np.int64)
        offsets = np.zeros(len(terms) + 1, dtype=np.int64)
        np.cumsum(sizes, out=offsets[1:])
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
