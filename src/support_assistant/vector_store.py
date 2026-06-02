"""Cosine-similarity vector store with graceful degradation.

Uses FAISS (``IndexFlatIP``) when installed for speed; otherwise falls back to a
NumPy matrix with the identical interface. Vectors are expected to be L2-normalized
so inner product == cosine similarity.
"""
from __future__ import annotations

import numpy as np


class VectorStore:
    def __init__(self, dim: int) -> None:
        self.dim = int(dim)
        self._matrix: np.ndarray | None = None
        try:
            import faiss  # type: ignore

            self.index = faiss.IndexFlatIP(self.dim)
        except Exception:
            self.index = None

    @property
    def backend(self) -> str:
        return "faiss" if self.index is not None else "numpy"

    @property
    def size(self) -> int:
        if self.index is not None:
            return int(self.index.ntotal)
        return 0 if self._matrix is None else int(self._matrix.shape[0])

    def add(self, vectors: np.ndarray) -> None:
        vectors = np.ascontiguousarray(np.asarray(vectors, dtype="float32"))
        if self.index is not None:
            self.index.add(vectors)
        elif self._matrix is None:
            self._matrix = vectors
        else:
            self._matrix = np.vstack([self._matrix, vectors])

    def search(self, query: np.ndarray, k: int):
        query = np.ascontiguousarray(np.asarray(query, dtype="float32")).reshape(1, -1)
        if self.index is not None:
            scores, idx = self.index.search(query, k)
            return scores[0], idx[0]
        if self._matrix is None:
            return np.array([]), np.array([], dtype=int)
        sims = self._matrix @ query[0]
        k = min(k, sims.shape[0])
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return sims[top], top
