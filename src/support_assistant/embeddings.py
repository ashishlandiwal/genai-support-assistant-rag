"""Pluggable text embeddings.

Two backends, same interface, so the system runs anywhere:

* ``TfidfEmbeddings`` — TF-IDF + Truncated SVD (LSA). Pure scikit-learn, no model
  download, deterministic. This is the default and what CI uses.
* ``SbertEmbeddings`` — sentence-transformers (all-MiniLM-L6-v2). Higher quality
  semantic search; pulled in only when installed and selected.

Select with the ``EMBEDDINGS_BACKEND`` env var (``auto`` | ``tfidf`` | ``sbert``)
or by passing ``backend=`` to :func:`get_embeddings`.
"""
from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalize so that an inner product equals cosine similarity."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype("float32")


class BaseEmbeddings:
    dim: int = 0

    def fit(self, corpus: Sequence[str]) -> BaseEmbeddings:  # noqa: D401
        """Fit on the corpus if the backend is corpus-dependent (TF-IDF). No-op otherwise."""
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError


class TfidfEmbeddings(BaseEmbeddings):
    """Dependency-light, deterministic embeddings via TF-IDF + LSA."""

    def __init__(self, n_components: int = 256) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
        self.n_components = n_components
        self.svd = None
        self.dim = 0
        self._fitted = False

    def fit(self, corpus: Sequence[str]) -> TfidfEmbeddings:
        corpus = list(corpus)
        matrix = self.vectorizer.fit_transform(corpus)
        n_features = matrix.shape[1]
        # Apply SVD only when it actually reduces dimensionality and is well defined.
        max_comp = max(1, min(matrix.shape[0], n_features) - 1)
        comp = min(self.n_components, max_comp)
        if n_features > comp and matrix.shape[0] > 2:
            from sklearn.decomposition import TruncatedSVD

            self.svd = TruncatedSVD(n_components=comp, random_state=42)
            self.svd.fit(matrix)
            self.dim = comp
        else:
            self.svd = None
            self.dim = n_features
        self._fitted = True
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfEmbeddings.fit(corpus) must be called before encode().")
        matrix = self.vectorizer.transform(list(texts))
        dense = self.svd.transform(matrix) if self.svd is not None else matrix.toarray()
        return _l2_normalize(np.asarray(dense, dtype="float32"))


class SbertEmbeddings(BaseEmbeddings):
    """Semantic embeddings via sentence-transformers (optional dependency)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        emb = self.model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(emb, dtype="float32")


def get_embeddings(backend: str | None = None) -> BaseEmbeddings:
    """Factory. ``auto`` prefers SBERT when importable, else falls back to TF-IDF."""
    backend = (backend or os.getenv("EMBEDDINGS_BACKEND", "auto")).lower()
    if backend == "tfidf":
        return TfidfEmbeddings()
    if backend == "sbert":
        return SbertEmbeddings()
    # auto
    try:
        return SbertEmbeddings()
    except Exception:
        return TfidfEmbeddings()
