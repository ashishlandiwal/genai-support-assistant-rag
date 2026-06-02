"""Dense retrieval with an optional hybrid (vector + lexical) re-ranking pass."""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .embeddings import BaseEmbeddings
from .ingest import Chunk
from .vector_store import VectorStore

_TOKEN_RE = re.compile(r"\w+")


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


class Retriever:
    """Embeds the corpus once, then answers nearest-neighbour queries.

    ``rerank=True`` blends the vector score with lexical overlap (a lightweight
    hybrid retrieval technique) and re-sorts — useful when pure vector scores are
    close together.
    """

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embeddings: BaseEmbeddings,
        store: VectorStore | None = None,
    ) -> None:
        self.chunks = list(chunks)
        self.embeddings = embeddings
        corpus = [c.text for c in self.chunks]
        self.embeddings.fit(corpus)
        vectors = self.embeddings.encode(corpus)
        self.store = store or VectorStore(dim=vectors.shape[1])
        self.store.add(vectors)

    def search(self, query: str, k: int = 4, rerank: bool = False) -> list[RetrievedChunk]:
        query_vec = self.embeddings.encode([query])[0]
        # When re-ranking, pull a wider candidate set first.
        fetch_k = min(len(self.chunks), k * 3) if rerank else k
        scores, idx = self.store.search(query_vec, fetch_k)

        results: list[RetrievedChunk] = []
        for score, i in zip(scores, idx, strict=False):
            i = int(i)
            if i < 0:
                continue
            results.append(RetrievedChunk(chunk=self.chunks[i], score=float(score)))

        if rerank and results:
            q_tokens = _tokens(query)
            denom = len(q_tokens) or 1
            for rc in results:
                overlap = len(q_tokens & _tokens(rc.chunk.text)) / denom
                rc.score = 0.7 * rc.score + 0.3 * overlap
            results.sort(key=lambda rc: rc.score, reverse=True)

        return results[:k]
