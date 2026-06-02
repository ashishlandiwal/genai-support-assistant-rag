"""High-level wiring: knowledge base -> retriever -> agent."""
from __future__ import annotations

from . import config
from .agent import SupportAgent
from .embeddings import get_embeddings
from .ingest import build_chunks
from .llm import get_llm
from .retriever import Retriever


def build_agent(
    kb_dir: str | None = None,
    embeddings_backend: str | None = None,
    llm_backend: str | None = None,
    k: int | None = None,
) -> SupportAgent:
    """Construct a ready-to-use :class:`SupportAgent` from the knowledge base on disk."""
    kb = kb_dir or config.kb_dir()
    chunks = build_chunks(kb)
    if not chunks:
        raise RuntimeError(f"No knowledge-base documents found under: {kb}")
    retriever = Retriever(chunks, get_embeddings(embeddings_backend))
    return SupportAgent(retriever, get_llm(llm_backend), k=k or config.top_k())
