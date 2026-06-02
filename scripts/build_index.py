#!/usr/bin/env python3
"""Build the retrieval index from the knowledge base and print diagnostics.

This validates that ingestion, embedding, and indexing all work end-to-end and
reports which backends are active. Run it after editing the knowledge base.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from support_assistant import build_agent  # noqa: E402


def main() -> None:
    agent = build_agent()
    retriever = agent.retriever
    print("Knowledge base indexed successfully.")
    print(f"  chunks         : {len(retriever.chunks)}")
    print(f"  embeddings     : {type(retriever.embeddings).__name__} (dim={retriever.embeddings.dim})")
    print(f"  vector store   : {retriever.store.backend} ({retriever.store.size} vectors)")
    print(f"  llm backend    : {agent.llm.name}")
    sources = sorted({c.source for c in retriever.chunks})
    print(f"  source docs    : {', '.join(sources)}")


if __name__ == "__main__":
    main()
