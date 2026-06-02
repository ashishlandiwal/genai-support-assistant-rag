from support_assistant.embeddings import TfidfEmbeddings
from support_assistant.ingest import Chunk
from support_assistant.retriever import Retriever

CHUNKS = [
    Chunk(0, "Reset your password using the emailed reset link valid for 60 minutes.", "account.md"),
    Chunk(1, "We accept Visa, Mastercard, American Express, and PayPal.", "billing.md"),
    Chunk(2, "The Pro plan includes two terabytes of storage for twelve dollars.", "plans.md"),
    Chunk(3, "Upload large files via the chunked upload API with parts.", "api.md"),
]


def _retriever():
    return Retriever(CHUNKS, TfidfEmbeddings())


def test_retrieves_relevant_chunk_first():
    r = _retriever()
    results = r.search("how do I reset my password", k=2)
    assert results
    assert results[0].chunk.source == "account.md"
    assert results[0].score > 0


def test_rerank_returns_at_most_k():
    r = _retriever()
    results = r.search("do you accept Visa or PayPal", k=2, rerank=True)
    assert len(results) <= 2
    assert results[0].chunk.source == "billing.md"
