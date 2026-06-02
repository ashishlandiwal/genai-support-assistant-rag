from support_assistant import config
from support_assistant.ingest import build_chunks, chunk_text


def test_chunk_text_respects_max_chars():
    text = "\n\n".join(f"Paragraph number {i}. " * 20 for i in range(10))
    chunks = chunk_text(text, max_chars=300, overlap=50)
    assert chunks, "expected at least one chunk"
    assert all(len(c) <= 300 for c in chunks)
    assert all(c.strip() for c in chunks)


def test_chunk_text_rejects_bad_overlap():
    import pytest

    with pytest.raises(ValueError):
        chunk_text("hello", max_chars=100, overlap=100)


def test_build_chunks_over_real_kb():
    chunks = build_chunks(config.kb_dir())
    assert len(chunks) > 0
    # ids are contiguous and unique
    assert [c.id for c in chunks] == list(range(len(chunks)))
    # every chunk is attributed to a markdown source file
    assert all(c.source.endswith(".md") for c in chunks)
    assert all(c.text.strip() for c in chunks)
