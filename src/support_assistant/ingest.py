"""Document loading and chunking for the knowledge base."""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass


@dataclass
class Chunk:
    id: int
    text: str
    source: str
    title: str = ""


def load_documents(kb_dir: str) -> list[dict]:
    """Read every ``*.md`` file under ``kb_dir`` (recursively)."""
    docs: list[dict] = []
    pattern = os.path.join(kb_dir, "**", "*.md")
    for path in sorted(glob.glob(pattern, recursive=True)):
        with open(path, encoding="utf-8") as fh:
            docs.append({"source": os.path.basename(path), "text": fh.read()})
    return docs


def chunk_text(text: str, max_chars: int = 700, overlap: int = 120) -> list[str]:
    """Greedy paragraph packing into ~``max_chars`` chunks with hard-split fallback.

    Splits on blank lines (markdown paragraphs/sections), packs consecutive
    paragraphs up to ``max_chars``, and hard-splits any single paragraph that is
    longer than ``max_chars`` (carrying ``overlap`` chars across the boundary).
    """
    if overlap >= max_chars:
        raise ValueError("overlap must be smaller than max_chars")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if not current:
            current = para
        elif len(current) + len(para) + 1 <= max_chars:
            current = f"{current}\n{para}"
        else:
            chunks.append(current)
            current = para
        while len(current) > max_chars:
            chunks.append(current[:max_chars])
            current = current[max_chars - overlap:]
    if current:
        chunks.append(current)
    return [c.strip() for c in chunks if c.strip()]


def build_chunks(kb_dir: str, max_chars: int = 700, overlap: int = 120) -> list[Chunk]:
    """Load all docs and flatten them into an ordered list of :class:`Chunk`."""
    chunks: list[Chunk] = []
    cid = 0
    for doc in load_documents(kb_dir):
        title_match = re.search(r"^#\s+(.+)$", doc["text"], re.MULTILINE)
        title = title_match.group(1).strip() if title_match else doc["source"]
        for piece in chunk_text(doc["text"], max_chars, overlap):
            chunks.append(Chunk(id=cid, text=piece, source=doc["source"], title=title))
            cid += 1
    return chunks
