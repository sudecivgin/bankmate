"""Load markdown documents, split them into section-aware chunks and index them."""

import re
from pathlib import Path

from langchain_core.embeddings import Embeddings

from bankmate.rag.store import Chunk, VectorStore

MAX_CHUNK_CHARS = 1200


def _parse_front_matter(raw: str, fallback_title: str) -> tuple[str, str]:
    match = re.match(r"^---\s*\ntitle:\s*(.+?)\s*\n---\s*\n", raw)
    if match:
        return match.group(1), raw[match.end():]
    return fallback_title, raw


def split_markdown(doc_id: str, raw: str) -> list[Chunk]:
    """One chunk per ``##`` section (long sections are split on paragraph boundaries).

    Section-aware chunking keeps each fee / rule together with its heading, which makes
    retrieval precise and lets the assistant cite "Document › Section".
    """
    title, body = _parse_front_matter(raw, doc_id.replace("-", " ").title())
    chunks: list[Chunk] = []
    for block in re.split(r"(?m)^##\s+", body):
        block = block.strip()
        if not block or block.startswith(">"):
            continue  # skip the disclaimer quote before the first section
        heading, _, content = block.partition("\n")
        content = content.strip()
        if not content:
            continue
        parts, current = [], ""
        for para in content.split("\n"):
            if current and len(current) + len(para) > MAX_CHUNK_CHARS:
                parts.append(current)
                current = ""
            current = f"{current}\n{para}".strip()
        parts.append(current)
        for i, part in enumerate(parts):
            chunk_id = f"{doc_id}#{len(chunks)}" if i == 0 else f"{doc_id}#{len(chunks)}-{i}"
            # The heading is prepended so the embedding "knows" what the section is about.
            chunks.append(Chunk(chunk_id, doc_id, title, heading.strip(), f"{heading.strip()}\n{part}"))
    return chunks


def load_docs(docs_dir: str | Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        chunks.extend(split_markdown(path.stem, path.read_text(encoding="utf-8")))
    return chunks


def ingest(store: VectorStore, embeddings: Embeddings, docs_dir: str | Path) -> int:
    chunks = load_docs(docs_dir)
    if not chunks:
        return 0
    vectors = embeddings.embed_documents([c.content for c in chunks])
    store.upsert(chunks, vectors)
    return len(chunks)
