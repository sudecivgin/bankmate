"""Vector stores: pgvector for production, an in-memory store for local runs and tests."""

import json
import math
from dataclasses import dataclass
from typing import Protocol

from sqlalchemy import Engine, text


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    doc_title: str
    section: str
    content: str

    @property
    def source(self) -> str:
        return f"{self.doc_title} › {self.section}"


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float  # cosine similarity in [-1, 1]


class VectorStore(Protocol):
    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...
    def search(self, query_embedding: list[float], k: int) -> list[ScoredChunk]: ...
    def count(self) -> int: ...


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class InMemoryVectorStore:
    def __init__(self) -> None:
        self._items: dict[str, tuple[Chunk, list[float]]] = {}

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        for chunk, emb in zip(chunks, embeddings, strict=True):
            self._items[chunk.id] = (chunk, emb)

    def search(self, query_embedding: list[float], k: int) -> list[ScoredChunk]:
        scored = [ScoredChunk(c, _cosine(query_embedding, e)) for c, e in self._items.values()]
        return sorted(scored, key=lambda s: s.score, reverse=True)[:k]

    def count(self) -> int:
        return len(self._items)


class PgVectorStore:
    """Chunks stored in PostgreSQL with the pgvector extension and an HNSW cosine index."""

    def __init__(self, engine: Engine, dim: int) -> None:
        self.engine = engine
        self.dim = dim
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with self.engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.execute(text(f"""
                CREATE TABLE IF NOT EXISTS doc_chunks (
                    id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    doc_title TEXT NOT NULL,
                    section TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector({self.dim}) NOT NULL
                )"""))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS doc_chunks_embedding_idx "
                "ON doc_chunks USING hnsw (embedding vector_cosine_ops)"
            ))

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        rows = [
            {"id": c.id, "doc_id": c.doc_id, "doc_title": c.doc_title, "section": c.section,
             "content": c.content, "embedding": json.dumps(e)}
            for c, e in zip(chunks, embeddings, strict=True)
        ]
        with self.engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO doc_chunks (id, doc_id, doc_title, section, content, embedding)
                VALUES (:id, :doc_id, :doc_title, :section, :content, CAST(:embedding AS vector))
                ON CONFLICT (id) DO UPDATE SET content = EXCLUDED.content,
                    doc_title = EXCLUDED.doc_title, section = EXCLUDED.section,
                    embedding = EXCLUDED.embedding"""), rows)

    def search(self, query_embedding: list[float], k: int) -> list[ScoredChunk]:
        with self.engine.connect() as conn:
            rows = conn.execute(text("""
                SELECT id, doc_id, doc_title, section, content,
                       1 - (embedding <=> CAST(:q AS vector)) AS score
                FROM doc_chunks
                ORDER BY embedding <=> CAST(:q AS vector)
                LIMIT :k"""), {"q": json.dumps(query_embedding), "k": k}).all()
        return [ScoredChunk(Chunk(r.id, r.doc_id, r.doc_title, r.section, r.content), float(r.score))
                for r in rows]

    def count(self) -> int:
        with self.engine.connect() as conn:
            return int(conn.execute(text("SELECT count(*) FROM doc_chunks")).scalar_one())
