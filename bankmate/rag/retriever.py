"""Query-time retrieval with a relevance threshold."""

from dataclasses import dataclass

from langchain_core.embeddings import Embeddings

from bankmate.rag.store import ScoredChunk, VectorStore


@dataclass
class Retriever:
    store: VectorStore
    embeddings: Embeddings
    top_k: int = 4
    min_score: float = 0.55

    def retrieve(self, query: str) -> list[ScoredChunk]:
        """Return the most similar chunks, dropping ones below ``min_score``.

        Returning nothing is a feature: the knowledge agent then says it doesn't know
        instead of answering from the model's own (possibly wrong) memory.
        """
        hits = self.store.search(self.embeddings.embed_query(query), self.top_k)
        return [h for h in hits if h.score >= self.min_score]
