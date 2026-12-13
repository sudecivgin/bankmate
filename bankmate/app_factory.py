"""Wiring: builds the database, vector store, retriever and assistant from settings."""

import logging

from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select

from bankmate import models
from bankmate.agents.assistant import BankMateAssistant
from bankmate.agents.graph import build_graph
from bankmate.bank.seed import seed
from bankmate.config import Settings, get_settings
from bankmate.db import Base, get_engine, make_session_factory, session_scope
from bankmate.llm import get_chat_model, get_embeddings
from bankmate.rag.ingest import ingest
from bankmate.rag.retriever import Retriever
from bankmate.rag.store import InMemoryVectorStore, PgVectorStore

log = logging.getLogger("bankmate")


def build_retriever(settings: Settings | None = None, embeddings=None) -> Retriever:
    settings = settings or get_settings()
    embeddings = embeddings or get_embeddings(settings)
    if settings.vector_store == "pgvector":
        store = PgVectorStore(get_engine(settings.database_url), settings.embedding_dim)
    else:
        store = InMemoryVectorStore()
    if store.count() == 0:
        n = ingest(store, embeddings, settings.docs_dir)
        log.info("Indexed %d document chunks into %s store", n, settings.vector_store)
    return Retriever(store, embeddings, settings.retrieval_top_k, settings.retrieval_min_score)


def build_app_state(settings: Settings | None = None, llm=None, embeddings=None):
    """Returns (assistant, session_factory). Seeds demo data on first start."""
    settings = settings or get_settings()
    engine = get_engine(settings.database_url)
    Base.metadata.create_all(engine)
    session_factory = make_session_factory(engine)
    with session_scope(session_factory) as db:
        if db.scalars(select(models.Customer.id)).first() is None:
            seed(db)
            log.info("Seeded demo customers")

    retriever = build_retriever(settings, embeddings)
    # InMemorySaver keeps conversations per process; swap for PostgresSaver to persist them.
    graph = build_graph(llm or get_chat_model(settings), retriever, session_factory, InMemorySaver())
    return BankMateAssistant(graph), session_factory
