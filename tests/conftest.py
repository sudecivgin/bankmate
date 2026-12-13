from datetime import datetime

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from bankmate import models  # noqa: F401
from bankmate.agents.assistant import BankMateAssistant
from bankmate.agents.graph import build_graph
from bankmate.bank.seed import seed
from bankmate.db import Base, make_session_factory, session_scope
from bankmate.rag.ingest import ingest
from bankmate.rag.retriever import Retriever
from bankmate.rag.store import InMemoryVectorStore
from tests.fakes import HashEmbeddings, ScriptedChatModel

NOW = datetime(2026, 12, 10, 12, 0)


@pytest.fixture
def session_factory():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    factory = make_session_factory(engine)
    with session_scope(factory) as db:
        seed(db, n_customers=3, now=NOW)
    return factory


@pytest.fixture
def retriever():
    store = InMemoryVectorStore()
    embeddings = HashEmbeddings()
    ingest(store, embeddings, "data/docs")
    return Retriever(store, embeddings, top_k=3, min_score=0.2)


@pytest.fixture
def make_assistant(session_factory, retriever):
    def _make(script):
        llm = ScriptedChatModel(script=list(script), calls=[])
        graph = build_graph(llm, retriever, session_factory, InMemorySaver())
        return BankMateAssistant(graph), llm
    return _make
