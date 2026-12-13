"""FastAPI app: chat endpoints + a minimal web UI.

Demo note: the client picks ``customer_id`` from a list of fake customers. In a real
deployment the customer id comes from the authenticated session (e.g. a verified JWT),
never from the request body.
"""

import logging
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from bankmate import models
from bankmate.bank import service
from bankmate.db import session_scope

logging.basicConfig(level=logging.INFO)
WEB_DIR = Path(__file__).parent / "web"


class ChatRequest(BaseModel):
    customer_id: int
    message: str = Field(min_length=1, max_length=4000)
    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex, max_length=64)


class DecisionRequest(BaseModel):
    customer_id: int
    session_id: str = Field(max_length=64)
    approve: bool


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    route: str | None = None
    sources: list[str] = []
    approval: dict | None = None
    blocked: bool = False
    blocked_reason: str | None = None


def create_app(assistant=None, session_factory=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if assistant is None:
            from bankmate.app_factory import build_app_state
            app.state.assistant, app.state.session_factory = build_app_state()
        else:
            app.state.assistant, app.state.session_factory = assistant, session_factory
        yield

    app = FastAPI(title="BankMate", version="0.1.0", lifespan=lifespan)

    def _check_customer(customer_id: int) -> None:
        with session_scope(app.state.session_factory) as db:
            if db.get(models.Customer, customer_id) is None:
                raise HTTPException(404, "Customer not found")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/api/customers")
    def customers() -> list[dict]:
        """Demo-only customer picker (first names only)."""
        with session_scope(app.state.session_factory) as db:
            rows = db.scalars(select(models.Customer).order_by(models.Customer.id).limit(20)).all()
            return [{"id": c.id, "name": c.full_name.split()[0], "segment": c.segment} for c in rows]

    @app.get("/api/customers/{customer_id}/accounts")
    def accounts(customer_id: int) -> list[dict]:
        _check_customer(customer_id)
        with session_scope(app.state.session_factory) as db:
            return service.list_accounts(db, customer_id)

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(req: ChatRequest) -> ChatResponse:
        _check_customer(req.customer_id)
        result = app.state.assistant.chat(req.session_id, req.customer_id, req.message)
        return ChatResponse(session_id=req.session_id, **asdict(result))

    @app.post("/api/chat/decision", response_model=ChatResponse)
    def decision(req: DecisionRequest) -> ChatResponse:
        _check_customer(req.customer_id)
        result = app.state.assistant.decide(req.session_id, req.customer_id, req.approve)
        return ChatResponse(session_id=req.session_id, **asdict(result))

    return app


app = create_app()
