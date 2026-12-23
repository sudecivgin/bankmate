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

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from bankmate import models
from bankmate.bank import service
from bankmate.db import session_scope
from bankmate.voice import VoiceError, VoiceService, speakable

logging.basicConfig(level=logging.INFO)
WEB_DIR = Path(__file__).parent / "web"
log = logging.getLogger("bankmate")

AUDIO_TYPES = {"audio/wav", "audio/mpeg", "audio/ogg", "audio/flac", "audio/aac"}
MAX_AUDIO_BYTES = 5 * 1024 * 1024  # well over 2 minutes of 16 kHz mono WAV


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


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class TranscriptResponse(BaseModel):
    text: str


def create_app(assistant=None, session_factory=None, voice: VoiceService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if assistant is None:
            from bankmate.app_factory import build_app_state
            from bankmate.voice import build_voice
            app.state.assistant, app.state.session_factory = build_app_state()
            app.state.voice = voice or build_voice()
        else:
            app.state.assistant, app.state.session_factory = assistant, session_factory
            app.state.voice = voice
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

    def _voice() -> VoiceService:
        if app.state.voice is None:
            raise HTTPException(503, "Voice is not configured")
        return app.state.voice

    @app.post("/api/voice/transcribe", response_model=TranscriptResponse)
    async def transcribe(request: Request) -> TranscriptResponse:
        """Audio in the request body -> text. The client then sends the text to /api/chat."""
        mime_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if mime_type not in AUDIO_TYPES:
            raise HTTPException(415, "Unsupported audio type")
        audio = bytearray()
        async for chunk in request.stream():
            audio += chunk
            if len(audio) > MAX_AUDIO_BYTES:
                raise HTTPException(413, "Audio is too long")
        if not audio:
            raise HTTPException(422, "Audio is empty")
        try:
            return TranscriptResponse(text=await run_in_threadpool(_voice().transcribe, bytes(audio), mime_type))
        except VoiceError as exc:
            log.warning("Transcription failed: %s", exc.__cause__ or exc)
            raise HTTPException(502, "Speech service unavailable") from exc

    @app.post("/api/voice/speak", response_class=Response)
    def speak(req: SpeakRequest) -> Response:
        """Text -> WAV audio. PII is masked again before the text is sent to the speech model."""
        text = speakable(req.text)
        if not text:
            raise HTTPException(422, "Nothing to speak")
        try:
            return Response(_voice().synthesize(text), media_type="audio/wav")
        except VoiceError as exc:
            log.warning("Speech synthesis failed: %s", exc.__cause__ or exc)
            raise HTTPException(502, "Speech service unavailable") from exc

    return app


app = create_app()
