"""Deterministic stand-ins for the LLM and embeddings, so tests run offline and for free."""

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from bankmate.voice import as_wav


class ScriptedChatModel(BaseChatModel):
    """Returns scripted replies in order. A reply may be a function of the prompt messages."""

    # Each item: an AIMessage, a string, or a callable(messages) -> AIMessage | str
    script: list[Any]
    calls: list[Any] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence, **kwargs):  # tools are ignored; the script decides
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        if not self.script:
            raise AssertionError("ScriptedChatModel ran out of scripted replies")
        item = self.script.pop(0)
        if callable(item):
            item = item(list(messages))
        message = AIMessage(item) if isinstance(item, str) else item
        return ChatResult(generations=[ChatGeneration(message=message)])


def tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


class HashEmbeddings(Embeddings):
    """Bag-of-words hashing embeddings: crude, but similar texts get similar vectors."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            stem = word[:5]  # poor man's stemming for Turkish suffixes
            idx = int(hashlib.md5(stem.encode()).hexdigest(), 16) % self.dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeVoice:
    """Returns scripted transcripts (or raises scripted errors) and records what it speaks."""

    def __init__(self, transcripts: list) -> None:
        self.transcripts = list(transcripts)
        self.spoken: list[str] = []

    def transcribe(self, audio: bytes, mime_type: str) -> str:
        item = self.transcripts.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def synthesize(self, text: str) -> bytes:
        self.spoken.append(text)
        return as_wav(b"\x00\x00" * 2400, "audio/l16; rate=24000")
