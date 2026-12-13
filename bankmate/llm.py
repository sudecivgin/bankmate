"""Factories for the chat model and embeddings (Gemini by default)."""

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from bankmate.config import Settings, get_settings


def _require_key(settings: Settings) -> str:
    if not settings.google_api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Create a key at https://aistudio.google.com/apikey "
            "and put it in your .env file."
        )
    return settings.google_api_key


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI

    settings = settings or get_settings()
    return ChatGoogleGenerativeAI(
        model=settings.gemini_chat_model,
        google_api_key=_require_key(settings),
        temperature=settings.llm_temperature,
        max_retries=2,
    )


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    settings = settings or get_settings()
    return GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=_require_key(settings),
        output_dimensionality=settings.embedding_dim,
    )
