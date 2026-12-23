"""Application settings, loaded from environment variables or a .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM
    google_api_key: str = ""
    gemini_chat_model: str = "gemini-flash-latest"
    gemini_embedding_model: str = "models/gemini-embedding-001"
    embedding_dim: int = 768
    llm_temperature: float = 0.1

    # Voice
    gemini_stt_model: str = "gemini-flash-latest"
    gemini_tts_model: str = "gemini-3.8-flash-tts"
    tts_voice: str = "Aoede"

    # Storage
    database_url: str = "postgresql+psycopg://bankmate:bankmate@localhost:5432/bankmate"
    # "pgvector" in production, "memory" for local experiments and tests
    vector_store: str = "pgvector"

    # RAG
    docs_dir: str = "data/docs"
    retrieval_top_k: int = 4
    # Chunks scoring below this cosine similarity are treated as "not relevant"
    retrieval_min_score: float = 0.55

    # Banking rules
    daily_transfer_limit: float = 50_000.0
    transfer_approval_ttl_seconds: int = 300

    # MCP server: the customer the standalone MCP server acts on behalf of
    mcp_customer_id: int = 1


@lru_cache
def get_settings() -> Settings:
    return Settings()
