"""Telegram bot configuration."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

SERVICE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = SERVICE_ROOT.parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(SERVICE_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "bot"
    log_level: str = "INFO"
    project_root: Path = Field(default_factory=lambda: PROJECT_ROOT)

    # Telegram
    telegram_bot_token: SecretStr | None = None
    allowed_chat_ids: str = ""

    # RAG backend
    rag_api_url: str = "http://localhost:8001"
    rag_timeout_seconds: float = 90.0
    rag_collection: str = "knowledge_base"
    rag_top_k: int = 6
    rag_score_threshold: float | None = None

    # Dialog behavior
    max_question_chars: int = 4000
    max_message_chars: int = 3900
    show_sources: bool = True
    max_sources: int = 3
    rate_limit_per_minute: int = 10

    @property
    def telegram_bot_token_value(self) -> str | None:
        return (
            self.telegram_bot_token.get_secret_value()
            if self.telegram_bot_token
            else None
        )

    @property
    def allowed_chat_id_set(self) -> set[int]:
        result: set[int] = set()
        for raw in self.allowed_chat_ids.split(","):
            value = raw.strip()
            if not value:
                continue
            try:
                result.add(int(value))
            except ValueError:
                continue
        return result


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
