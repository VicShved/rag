"""Bot use cases independent of aiogram handlers."""

from __future__ import annotations

import time

from apps.bot.config import Settings
from apps.bot.formatting import format_answer
from apps.bot.rag_client import RagClient


class BotServiceError(Exception):
    """Base error that can be shown to the user."""


class EmptyQuestionError(BotServiceError):
    pass


class QuestionTooLongError(BotServiceError):
    pass


class AccessDeniedError(BotServiceError):
    pass


class RateLimitError(BotServiceError):
    pass


class BotService:
    def __init__(self, rag: RagClient, settings: Settings) -> None:
        self._rag = rag
        self._settings = settings
        self._requests: dict[int, list[float]] = {}

    @property
    def max_message_chars(self) -> int:
        return self._settings.max_message_chars

    async def answer(self, chat_id: int, question: str) -> str:
        normalized = (question or "").strip()
        if not normalized:
            raise EmptyQuestionError("question is empty")
        if len(normalized) > self._settings.max_question_chars:
            raise QuestionTooLongError(
                f"question is too long: {len(normalized)} characters"
            )

        allowed = self._settings.allowed_chat_id_set
        if allowed and chat_id not in allowed:
            raise AccessDeniedError(f"chat {chat_id} is not allowed")

        self._check_rate_limit(chat_id)
        result = await self._rag.ask(normalized)
        return format_answer(
            result,
            show_sources=self._settings.show_sources,
            max_sources=self._settings.max_sources,
        )

    def _check_rate_limit(self, chat_id: int) -> None:
        limit = self._settings.rate_limit_per_minute
        if limit <= 0:
            return
        now = time.monotonic()
        window_start = now - 60.0
        timestamps = [
            value
            for value in self._requests.get(chat_id, [])
            if value > window_start
        ]
        if len(timestamps) >= limit:
            raise RateLimitError("rate limit exceeded")
        timestamps.append(now)
        self._requests[chat_id] = timestamps
