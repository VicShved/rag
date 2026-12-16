from __future__ import annotations

import asyncio

import pytest

from apps.bot.config import Settings
from apps.bot.formatting import NO_CONTEXT_TEXT
from apps.bot.rag_client import RagAnswer, RagSource
from apps.bot.service import (
    AccessDeniedError,
    BotService,
    RateLimitError,
    QuestionTooLongError,
)


class FakeRagClient:
    def __init__(self, result: RagAnswer) -> None:
        self.result = result
        self.calls: list[str] = []

    async def ask(self, question: str, **kwargs) -> RagAnswer:
        self.calls.append(question)
        return self.result


def make_answer(status: str = "answered", sources: list[RagSource] | None = None) -> RagAnswer:
    return RagAnswer(
        answer="Ответ: Вальдо Меро — мастер-адепт.",
        question="Кто такой Вальдо Меро?",
        collection="knowledge_base",
        sources=sources
        if sources is not None
        else [
            RagSource(
                chunk_id="c1",
                source_path="knowledge_base/Вальдо Меро.md",
                title="Вальдо Меро",
            )
        ],
        status=status,
    )


def test_service_returns_formatted_answer() -> None:
    rag = FakeRagClient(make_answer())
    service = BotService(rag, Settings(rate_limit_per_minute=10))

    async def run() -> str:
        return await service.answer(chat_id=1, question="  Кто такой Вальдо Меро?  ")

    text = asyncio.run(run())
    assert "Ответ: Вальдо Меро" in text
    assert "Источники:" in text
    assert rag.calls == ["Кто такой Вальдо Меро?"]


def test_service_returns_no_context_text() -> None:
    rag = FakeRagClient(make_answer(status="no_context", sources=[]))
    service = BotService(rag, Settings())

    async def run() -> str:
        return await service.answer(chat_id=1, question="Какая погода в Хельсинки?")

    assert asyncio.run(run()) == NO_CONTEXT_TEXT


def test_service_rate_limits_chat() -> None:
    rag = FakeRagClient(make_answer())
    service = BotService(rag, Settings(rate_limit_per_minute=2))

    async def run() -> None:
        await service.answer(1, "вопрос 1")
        await service.answer(1, "вопрос 2")
        with pytest.raises(RateLimitError):
            await service.answer(1, "вопрос 3")
        # Another chat has its own bucket.
        await service.answer(2, "вопрос 1")

    asyncio.run(run())
    assert len(rag.calls) == 3


def test_service_enforces_allowed_chat_ids() -> None:
    rag = FakeRagClient(make_answer())
    service = BotService(rag, Settings(allowed_chat_ids="10,20"))

    async def run() -> None:
        await service.answer(10, "вопрос")
        with pytest.raises(AccessDeniedError):
            await service.answer(99, "вопрос")

    asyncio.run(run())


def test_service_rejects_long_question() -> None:
    rag = FakeRagClient(make_answer())
    service = BotService(rag, Settings(max_question_chars=5))

    async def run() -> None:
        with pytest.raises(QuestionTooLongError):
            await service.answer(1, "слишком длинный вопрос")

    asyncio.run(run())
    assert rag.calls == []
