from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from apps.bot.config import Settings
from apps.bot.rag_client import RagClient, RagClientError


def make_settings() -> Settings:
    return Settings(
        rag_api_url="http://rag.test",
        rag_collection="knowledge_base",
        rag_top_k=6,
        rag_timeout_seconds=5,
    )


def test_rag_client_parses_answer_and_sources() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/query"
        body = json.loads(request.content)
        assert body == {
            "question": "Кто такой Вальдо Меро?",
            "collection": "knowledge_base",
            "top_k": 6,
        }
        return httpx.Response(
            200,
            json={
                "answer": "Ответ: мастер-адепт.",
                "question": "Кто такой Вальдо Меро?",
                "collection": "knowledge_base",
                "sources": [
                    {
                        "chunk_id": "chunk-1",
                        "source_path": "knowledge_base/Вальдо Меро.md",
                        "title": "Вальдо Меро",
                        "section": "Биография",
                        "chunk_index": 0,
                        "score": 0.86,
                        "distance": 0.14,
                        "text": "Вальдо Меро — мастер-адепт",
                    }
                ],
                "model": "stub-extractive",
                "status": "answered",
                "few_shot_example_ids": ["who-is-valdo-mero"],
                "elapsed_ms": 120,
            },
        )

    async def run() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            base_url="http://rag.test",
            transport=transport,
        ) as client:
            rag = RagClient(make_settings(), client=client)
            result = await rag.ask("Кто такой Вальдо Меро?")
        assert result.status == "answered"
        assert result.answer.startswith("Ответ:")
        assert result.sources[0].title == "Вальдо Меро"
        assert result.few_shot_example_ids == ["who-is-valdo-mero"]

    asyncio.run(run())


def test_rag_client_maps_http_error() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            json={"detail": {"code": "retrieval_error", "message": "qdrant down"}},
        )

    async def run() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            base_url="http://rag.test",
            transport=transport,
        ) as client:
            rag = RagClient(make_settings(), client=client)
            with pytest.raises(RagClientError) as exc_info:
                await rag.ask("Вопрос")
        assert exc_info.value.status_code == 503
        assert "qdrant down" in exc_info.value.message

    asyncio.run(run())


def test_rag_client_maps_timeout() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timeout", request=request)

    async def run() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            base_url="http://rag.test",
            transport=transport,
        ) as client:
            rag = RagClient(make_settings(), client=client)
            with pytest.raises(RagClientError, match="timed out"):
                await rag.ask("Вопрос")

    asyncio.run(run())
