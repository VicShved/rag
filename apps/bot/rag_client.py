"""HTTP client for the RAG service."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import httpx

from apps.bot.config import Settings


class RagClientError(Exception):
    """The RAG service is unavailable or returned an error."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class RagSource:
    chunk_id: str
    source_path: str
    title: str | None = None
    section: str = ""
    chunk_index: int | None = None
    score: float | None = None
    distance: float | None = None
    text: str = ""


@dataclass(frozen=True)
class RagAnswer:
    answer: str
    question: str
    collection: str
    sources: list[RagSource] = field(default_factory=list)
    model: str | None = None
    status: str = "answered"
    few_shot_example_ids: list[str] = field(default_factory=list)
    elapsed_ms: int = 0
    security_action: str = "none"
    filtered_chunks: int = 0
    sanitized_chunks: int = 0


def _parse_answer(payload: dict[str, Any]) -> RagAnswer:
    sources = [
        RagSource(
            chunk_id=str(item.get("chunk_id") or ""),
            source_path=str(item.get("source_path") or ""),
            title=item.get("title"),
            section=str(item.get("section") or ""),
            chunk_index=item.get("chunk_index"),
            score=item.get("score"),
            distance=item.get("distance"),
            text=str(item.get("text") or ""),
        )
        for item in (payload.get("sources") or [])
    ]
    return RagAnswer(
        answer=str(payload.get("answer") or ""),
        question=str(payload.get("question") or ""),
        collection=str(payload.get("collection") or "knowledge_base"),
        sources=sources,
        model=payload.get("model"),
        status=str(payload.get("status") or "answered"),
        few_shot_example_ids=list(payload.get("few_shot_example_ids") or []),
        elapsed_ms=int(payload.get("elapsed_ms") or 0),
        security_action=str(payload.get("security_action") or "none"),
        filtered_chunks=int(payload.get("filtered_chunks") or 0),
        sanitized_chunks=int(payload.get("sanitized_chunks") or 0),
    )


def _error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text[:300]
    detail = payload.get("detail") if isinstance(payload, dict) else payload
    if isinstance(detail, dict):
        return str(detail.get("message") or detail.get("code") or detail)
    return str(detail or payload)


class RagClient:
    """Thin async wrapper around ``POST /api/v1/query``."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=settings.rag_api_url.rstrip("/"),
            timeout=settings.rag_timeout_seconds,
        )

    async def ask(
        self,
        question: str,
        *,
        collection: str | None = None,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> RagAnswer:
        payload: dict[str, Any] = {
            "question": question,
            "collection": collection or self._settings.rag_collection,
            "top_k": top_k or self._settings.rag_top_k,
        }
        threshold = (
            self._settings.rag_score_threshold
            if score_threshold is None
            else score_threshold
        )
        if threshold is not None:
            payload["score_threshold"] = threshold

        try:
            response = await self._client.post("/api/v1/query", json=payload)
        except httpx.TimeoutException as exc:
            raise RagClientError("RAG service request timed out") from exc
        except httpx.RequestError as exc:
            raise RagClientError(
                f"RAG service is unavailable: {exc}"
            ) from exc

        if response.status_code >= 400:
            raise RagClientError(
                f"RAG service returned {response.status_code}: "
                f"{_error_detail(response)}",
                status_code=response.status_code,
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise RagClientError("RAG service returned invalid JSON") from exc
        return _parse_answer(data)

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()
