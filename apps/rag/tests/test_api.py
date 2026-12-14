from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("pydantic_settings")

from fastapi.testclient import TestClient

from apps.rag.api import create_app
from apps.rag.config import Settings
from apps.rag.domain import (
    CollectionNotFoundError,
    RagAnswer,
    RagQuestion,
    RetrievedChunk,
)


class FakePipeline:
    engine = "fake"

    def __init__(self) -> None:
        self.calls: list[RagQuestion] = []
        self.error: Exception | None = None

    def answer(self, question: RagQuestion) -> RagAnswer:
        self.calls.append(question)
        if self.error is not None:
            raise self.error
        return RagAnswer(
            answer="Шаги:\n1. ...\n\nОтвет: готово\n\nИсточники: [1]",
            question=question.question,
            collection=question.collection,
            sources=[
                RetrievedChunk(
                    chunk_id="chunk-1",
                    text="Фрагмент",
                    source_path="knowledge_base/doc.md",
                    title="Doc",
                    section="",
                    chunk_index=0,
                    score=0.9,
                    distance=0.1,
                )
            ],
            model="fake-llm",
            usage={"input_tokens": 1, "output_tokens": 2},
            engine=self.engine,
            status="answered",
            few_shot_example_ids=["example-1"],
            elapsed_ms=10,
            embedding_ms=1,
            retrieval_ms=2,
            generation_ms=7,
        )


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        qdrant_local_path=tmp_path / "qdrant",
        few_shot_examples_path=tmp_path / "examples.json",
        api_port=8001,
    )


def test_query_returns_answer_and_sources(tmp_path: Path) -> None:
    pipeline = FakePipeline()
    app = create_app(settings=make_settings(tmp_path), pipeline=pipeline)

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/query",
            json={
                "question": "Кто такая Василиса Гусев?",
                "collection": "knowledge_base",
                "top_k": 3,
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "answered"
    assert payload["sources"][0]["source_path"] == "knowledge_base/doc.md"
    assert payload["few_shot_example_ids"] == ["example-1"]
    assert payload["engine"] == "fake"
    assert pipeline.calls[0].top_k == 3


def test_ask_alias_works(tmp_path: Path) -> None:
    app = create_app(settings=make_settings(tmp_path), pipeline=FakePipeline())

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/ask",
            json={"question": "Вопрос", "collection": "knowledge_base"},
        )

    assert response.status_code == 200


def test_empty_question_is_rejected_by_validation(tmp_path: Path) -> None:
    app = create_app(settings=make_settings(tmp_path), pipeline=FakePipeline())

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/query",
            json={"question": "   ", "collection": "knowledge_base"},
        )

    assert response.status_code == 422


def test_invalid_collection_is_rejected_by_validation(tmp_path: Path) -> None:
    app = create_app(settings=make_settings(tmp_path), pipeline=FakePipeline())

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/query",
            json={"question": "Вопрос", "collection": "x"},
        )

    assert response.status_code == 422


def test_domain_errors_are_mapped_to_http(tmp_path: Path) -> None:
    pipeline = FakePipeline()
    pipeline.error = CollectionNotFoundError("collection is missing")
    app = create_app(settings=make_settings(tmp_path), pipeline=pipeline)

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/query",
            json={"question": "Вопрос", "collection": "knowledge_base"},
        )

    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "collection_not_found"


def test_health_does_not_load_models(tmp_path: Path) -> None:
    app = create_app(settings=make_settings(tmp_path), pipeline=FakePipeline())

    with TestClient(app) as client:
        response = client.get("/api/v1/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["engine"] == "direct"
    assert payload["default_collection"] == "knowledge_base"
    assert payload["security_enabled"] is True
    assert payload["security_layers"]["filter_chunks"] is True


def test_app_starts_without_llm_credentials(tmp_path: Path) -> None:
    # The pipeline (and therefore the LLM client) is lazy: health must work
    # even when OpenCode/OpenAI credentials are not available yet.
    app = create_app(settings=make_settings(tmp_path))

    with TestClient(app) as client:
        response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["llm_provider"] == "opencode"
