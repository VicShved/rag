from __future__ import annotations

import pytest

pytest.importorskip("langchain_core")
pytest.importorskip("langchain_classic")

from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
)

from apps.rag.application.prompt import PromptBuilder
from apps.rag.config import Settings
from apps.rag.domain import (
    CollectionSpec,
    RagQuestion,
    RetrievedChunk,
)
from apps.rag.infrastructure import langchain_qa
from apps.rag.infrastructure.langchain_qa import (
    LangChainRetrievalQaPipeline,
)
from apps.rag.infrastructure.llm import LangChainChatModel
from apps.rag.tests.fakes import (
    FakeEmbedder,
    FakeEmbeddingProvider,
    FakeFewShotProvider,
    FakeRetriever,
)


def make_pipeline() -> LangChainRetrievalQaPipeline:
    spec = CollectionSpec(
        name="knowledge_base",
        embedding_model="fake",
        embedding_dim=3,
        normalize_embeddings=True,
        distance="cosine",
        count=1,
    )
    chunks = [
        RetrievedChunk(
            chunk_id="chunk-1",
            text="HyperRelay питается от ядра VoidCore.",
            source_path="knowledge_base/hyperrelay.md",
            title="HyperRelay",
            section="Технологии",
            chunk_index=0,
            score=0.9,
            distance=0.1,
        )
    ]
    llm = LangChainChatModel(
        FakeListChatModel(responses=["Шаги:\n1. ...\n\nОтвет: VoidCore"]),
        provider="fake",
        model_name="fake",
    )
    settings = Settings(llm_provider="stub", few_shot_enabled=False)
    return LangChainRetrievalQaPipeline(
        FakeRetriever(spec, chunks=chunks),
        FakeEmbeddingProvider(FakeEmbedder()),
        llm,
        FakeFewShotProvider(),
        PromptBuilder(system_prompt="SYS"),
        settings,
    )


def test_retrieval_qa_pipeline_returns_sources() -> None:
    result = make_pipeline().answer(
        RagQuestion(
            question="Чем питается HyperRelay?",
            collection="knowledge_base",
        )
    )

    assert result.engine == "langchain"
    assert result.status == "answered"
    assert "VoidCore" in result.answer
    assert result.sources[0].chunk_id == "chunk-1"
    assert result.sources[0].source_path == "knowledge_base/hyperrelay.md"


def test_modern_chain_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(langchain_qa, "_load_retrieval_qa", lambda: None)

    result = make_pipeline().answer(
        RagQuestion(
            question="Чем питается HyperRelay?",
            collection="knowledge_base",
        )
    )

    assert result.status == "answered"
    assert result.sources[0].chunk_id == "chunk-1"
