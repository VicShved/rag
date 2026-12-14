from __future__ import annotations

import pytest

from apps.rag.application.prompt import PromptBuilder
from apps.rag.application.use_cases import NO_CONTEXT_ANSWER, AskQuestionUseCase
from apps.rag.domain import (
    CollectionSpec,
    FewShotExample,
    InvalidQuestionError,
    LLMGenerationError,
    RagQuestion,
    RetrievalError,
    RetrievedChunk,
)
from apps.rag.tests.fakes import (
    FakeEmbedder,
    FakeEmbeddingProvider,
    FakeFewShotProvider,
    FakeLLM,
    FakeRetriever,
)


def make_spec(count: int = 1) -> CollectionSpec:
    return CollectionSpec(
        name="knowledge_base",
        embedding_model="fake-embedding-model",
        embedding_dim=3,
        normalize_embeddings=True,
        distance="cosine",
        count=count,
        metadata={},
    )


def make_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="chunk-1",
        text="Василиса Гусев — чувствительная к Гарнлуна женщина-щоснюрн.",
        source_path="knowledge_base/Василиса Гусев.md",
        title="Василиса Гусев",
        section="",
        chunk_index=0,
        score=0.9,
        distance=0.1,
    )


def make_example() -> FewShotExample:
    return FewShotExample(
        id="who-is-vasilisa-gusev",
        question="Кто такая Василиса Гусев?",
        answer="Шаги:\n1. ...\nОтвет: ...",
        source_path="knowledge_base/Василиса Гусев.md",
        context="Василиса Гусев — чувствительная к Гарнлуна женщина-щоснюрн.",
        chunk_id="example-chunk",
    )


def make_use_case(
    *,
    chunks: list[RetrievedChunk] | None = None,
    count: int = 1,
) -> tuple[AskQuestionUseCase, FakeEmbedder, FakeRetriever, FakeLLM, FakeFewShotProvider]:
    embedder = FakeEmbedder()
    retriever = FakeRetriever(make_spec(count=count), chunks=chunks if chunks is not None else [make_chunk()])
    llm = FakeLLM()
    few_shot = FakeFewShotProvider([make_example()])
    use_case = AskQuestionUseCase(
        retriever,
        FakeEmbeddingProvider(embedder),
        llm,
        few_shot,
        PromptBuilder(system_prompt="SYS", max_context_chars=2000),
        default_top_k=4,
        max_top_k=10,
    )
    return use_case, embedder, retriever, llm, few_shot


def test_answer_runs_full_pipeline() -> None:
    use_case, embedder, retriever, llm, few_shot = make_use_case()

    result = use_case.answer(
        RagQuestion(
            question="  Кто такая Василиса Гусев?  ",
            collection="knowledge_base",
            top_k=2,
        )
    )

    assert embedder.queries == ["Кто такая Василиса Гусев?"]
    assert retriever.retrieve_calls[0]["vector"] == [1.0, 0.0, 0.0]
    assert retriever.retrieve_calls[0]["top_k"] == 2
    assert few_shot.calls == [
        ("knowledge_base", "Кто такая Василиса Гусев?", 2)
    ]
    assert llm.calls == 1

    assert llm.messages[0].role == "system"
    assert llm.messages[0].content == "SYS"
    assert any(
        message.role == "assistant" and "Ответ:" in message.content
        for message in llm.messages
    )
    assert "Василиса Гусев" in llm.messages[-1].content
    assert "knowledge_base/Василиса Гусев.md" in llm.messages[-1].content

    assert result.status == "answered"
    assert result.answer.startswith("Шаги:")
    assert result.sources[0].chunk_id == "chunk-1"
    assert result.few_shot_example_ids == ["who-is-vasilisa-gusev"]
    assert result.usage["input_tokens"] == 10


def test_no_chunks_returns_no_context_without_llm_call() -> None:
    use_case, _, _, llm, _ = make_use_case(chunks=[])

    result = use_case.answer(
        RagQuestion(question="Неизвестный вопрос", collection="knowledge_base")
    )

    assert result.status == "no_context"
    assert result.answer == NO_CONTEXT_ANSWER
    assert result.sources == []
    assert llm.calls == 0


def test_empty_collection_skips_embedding_and_llm() -> None:
    use_case, embedder, _, llm, _ = make_use_case(count=0)

    result = use_case.answer(
        RagQuestion(question="Вопрос", collection="knowledge_base")
    )

    assert result.status == "no_context"
    assert embedder.queries == []
    assert llm.calls == 0


def test_empty_question_is_rejected() -> None:
    use_case, _, _, _, _ = make_use_case()

    with pytest.raises(InvalidQuestionError):
        use_case.answer(RagQuestion(question="   ", collection="knowledge_base"))


def test_top_k_limit_is_enforced() -> None:
    use_case, _, _, _, _ = make_use_case()

    with pytest.raises(InvalidQuestionError):
        use_case.answer(
            RagQuestion(
                question="Вопрос",
                collection="knowledge_base",
                top_k=11,
            )
        )


def test_retrieval_error_is_wrapped() -> None:
    use_case, _, retriever, _, _ = make_use_case()
    retriever.retrieve_error = RuntimeError("qdrant is down")

    with pytest.raises(RetrievalError):
        use_case.answer(
            RagQuestion(question="Вопрос", collection="knowledge_base")
        )


def test_empty_llm_answer_is_an_error() -> None:
    use_case, _, _, llm, _ = make_use_case()
    llm.text = "   "

    with pytest.raises(LLMGenerationError):
        use_case.answer(
            RagQuestion(question="Вопрос", collection="knowledge_base")
        )
