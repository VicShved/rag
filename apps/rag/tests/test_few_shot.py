from __future__ import annotations

from apps.rag.application.few_shot import (
    GroundedFewShotService,
    rank_examples,
)
from apps.rag.domain import (
    CollectionSpec,
    FewShotExampleDefinition,
    RetrievedChunk,
)
from apps.rag.tests.fakes import FakeDefinitionRepository, FakeRetriever


def make_spec() -> CollectionSpec:
    return CollectionSpec(
        name="knowledge_base",
        embedding_model="fake",
        embedding_dim=3,
        normalize_embeddings=True,
        distance="cosine",
        count=10,
    )


def make_definitions() -> list[FewShotExampleDefinition]:
    return [
        FewShotExampleDefinition(
            id="bilzhurn",
            question="Что такое билжюрн?",
            answer="Ответ про билжюрн",
            source_path="knowledge_base/Билжюрн.md",
            evidence="искусственное существо",
            keywords=("билжюрн", "андроид"),
        ),
        FewShotExampleDefinition(
            id="vasilisa",
            question="Кто такая Василиса Гусев?",
            answer="Ответ про Василису",
            source_path="knowledge_base/Василиса Гусев.md",
            evidence="чувствительная к Гарнлуна",
            keywords=("Василиса", "Гусев"),
        ),
    ]


def chunk(text: str, source: str, index: int = 0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{source}-{index}",
        text=text,
        source_path=source,
        chunk_index=index,
    )


def test_rank_examples_prefers_relevant_question() -> None:
    ranked = rank_examples(make_definitions(), "Расскажи про билжюрн")
    assert ranked[0].id == "bilzhurn"


def test_grounded_service_uses_real_chunk_as_context() -> None:
    definitions = make_definitions()
    retriever = FakeRetriever(
        make_spec(),
        source_chunks={
            "knowledge_base/Билжюрн.md": [
                chunk("Не относится к делу", "knowledge_base/Билжюрн.md", 0),
                chunk(
                    "Билжюрн — термин, обозначавший искусственное существо.",
                    "knowledge_base/Билжюрн.md",
                    1,
                ),
            ],
            "knowledge_base/Василиса Гусев.md": [
                chunk(
                    "Василиса Гусев — чувствительная к Гарнлуна женщина-щоснюрн.",
                    "knowledge_base/Василиса Гусев.md",
                )
            ],
        },
    )
    service = GroundedFewShotService(
        FakeDefinitionRepository(definitions),
        retriever,
        default_limit=2,
    )

    examples = service.get_examples(
        "knowledge_base",
        "Кто такая Василиса Гусев?",
        limit=1,
    )

    assert len(examples) == 1
    assert examples[0].id == "vasilisa"
    assert examples[0].context.startswith("Василиса Гусев")
    assert examples[0].chunk_id.endswith("-0")
    assert retriever.source_calls == [
        ("knowledge_base", "knowledge_base/Василиса Гусев.md", 20)
    ]


def test_missing_source_is_skipped_when_required() -> None:
    retriever = FakeRetriever(make_spec(), source_chunks={})
    service = GroundedFewShotService(
        FakeDefinitionRepository(make_definitions()),
        retriever,
        default_limit=2,
        require_source=True,
    )

    assert service.get_examples("knowledge_base", "билжюрн") == []


def test_missing_source_falls_back_to_evidence_when_not_required() -> None:
    retriever = FakeRetriever(make_spec(), source_chunks={})
    service = GroundedFewShotService(
        FakeDefinitionRepository(make_definitions()),
        retriever,
        default_limit=1,
        require_source=False,
    )

    examples = service.get_examples("knowledge_base", "билжюрн")

    assert examples[0].id == "bilzhurn"
    assert examples[0].context == "искусственное существо"
    assert examples[0].chunk_id is None
