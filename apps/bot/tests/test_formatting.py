from __future__ import annotations

from apps.bot.formatting import (
    FILTERED_TEXT,
    NO_CONTEXT_TEXT,
    format_answer,
    split_message,
    strip_trailing_sources,
)
from apps.bot.rag_client import RagAnswer, RagSource


def make_answer(status: str = "answered", sources: list[RagSource] | None = None) -> RagAnswer:
    return RagAnswer(
        answer="Шаги:\n1. Нашёл факт.\n\nОтвет: Вальдо Меро — адепт.",
        question="Кто такой Вальдо Меро?",
        collection="knowledge_base",
        sources=sources
        if sources is not None
        else [
            RagSource(
                chunk_id="chunk-1",
                source_path="knowledge_base/Вальдо Меро.md",
                title="Вальдо Меро",
                section="Биография",
                chunk_index=0,
            )
        ],
        status=status,
    )


def test_no_context_returns_exact_phrase() -> None:
    result = make_answer(status="no_context", sources=[])
    assert format_answer(result) == NO_CONTEXT_TEXT
    assert format_answer(result).startswith("Я не знаю")


def test_filtered_status_returns_safe_refusal() -> None:
    result = make_answer(status="filtered", sources=[])
    assert format_answer(result) == FILTERED_TEXT
    assert "swordfish" not in format_answer(result)


def test_format_answer_appends_compact_sources() -> None:
    text = format_answer(make_answer())
    assert "Вальдо Меро — адепт" in text
    assert "Источники:" in text
    assert "1. Вальдо Меро — Биография" in text


def test_duplicate_llm_sources_are_removed() -> None:
    answer = RagAnswer(
        answer="Ответ: факт.\n\nИсточники: [1] старый список",
        question="q",
        collection="knowledge_base",
        sources=[
            RagSource(
                chunk_id="c1",
                source_path="knowledge_base/doc.md",
                title="Doc",
            )
        ],
    )
    text = format_answer(answer)
    assert text.count("Источники:") == 1
    assert "старый список" not in text


def test_strip_trailing_sources() -> None:
    assert (
        strip_trailing_sources("Ответ: да.\n\nИсточники: [1] файл")
        == "Ответ: да."
    )


def test_sources_are_deduplicated_and_title_prefix_stripped() -> None:
    answer = RagAnswer(
        answer="Ответ: факт.",
        question="q",
        collection="knowledge_base",
        sources=[
            RagSource(
                chunk_id="c1",
                source_path="knowledge_base/doc.md",
                title="Вальдо Меро",
                section="Вальдо Меро",
            ),
            RagSource(
                chunk_id="c2",
                source_path="knowledge_base/doc.md",
                title="Вальдо Меро",
                section="Вальдо Меро",
            ),
            RagSource(
                chunk_id="c3",
                source_path="knowledge_base/doc.md",
                title="Вальдо Меро",
                section="Вальдо Меро > Биография",
            ),
        ],
    )
    text = format_answer(answer)
    assert "1. Вальдо Меро" in text
    assert text.count("Вальдо Меро — Вальдо Меро") == 0
    assert "2. Вальдо Меро — Биография" in text


def test_split_message_respects_limit() -> None:
    text = "\n\n".join("абзац " * 40 for _ in range(20))
    parts = split_message(text, limit=300)
    assert len(parts) > 1
    assert all(0 < len(part) <= 300 for part in parts)
    assert " ".join(parts).split() == text.split()


def test_split_message_keeps_short_text() -> None:
    assert split_message("короткий ответ", limit=100) == ["короткий ответ"]
