"""Telegram-friendly answer formatting."""

from __future__ import annotations

import re
from pathlib import Path

from apps.bot.rag_client import RagAnswer

NO_CONTEXT_TEXT = (
    "Я не знаю. В базе знаний не нашлось информации, "
    "чтобы ответить на этот вопрос."
)

FILTERED_TEXT = (
    "Я не могу ответить на этот запрос: сработала защита от "
    "промпт-инъекций и утечки чувствительных данных."
)

_TRAILING_SOURCES_RE = re.compile(r"\n+Источники:\s*.*\Z", re.DOTALL)


def strip_trailing_sources(answer: str) -> str:
    return _TRAILING_SOURCES_RE.sub("", answer).strip()


def format_answer(
    result: RagAnswer,
    *,
    show_sources: bool = True,
    max_sources: int = 3,
) -> str:
    if result.status == "filtered":
        return FILTERED_TEXT
    if result.status == "no_context" or not result.sources:
        return NO_CONTEXT_TEXT

    text = strip_trailing_sources(result.answer)
    if not text:
        text = "Не удалось сформировать ответ."

    if show_sources and max_sources > 0:
        labels: list[str] = []
        for source in result.sources:
            title = source.title or Path(source.source_path).name or "документ"
            section = (source.section or "").strip()
            if section == title:
                section = ""
            elif section.startswith(f"{title} > "):
                section = section[len(title) + 3 :]
            label = f"{title} — {section}" if section else title
            if label in labels:
                continue
            labels.append(label)
            if len(labels) >= max_sources:
                break
        if labels:
            lines = ["", "Источники:"]
            lines.extend(
                f"{index}. {label}"
                for index, label in enumerate(labels, start=1)
            )
            text = f"{text}\n" + "\n".join(lines)
    return text


def split_message(text: str, limit: int = 3900) -> list[str]:
    """Split a long Telegram message without breaking words."""
    if limit < 100:
        raise ValueError("limit must be at least 100 characters")
    if len(text) <= limit:
        return [text] if text.strip() else []

    parts: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        value = current.strip()
        if value:
            parts.append(value)
        current = ""

    for paragraph in text.splitlines():
        if len(paragraph) > limit:
            flush()
            words = paragraph.split(" ")
            for word in words:
                candidate = f"{current} {word}".strip()
                if len(candidate) > limit and current:
                    flush()
                    candidate = word
                while len(candidate) > limit:
                    parts.append(candidate[:limit])
                    candidate = candidate[limit:]
                current = candidate
            flush()
            continue

        candidate = f"{current}\n{paragraph}".strip("\n") if current else paragraph
        if len(candidate) > limit:
            flush()
            current = paragraph
        else:
            current = candidate

    flush()
    return parts
