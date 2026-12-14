"""Few-shot examples grounded in chunks that really exist in the vector store.

Definitions are curated Q/A pairs stored in ``data/few_shot_examples.json``.
At request time the service fetches the referenced document chunks from the
same vector collection that is used for retrieval. The prompt therefore shows
the model real fragments from the knowledge base, not invented context.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from apps.rag.domain import (
    FewShotDefinitionRepositoryPort,
    FewShotExample,
    FewShotExampleDefinition,
    FewShotProviderPort,
    RetrieverPort,
)

LOGGER = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+")

_STOPWORDS = frozenset(
    {
        "а",
        "без",
        "бы",
        "в",
        "во",
        "вот",
        "вы",
        "где",
        "да",
        "для",
        "до",
        "его",
        "ее",
        "если",
        "есть",
        "же",
        "за",
        "и",
        "из",
        "или",
        "им",
        "их",
        "к",
        "как",
        "какая",
        "какие",
        "какой",
        "когда",
        "кто",
        "ли",
        "мне",
        "может",
        "мы",
        "на",
        "над",
        "надо",
        "не",
        "него",
        "нее",
        "нет",
        "ни",
        "но",
        "ну",
        "о",
        "об",
        "он",
        "она",
        "они",
        "оно",
        "от",
        "по",
        "под",
        "при",
        "с",
        "со",
        "так",
        "также",
        "такой",
        "там",
        "то",
        "того",
        "тоже",
        "той",
        "только",
        "том",
        "ты",
        "у",
        "уже",
        "что",
        "чтобы",
        "эта",
        "эти",
        "это",
        "этот",
        "я",
    }
)


def _tokens(text: str) -> set[str]:
    return {
        match.group(0).lower()
        for match in _TOKEN_RE.finditer(text or "")
        if match.group(0).lower() not in _STOPWORDS
        and len(match.group(0)) > 1
    }


def _overlap(text: str, target: str) -> int:
    return len(_tokens(text) & _tokens(target))


def _definition_score(
    definition: FewShotExampleDefinition,
    question: str,
) -> int:
    haystack = " ".join((definition.question, *definition.keywords))
    return _overlap(question, haystack)


def rank_examples(
    definitions: Sequence[FewShotExampleDefinition],
    question: str,
) -> list[FewShotExampleDefinition]:
    """Rank curated examples by lexical overlap with the user's question.

    A tiny lexical ranker is enough for 2-3 predefined examples and avoids an
    extra embedding call before the main retrieval step.
    """

    ranked: list[tuple[int, int, FewShotExampleDefinition]] = []
    for position, definition in enumerate(definitions):
        ranked.append((_definition_score(definition, question), -position, definition))

    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in ranked]


class GroundedFewShotService(FewShotProviderPort):
    """Selects examples and replaces their context with real DB chunks."""

    def __init__(
        self,
        definitions: FewShotDefinitionRepositoryPort,
        retriever: RetrieverPort,
        *,
        default_limit: int = 2,
        max_source_chunks: int = 20,
        require_source: bool = True,
    ) -> None:
        if default_limit < 0:
            raise ValueError("default_limit cannot be negative")
        if max_source_chunks < 1:
            raise ValueError("max_source_chunks must be positive")
        self._definitions = definitions
        self._retriever = retriever
        self._default_limit = default_limit
        self._max_source_chunks = max_source_chunks
        self._require_source = require_source

    def get_examples(
        self,
        collection: str,
        question: str,
        *,
        limit: int | None = None,
    ) -> list[FewShotExample]:
        selected_limit = self._default_limit if limit is None else limit
        if selected_limit <= 0:
            return []

        definitions = self._definitions.load()
        if not definitions:
            return []

        ranked = rank_examples(definitions, question)
        relevant = [
            definition
            for definition in ranked
            if _definition_score(definition, question) > 0
        ]
        # If nothing overlaps lexically, still show the first examples so the
        # prompt keeps a stable output format.
        selected = (relevant or ranked)[:selected_limit]
        examples: list[FewShotExample] = []

        for definition in selected:
            try:
                candidates = self._retriever.get_by_source(
                    collection,
                    definition.source_path,
                    limit=self._max_source_chunks,
                )
            except Exception as exc:  # noqa: BLE001 - grounding is optional  # pragma: no cover
                LOGGER.warning(
                    "cannot ground few-shot example %s from %s: %s",
                    definition.id,
                    definition.source_path,
                    exc,
                )
                candidates = []

            if not candidates:
                if self._require_source:
                    LOGGER.warning(
                        "skipping few-shot example %s: source %s is not indexed",
                        definition.id,
                        definition.source_path,
                    )
                    continue
                examples.append(
                    FewShotExample(
                        id=definition.id,
                        question=definition.question,
                        answer=definition.answer,
                        source_path=definition.source_path,
                        context=definition.evidence,
                    )
                )
                continue

            best = max(candidates, key=lambda chunk: _overlap(chunk.text, definition.evidence))
            examples.append(
                FewShotExample(
                    id=definition.id,
                    question=definition.question,
                    answer=definition.answer,
                    source_path=definition.source_path,
                    context=best.text,
                    chunk_id=best.chunk_id,
                )
            )

        return examples
