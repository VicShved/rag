"""JSON repository for curated few-shot Q/A definitions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from apps.rag.domain import (
    FewShotDefinitionRepositoryPort,
    FewShotError,
    FewShotExampleDefinition,
)


class JsonFewShotDefinitionRepository(FewShotDefinitionRepositoryPort):
    def __init__(self, path: Path) -> None:
        self._path = path

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> list[FewShotExampleDefinition]:
        try:
            raw = self._path.read_text(encoding="utf-8")
        except OSError as exc:
            raise FewShotError(
                f"cannot read few-shot examples from {self._path}: {exc}"
            ) from exc

        try:
            payload: Any = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise FewShotError(
                f"few-shot examples file is not valid JSON: {self._path}: {exc}"
            ) from exc

        if not isinstance(payload, list):
            raise FewShotError(
                f"few-shot examples file must contain a JSON array: {self._path}"
            )

        definitions: list[FewShotExampleDefinition] = []
        for position, item in enumerate(payload):
            if not isinstance(item, dict):
                raise FewShotError(
                    f"few-shot example #{position} must be a JSON object"
                )

            keywords = item.get("keywords") or []
            if not isinstance(keywords, list) or not all(
                isinstance(value, str) for value in keywords
            ):
                raise FewShotError(
                    f"few-shot example #{position} field 'keywords' must be a list of strings"
                )

            definition = FewShotExampleDefinition(
                id=self._required(item, "id", position),
                question=self._required(item, "question", position),
                answer=self._required(item, "answer", position),
                source_path=self._required(item, "source_path", position),
                evidence=self._required(item, "evidence", position),
                keywords=tuple(keywords),
            )
            definitions.append(definition)

        return definitions

    @staticmethod
    def _required(item: dict[str, Any], key: str, position: int) -> str:
        value = item.get(key)
        if not isinstance(value, str) or not value.strip():
            raise FewShotError(
                f"few-shot example #{position} requires a non-empty string field {key!r}"
            )
        return value.strip()
