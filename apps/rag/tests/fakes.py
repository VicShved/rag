from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from apps.rag.domain import (
    ChatMessage,
    CollectionSpec,
    FewShotExample,
    LLMGeneration,
    MetadataValue,
    RetrievedChunk,
)


class FakeEmbedder:
    model_name = "fake-embedding-model"
    native_dimension = 3

    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [1.0, 0.0, 0.0]


class FakeEmbeddingProvider:
    def __init__(self, embedder: FakeEmbedder) -> None:
        self.embedder = embedder
        self.specs: list[CollectionSpec] = []

    def get_embedder(self, spec: CollectionSpec) -> FakeEmbedder:
        self.specs.append(spec)
        return self.embedder


@dataclass
class FakeRetriever:
    spec: CollectionSpec
    chunks: list[RetrievedChunk] = field(default_factory=list)
    source_chunks: dict[str, list[RetrievedChunk]] = field(default_factory=dict)
    retrieve_error: Exception | None = None
    retrieve_calls: list[dict[str, Any]] = field(default_factory=list)
    source_calls: list[tuple[str, str, int]] = field(default_factory=list)

    def collection_spec(self, collection: str) -> CollectionSpec:
        assert collection == self.spec.name
        return self.spec

    def retrieve(
        self,
        collection: str,
        query_vector: Sequence[float],
        top_k: int,
        *,
        query_text: str | None = None,
        score_threshold: float | None = None,
        filters: Mapping[str, MetadataValue] | None = None,
    ) -> list[RetrievedChunk]:
        if self.retrieve_error is not None:
            raise self.retrieve_error
        self.retrieve_calls.append(
            {
                "collection": collection,
                "vector": list(query_vector),
                "top_k": top_k,
                "query_text": query_text,
                "score_threshold": score_threshold,
                "filters": filters,
            }
        )
        return list(self.chunks)

    def get_by_source(
        self,
        collection: str,
        source_path: str,
        *,
        limit: int = 20,
    ) -> list[RetrievedChunk]:
        self.source_calls.append((collection, source_path, limit))
        return list(self.source_chunks.get(source_path, []))


class FakeLLM:
    provider = "fake"
    model_name = "fake-llm"

    def __init__(self, text: str = "Шаги:\n1. ...\nОтвет: готово") -> None:
        self.text = text
        self.messages: list[ChatMessage] = []
        self.calls = 0

    def generate(self, messages: Sequence[ChatMessage]) -> LLMGeneration:
        self.calls += 1
        self.messages = list(messages)
        return LLMGeneration(
            text=self.text,
            model=self.model_name,
            usage={"input_tokens": 10, "output_tokens": 5},
        )


class FakeFewShotProvider:
    def __init__(self, examples: list[FewShotExample] | None = None) -> None:
        self.examples = examples or []
        self.calls: list[tuple[str, str, int | None]] = []

    def get_examples(
        self,
        collection: str,
        question: str,
        *,
        limit: int | None = None,
    ) -> list[FewShotExample]:
        self.calls.append((collection, question, limit))
        return list(self.examples[: limit if limit is not None else None])


class FakeDefinitionRepository:
    def __init__(self, definitions: list[Any]) -> None:
        self.definitions = definitions

    def load(self) -> list[Any]:
        return list(self.definitions)
