"""Domain model and ports for the RAG service.

The module is framework-free: it has no imports from FastAPI, LangChain,
Qdrant or any LLM SDK. Everything in this file describes *what* the service
does; the adapters in ``infrastructure/`` describe *how*.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

MetadataValue = str | int | float | bool
ChatRole = Literal["system", "user", "assistant"]

COLLECTION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,61}[A-Za-z0-9]$")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class RagError(Exception):
    """Base class for all expected service errors."""

    code = "rag_error"
    http_status = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InvalidQuestionError(RagError):
    code = "invalid_question"
    http_status = 422


class CollectionNotFoundError(RagError):
    code = "collection_not_found"
    http_status = 404


class CollectionIncompatibleError(RagError):
    code = "collection_incompatible"
    http_status = 409


class EmbeddingError(RagError):
    code = "embedding_error"
    http_status = 502


class RetrievalError(RagError):
    code = "retrieval_error"
    http_status = 502


class FewShotError(RagError):
    code = "few_shot_error"
    http_status = 500


class LLMConfigurationError(RagError):
    code = "llm_configuration_error"
    http_status = 500


class LLMGenerationError(RagError):
    code = "llm_generation_error"
    http_status = 502


# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CollectionSpec:
    """Index metadata needed to embed a query exactly like the index was built."""

    name: str
    embedding_model: str
    embedding_dim: int | None
    normalize_embeddings: bool
    distance: str
    count: int
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by the vector store."""

    chunk_id: str
    text: str
    source_path: str
    title: str | None = None
    section: str = ""
    chunk_index: int | None = None
    score: float | None = None
    distance: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RagQuestion:
    """Input of the ask-question use case."""

    question: str
    collection: str
    top_k: int | None = None
    score_threshold: float | None = None
    filters: Mapping[str, MetadataValue] | None = None


@dataclass(frozen=True)
class ChatMessage:
    role: ChatRole
    content: str


@dataclass(frozen=True)
class LLMGeneration:
    text: str
    model: str
    usage: Mapping[str, int] = field(default_factory=dict)
    finish_reason: str | None = None


@dataclass(frozen=True)
class RagAnswer:
    """Result returned by the service."""

    answer: str
    question: str
    collection: str
    sources: list[RetrievedChunk]
    model: str | None
    usage: Mapping[str, int]
    engine: str
    status: str
    few_shot_example_ids: list[str]
    elapsed_ms: int
    embedding_ms: int
    retrieval_ms: int
    generation_ms: int
    security_action: str = "none"
    filtered_chunks: int = 0
    sanitized_chunks: int = 0


# ---------------------------------------------------------------------------
# Few-shot types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FewShotExampleDefinition:
    """A curated Q/A pair whose evidence lives in the knowledge base."""

    id: str
    question: str
    answer: str
    source_path: str
    evidence: str
    keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class FewShotExample:
    """A definition enriched with a real chunk retrieved from the vector store."""

    id: str
    question: str
    answer: str
    source_path: str
    context: str
    chunk_id: str | None = None


# ---------------------------------------------------------------------------
# Ports
# ---------------------------------------------------------------------------


class EmbedderPort(Protocol):
    model_name: str
    native_dimension: int

    def embed_query(self, text: str) -> list[float]:
        ...


class EmbeddingProviderPort(Protocol):
    """Creates an embedder configured for a concrete collection."""

    def get_embedder(self, spec: CollectionSpec) -> EmbedderPort:
        ...


class RetrieverPort(Protocol):
    def collection_spec(self, collection: str) -> CollectionSpec:
        ...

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
        ...

    def get_by_source(
        self,
        collection: str,
        source_path: str,
        *,
        limit: int = 20,
    ) -> list[RetrievedChunk]:
        ...


class ChatModelPort(Protocol):
    model_name: str
    provider: str

    def generate(self, messages: Sequence[ChatMessage]) -> LLMGeneration:
        ...


class FewShotDefinitionRepositoryPort(Protocol):
    def load(self) -> list[FewShotExampleDefinition]:
        ...


class FewShotProviderPort(Protocol):
    def get_examples(
        self,
        collection: str,
        question: str,
        *,
        limit: int | None = None,
    ) -> list[FewShotExample]:
        ...


class RagPipelinePort(Protocol):
    """High-level port implemented by the direct and LangChain pipelines."""

    engine: str

    def answer(self, question: RagQuestion) -> RagAnswer:
        ...


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def validate_collection_name(name: str) -> None:
    if not COLLECTION_NAME_RE.fullmatch(name or ""):
        raise InvalidQuestionError(
            "collection must be 3-63 characters, start/end with a letter or digit "
            "and contain only letters, digits, underscores or hyphens"
        )


def normalize_question(question: str, *, max_chars: int = 4000) -> str:
    value = (question or "").strip()
    if not value:
        raise InvalidQuestionError("question must not be empty")
    if len(value) > max_chars:
        raise InvalidQuestionError(
            f"question is too long: {len(value)} characters (limit {max_chars})"
        )
    return value


def resolve_top_k(
    requested: int | None,
    *,
    default: int,
    maximum: int,
) -> int:
    value = default if requested is None else requested
    if value < 1:
        raise InvalidQuestionError("top_k must be positive")
    if value > maximum:
        raise InvalidQuestionError(
            f"top_k={value} exceeds the configured maximum of {maximum}"
        )
    return value
