"""Domain types and ports for the embedding service.

This module intentionally has no dependencies on FastAPI, LangChain or a
concrete vector database.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

MetadataValue = str | int | float | bool

COLLECTION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,61}[A-Za-z0-9]$")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class EmbError(Exception):
    """Base error for the embedding service."""

    code = "emb_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ConfigError(EmbError):
    code = "config_error"


class InputPathError(EmbError):
    code = "input_path_error"


class UnsupportedFileTypeError(EmbError):
    code = "unsupported_file_type"


class SourceEncodingError(EmbError):
    code = "source_encoding_error"


class SourceFileChangedError(EmbError):
    code = "source_file_changed"


class ChunkCorruptedError(EmbError):
    code = "chunk_corrupted"


class ChunkingError(EmbError):
    code = "chunking_error"


class ModelLoadError(EmbError):
    code = "model_load_error"


class InvalidParameterError(EmbError):
    code = "invalid_parameter"


class CollectionMismatchError(EmbError):
    code = "collection_mismatch"


class VectorStoreError(EmbError):
    code = "vector_store_error"


# ---------------------------------------------------------------------------
# Entities / value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceDocument:
    """A markdown document read from disk."""

    source_path: str
    text: str
    sha256: str
    title: str | None = None
    encoding: str = "utf-8"


@dataclass(frozen=True)
class Chunk:
    """A text chunk with enough information to trace it back to the source."""

    document_id: str
    source_path: str
    source_sha256: str
    chunk_index: int
    chunk_total: int
    text: str
    char_start: int
    char_end: int
    section: str
    title: str | None = None

    @property
    def chunk_id(self) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{self.document_id}:{self.chunk_index}"))

    @property
    def chunk_sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    @property
    def char_length(self) -> int:
        return self.char_end - self.char_start


@dataclass(frozen=True)
class EmbeddingRecord:
    """A chunk, its vector and flat metadata ready for a vector store."""

    id: str
    text: str
    embedding: list[float]
    metadata: dict[str, MetadataValue]


@dataclass(frozen=True)
class ResolvedParams:
    """All indexing parameters after defaults have been resolved."""

    model_name: str
    chunk_size: int
    chunk_overlap: int
    chunk_unit: str
    embedding_dim: int
    collection: str
    distance: str
    write_mode: str
    normalize_embeddings: bool


@dataclass(frozen=True)
class BuildIndexCommand:
    """Input of the index-building use case."""

    paths: Sequence[str]
    job_id: str | None = None
    model_name: str | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    embedding_dim: int | None = None
    collection: str = "knowledge_base"
    distance: str = "cosine"
    write_mode: str = "upsert"
    normalize_embeddings: bool | None = None


@dataclass(frozen=True)
class FileIndexResult:
    source_path: str
    source_sha256: str
    title: str | None
    chunks: int
    upserted: int
    deleted_stale: int


@dataclass(frozen=True)
class BuildIndexResult:
    params: ResolvedParams
    files: list[FileIndexResult]
    total_chunks: int
    upserted: int
    deleted_stale: int
    elapsed_ms: int
    records_path: str | None = None


@dataclass
class Progress:
    stage: str = "queued"
    files_total: int = 0
    files_done: int = 0
    chunks_done: int = 0
    current_file: str | None = None


# ---------------------------------------------------------------------------
# Ports
# ---------------------------------------------------------------------------


class EmbedderPort(Protocol):
    model_name: str
    native_dimension: int
    max_seq_length: int
    tokenizer: Any

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        ...


class VectorStorePort(Protocol):
    def ensure_collection(self, params: ResolvedParams) -> None:
        ...

    def upsert(
        self,
        collection: str,
        records: Sequence[EmbeddingRecord],
    ) -> int:
        ...

    def delete_stale(
        self,
        collection: str,
        source_path: str,
        keep_ids: set[str],
    ) -> int:
        ...

    def drop_collection(self, collection: str) -> None:
        ...

    def count(self, collection: str) -> int:
        ...

    def get_record(
        self,
        collection: str,
        chunk_id: str,
    ) -> tuple[str | None, Mapping[str, Any]] | None:
        ...

    def collection_info(self, collection: str) -> dict[str, Any]:
        ...


# ---------------------------------------------------------------------------
# Small domain helpers
# ---------------------------------------------------------------------------


def validate_collection_name(name: str) -> None:
    if not COLLECTION_NAME_RE.fullmatch(name or ""):
        raise InvalidParameterError(
            "collection must be 3-63 characters, start/end with a letter or digit "
            "and contain only letters, digits, underscores or hyphens"
        )
