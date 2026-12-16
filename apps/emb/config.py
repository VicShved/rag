"""Service configuration.

All values can be overridden with environment variables or an `.env` file
next to this package.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

SERVICE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = SERVICE_ROOT.parents[1]
DEFAULT_MODEL = "intfloat/multilingual-e5-small"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(SERVICE_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "emb"
    log_level: str = "INFO"

    project_root: Path = Field(default_factory=lambda: PROJECT_ROOT)

    # Embedding model / chunking
    default_embedding_model: str = DEFAULT_MODEL
    embedding_device: str = "auto"
    embedding_batch_size: int = 32
    # Cap for the model context. Some sentence-transformers configs ship a
    # conservative 128-token limit even when the underlying BERT supports 512.
    embedding_max_seq_length: int = 512
    # E5-family models expect task prefixes; leave empty for BGE-M3/MiniLM.
    embedding_query_prefix: str = "query:"
    embedding_document_prefix: str = "passage:"
    trust_remote_code: bool = False
    model_cache_dir: Path = Field(default_factory=lambda: SERVICE_ROOT / "data" / "models")

    normalize_embeddings: bool = True
    chunk_size_cap_tokens: int = 512
    chunk_size_reserve_tokens: int = 2
    min_chunk_size_tokens: int = 32

    # Input files
    allowed_input_roots: str = "knowledge_base"
    allowed_extensions: str = ".md"
    # README files describe the corpus rather than its subject matter.
    excluded_file_names: str = "README.md"
    max_files: int = 100
    max_file_size_mb: int = 20
    max_total_size_mb: int = 100

    # Vector store (Qdrant). Production talks to a Qdrant server; an embedded
    # local database can be used for tests and offline demos.
    vector_store: Literal["qdrant"] = "qdrant"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_timeout: float = 30.0
    qdrant_local_path: Path | None = None

    # Jobs / artifacts
    job_max_workers: int = 1
    store_records_artifact: bool = True
    records_dir: Path = Field(default_factory=lambda: SERVICE_ROOT / "data" / "jobs")
    index_version: str = "1"

    # HTTP
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    @property
    def input_roots(self) -> list[Path]:
        roots: list[Path] = []
        for raw in self.allowed_input_roots.split(","):
            value = raw.strip()
            if not value:
                continue
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = self.project_root / path
            roots.append(path.resolve())
        return roots

    @property
    def extensions(self) -> tuple[str, ...]:
        return tuple(
            item.strip().lower()
            for item in self.allowed_extensions.split(",")
            if item.strip()
        )

    @property
    def excluded_names(self) -> set[str]:
        return {
            item.strip().lower()
            for item in self.excluded_file_names.split(",")
            if item.strip()
        }

    def resolve_path(self, value: Path) -> Path:
        if value.is_absolute():
            return value.resolve()
        return (SERVICE_ROOT / value).resolve()

    @property
    def resolved_model_cache_dir(self) -> Path:
        return self.resolve_path(self.model_cache_dir)

    @property
    def qdrant_api_key_value(self) -> str | None:
        return self.qdrant_api_key.get_secret_value() if self.qdrant_api_key else None

    @property
    def resolved_qdrant_local_path(self) -> Path | None:
        if self.qdrant_local_path is None:
            return None
        return self.resolve_path(self.qdrant_local_path)

    @property
    def resolved_records_dir(self) -> Path:
        return self.resolve_path(self.records_dir)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
