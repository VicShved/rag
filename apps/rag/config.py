"""Configuration for the RAG service.

All values can be overridden with environment variables or with
``apps/rag/.env``.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

SERVICE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = SERVICE_ROOT.parents[1]
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(SERVICE_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "rag"
    log_level: str = "INFO"
    project_root: Path = Field(default_factory=lambda: PROJECT_ROOT)

    # Vector store (Qdrant). RAG reads the collection built by apps/emb.
    vector_store: Literal["qdrant"] = "qdrant"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_timeout: float = 30.0
    # Embedded Qdrant for tests and offline demos; production uses qdrant_url.
    qdrant_local_path: Path | None = None
    default_collection: str = "knowledge_base"

    # Retrieval
    # hybrid = dense Qdrant + in-process BM25 with Reciprocal Rank Fusion.
    retrieval_mode: Literal["dense", "hybrid"] = "hybrid"
    retrieval_default_top_k: int = 6
    retrieval_max_top_k: int = 20
    hybrid_dense_candidates: int = 30
    hybrid_lexical_candidates: int = 30
    hybrid_rrf_k: int = 60
    # Dense ranking is the primary signal; BM25 is used for gating and a
    # small boost of exact lexical matches.
    hybrid_dense_weight: float = 5.0
    hybrid_lexical_weight: float = 0.3
    score_threshold: float | None = None

    # Embeddings: must match the model used by apps/emb for the collection
    default_embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_device: str = "auto"
    embedding_batch_size: int = 32
    embedding_max_seq_length: int = 512
    # Must match the prefixes used when the collection was built.
    embedding_query_prefix: str = "query:"
    embedding_document_prefix: str = "passage:"
    trust_remote_code: bool = False
    model_cache_dir: Path = Field(
        default_factory=lambda: SERVICE_ROOT.parent / "emb" / "data" / "models"
    )
    normalize_embeddings: bool = True

    # Few-shot / prompt
    few_shot_enabled: bool = True
    few_shot_k: int = 2
    few_shot_examples_path: Path = Field(
        default_factory=lambda: SERVICE_ROOT / "data" / "few_shot_examples.json"
    )
    few_shot_require_source: bool = True
    few_shot_max_source_chunks: int = 20
    max_context_chars: int = 12_000
    max_example_context_chars: int = 1_800
    system_prompt_override: str | None = None

    # Prompt-injection protection. SECURITY_ENABLED is the master switch;
    # individual layers can be disabled for Task 5 comparison runs.
    security_enabled: bool = True
    security_pre_prompt: bool = True
    security_filter_questions: bool = True
    security_filter_chunks: bool = True
    security_sanitize_context: bool = True
    security_output_guard: bool = True

    # Pipeline selection
    rag_engine: Literal["direct", "langchain"] = "direct"

    # LLM
    llm_provider: Literal["opencode", "openai", "yandex", "local", "stub"] = (
        "opencode"
    )
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1200
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2

    # Internal OpenCode HTTP server. The local desktop/server listens on
    # 127.0.0.1:49374; Docker uses opencode-proxy on host.docker.internal:49375.
    opencode_base_url: str = "http://127.0.0.1:49374"
    opencode_password: SecretStr | None = None
    opencode_service_file: Path = Field(
        default_factory=lambda: Path.home()
        / ".config"
        / "opencode"
        / "service.json"
    )
    opencode_model: str = "deepseek-v4.1-flash"
    opencode_provider: str = "opencode-go"
    opencode_agent: str | None = None
    opencode_variant: str | None = None
    opencode_timeout_seconds: float = 120.0

    # OpenAI
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None

    # YandexGPT
    yandex_api_key: SecretStr | None = None
    yandex_iam_token: SecretStr | None = None
    yandex_folder_id: str | None = None
    yandex_model_uri: str | None = None
    yandex_model_name: str = "yandexgpt-lite"
    yandex_model_version: str = "latest"

    # Local OpenAI-compatible server: Ollama, vLLM, LM Studio, etc.
    local_llm_base_url: str = "http://localhost:11434/v1"
    local_llm_model: str = "qwen2.5:7b"
    local_llm_api_key: SecretStr = SecretStr("not-needed")

    # HTTP
    api_host: str = "0.0.0.0"
    api_port: int = 8001

    # ------------------------------------------------------------------
    # Path helpers
    # ------------------------------------------------------------------

    def resolve_path(self, value: Path) -> Path:
        if value.is_absolute():
            return value.resolve()
        return (SERVICE_ROOT / value).resolve()

    @property
    def qdrant_api_key_value(self) -> str | None:
        return self.qdrant_api_key.get_secret_value() if self.qdrant_api_key else None

    @property
    def resolved_qdrant_local_path(self) -> Path | None:
        if self.qdrant_local_path is None:
            return None
        return self.resolve_path(self.qdrant_local_path)

    @property
    def resolved_model_cache_dir(self) -> Path:
        return self.resolve_path(self.model_cache_dir)

    @property
    def resolved_few_shot_examples_path(self) -> Path:
        return self.resolve_path(self.few_shot_examples_path)

    @property
    def resolved_opencode_service_file(self) -> Path:
        return self.resolve_path(self.opencode_service_file)

    @property
    def opencode_password_value(self) -> str | None:
        if self.opencode_password:
            value = self.opencode_password.get_secret_value()
            if value:
                return value

        path = self.resolved_opencode_service_file
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        value = data.get("password") if isinstance(data, dict) else None
        return str(value) if value else None

    @property
    def openai_api_key_value(self) -> str | None:
        return self.openai_api_key.get_secret_value() if self.openai_api_key else None

    @property
    def yandex_api_key_value(self) -> str | None:
        return self.yandex_api_key.get_secret_value() if self.yandex_api_key else None

    @property
    def yandex_iam_token_value(self) -> str | None:
        return (
            self.yandex_iam_token.get_secret_value()
            if self.yandex_iam_token
            else None
        )

    @property
    def local_llm_api_key_value(self) -> str:
        return self.local_llm_api_key.get_secret_value()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
