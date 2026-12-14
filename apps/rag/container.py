"""Composition root.

This is the only place that knows about concrete adapters: Qdrant, HuggingFace,
OpenAI/YandexGPT/LangChain. The application layer receives only ports.
"""

from __future__ import annotations

import threading

from apps.rag.application.few_shot import GroundedFewShotService
from apps.rag.application.prompt import (
    BASE_SYSTEM_PROMPT,
    DEFAULT_SYSTEM_PROMPT,
    PromptBuilder,
)
from apps.rag.application.security import PromptInjectionGuard
from apps.rag.application.use_cases import AskQuestionUseCase
from apps.rag.config import Settings
from apps.rag.domain import (
    ChatModelPort,
    EmbeddingProviderPort,
    FewShotProviderPort,
    RagPipelinePort,
    RetrieverPort,
)
from apps.rag.infrastructure.embedding import HuggingFaceEmbeddingProvider
from apps.rag.infrastructure.qdrant import QdrantRetriever
from apps.rag.infrastructure.few_shot_repository import (
    JsonFewShotDefinitionRepository,
)
from apps.rag.infrastructure.llm import create_chat_model


class RagContainer:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        # RLock: properties may compose other properties while holding the lock.
        self._lock = threading.RLock()
        self._retriever: RetrieverPort | None = None
        self._embedder_provider: EmbeddingProviderPort | None = None
        self._llm: ChatModelPort | None = None
        self._few_shot_provider: FewShotProviderPort | None = None
        self._prompt_builder: PromptBuilder | None = None
        self._security_guard: PromptInjectionGuard | None = None
        self._pipeline: RagPipelinePort | None = None

    # ------------------------------------------------------------------
    # Adapters
    # ------------------------------------------------------------------

    @property
    def retriever(self) -> RetrieverPort:
        with self._lock:
            if self._retriever is None:
                if self.settings.vector_store != "qdrant":
                    raise NotImplementedError(
                        f"unsupported vector store: {self.settings.vector_store}"
                    )
                self._retriever = QdrantRetriever(self.settings)
            return self._retriever

    @property
    def embedder_provider(self) -> EmbeddingProviderPort:
        with self._lock:
            if self._embedder_provider is None:
                self._embedder_provider = HuggingFaceEmbeddingProvider(
                    self.settings
                )
            return self._embedder_provider

    @property
    def llm(self) -> ChatModelPort:
        with self._lock:
            if self._llm is None:
                self._llm = create_chat_model(self.settings)
            return self._llm

    @property
    def few_shot_provider(self) -> FewShotProviderPort:
        with self._lock:
            if self._few_shot_provider is None:
                definitions = JsonFewShotDefinitionRepository(
                    self.settings.resolved_few_shot_examples_path
                )
                self._few_shot_provider = GroundedFewShotService(
                    definitions,
                    self.retriever,
                    default_limit=(
                        self.settings.few_shot_k
                        if self.settings.few_shot_enabled
                        else 0
                    ),
                    max_source_chunks=self.settings.few_shot_max_source_chunks,
                    require_source=self.settings.few_shot_require_source,
                )
            return self._few_shot_provider

    @property
    def security_guard(self) -> PromptInjectionGuard:
        with self._lock:
            if self._security_guard is None:
                enabled = self.settings.security_enabled
                self._security_guard = PromptInjectionGuard(
                    filter_questions=(
                        enabled and self.settings.security_filter_questions
                    ),
                    filter_chunks=(
                        enabled and self.settings.security_filter_chunks
                    ),
                    sanitize_context=(
                        enabled and self.settings.security_sanitize_context
                    ),
                    output_guard=(
                        enabled and self.settings.security_output_guard
                    ),
                )
            return self._security_guard

    @property
    def prompt_builder(self) -> PromptBuilder:
        with self._lock:
            if self._prompt_builder is None:
                if self.settings.system_prompt_override:
                    system_prompt = self.settings.system_prompt_override
                elif (
                    self.settings.security_enabled
                    and self.settings.security_pre_prompt
                ):
                    system_prompt = DEFAULT_SYSTEM_PROMPT
                else:
                    system_prompt = BASE_SYSTEM_PROMPT
                self._prompt_builder = PromptBuilder(
                    system_prompt,
                    max_context_chars=self.settings.max_context_chars,
                    max_example_context_chars=self.settings.max_example_context_chars,
                )
            return self._prompt_builder

    # ------------------------------------------------------------------
    # Pipelines
    # ------------------------------------------------------------------

    @property
    def pipeline(self) -> RagPipelinePort:
        with self._lock:
            if self._pipeline is not None:
                return self._pipeline

            if self.settings.rag_engine == "langchain":
                from apps.rag.infrastructure.langchain_qa import (
                    LangChainRetrievalQaPipeline,
                )

                self._pipeline = LangChainRetrievalQaPipeline(
                    self.retriever,
                    self.embedder_provider,
                    self.llm,
                    self.few_shot_provider,
                    self.prompt_builder,
                    self.settings,
                    security_guard=self.security_guard,
                )
            else:
                self._pipeline = AskQuestionUseCase(
                    self.retriever,
                    self.embedder_provider,
                    self.llm,
                    self.few_shot_provider,
                    self.prompt_builder,
                    default_top_k=self.settings.retrieval_default_top_k,
                    max_top_k=self.settings.retrieval_max_top_k,
                    few_shot_limit=(
                        self.settings.few_shot_k
                        if self.settings.few_shot_enabled
                        else 0
                    ),
                    max_question_chars=4000,
                    default_score_threshold=self.settings.score_threshold,
                    security_guard=self.security_guard,
                )
            return self._pipeline

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def llm_display_model(self) -> str:
        if self.settings.llm_provider == "opencode":
            return self.settings.opencode_model
        if self.settings.llm_provider == "local":
            return self.settings.local_llm_model
        if self.settings.llm_provider == "yandex":
            return self.settings.yandex_model_name
        if self.settings.llm_provider == "stub":
            return "stub-extractive"
        return self.settings.llm_model

    def embedding_display_model(self) -> str:
        return self.settings.default_embedding_model


def create_container(settings: Settings) -> RagContainer:
    return RagContainer(settings)
