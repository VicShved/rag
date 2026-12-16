"""Application use case: retrieve context, build a prompt, call the LLM."""

from __future__ import annotations

import logging
import time

from apps.rag.application.prompt import PromptBuilder
from apps.rag.application.security import (
    FILTERED_ANSWER,
    OUTPUT_BLOCKED_ANSWER,
    QUESTION_BLOCKED_ANSWER,
    PromptInjectionGuard,
)
from apps.rag.domain import (
    ChatModelPort,
    EmbeddingError,
    EmbeddingProviderPort,
    FewShotProviderPort,
    LLMGeneration,
    LLMGenerationError,
    RagAnswer,
    RagError,
    RagQuestion,
    RetrievalError,
    RetrieverPort,
    normalize_question,
    resolve_top_k,
    validate_collection_name,
)

LOGGER = logging.getLogger(__name__)

NO_CONTEXT_ANSWER = (
    "Я не знаю. В базе знаний не найдено релевантных фрагментов для ответа "
    "на этот вопрос. Уточните формулировку или проверьте, что индекс построен "
    "и коллекция не пуста."
)


class AskQuestionUseCase:
    """Explicit RAG pipeline.

    Steps:
    1. read the collection metadata and create a compatible embedder;
    2. embed the user question with the same model/truncation/normalization;
    3. retrieve the nearest chunks from the vector store;
    4. select grounded few-shot examples;
    5. build a CoT prompt with the retrieved context;
    6. send the prompt to the configured LLM and return the answer with sources.

    This use case is the "under the hood" version of LangChain's
    ``RetrievalQA`` chain. It keeps the business logic testable without
    LangChain, FastAPI, Qdrant or a concrete LLM SDK.
    """

    engine = "direct"

    def __init__(
        self,
        retriever: RetrieverPort,
        embedder_provider: EmbeddingProviderPort,
        llm: ChatModelPort,
        few_shot_provider: FewShotProviderPort,
        prompt_builder: PromptBuilder,
        *,
        default_top_k: int = 4,
        max_top_k: int = 20,
        few_shot_limit: int = 2,
        max_question_chars: int = 4000,
        default_score_threshold: float | None = None,
        security_guard: PromptInjectionGuard | None = None,
    ) -> None:
        if default_top_k < 1:
            raise ValueError("default_top_k must be positive")
        if max_top_k < default_top_k:
            raise ValueError("max_top_k must be >= default_top_k")
        if few_shot_limit < 0:
            raise ValueError("few_shot_limit cannot be negative")
        self._retriever = retriever
        self._embedder_provider = embedder_provider
        self._llm = llm
        self._few_shot_provider = few_shot_provider
        self._prompt_builder = prompt_builder
        self._default_top_k = default_top_k
        self._max_top_k = max_top_k
        self._few_shot_limit = few_shot_limit
        self._max_question_chars = max_question_chars
        self._default_score_threshold = default_score_threshold
        self._security = security_guard or PromptInjectionGuard.disabled()

    # ------------------------------------------------------------------
    # Main use case
    # ------------------------------------------------------------------

    def answer(self, command: RagQuestion) -> RagAnswer:
        started = time.perf_counter()
        question = normalize_question(
            command.question,
            max_chars=self._max_question_chars,
        )
        validate_collection_name(command.collection)
        top_k = resolve_top_k(
            command.top_k,
            default=self._default_top_k,
            maximum=self._max_top_k,
        )
        score_threshold = (
            self._default_score_threshold
            if command.score_threshold is None
            else command.score_threshold
        )

        if self._security.question_is_malicious(question):
            LOGGER.warning(
                "prompt-injection guard blocked question with injection patterns"
            )
            return self._filtered(
                question=question,
                collection=command.collection,
                started=started,
                answer=QUESTION_BLOCKED_ANSWER,
                security_action="question_blocked",
            )

        spec = self._retriever.collection_spec(command.collection)

        if spec.count <= 0:
            return self._no_context(
                question=question,
                collection=command.collection,
                started=started,
            )

        embed_started = time.perf_counter()
        try:
            embedder = self._embedder_provider.get_embedder(spec)
            query_vector = embedder.embed_query(question)
        except RagError:
            raise
        except Exception as exc:
            raise EmbeddingError(
                f"cannot embed the question with model {spec.embedding_model!r}: {exc}"
            ) from exc
        embed_ms = int((time.perf_counter() - embed_started) * 1000)

        retrieval_started = time.perf_counter()
        try:
            chunks = self._retriever.retrieve(
                command.collection,
                query_vector,
                top_k,
                query_text=question,
                score_threshold=score_threshold,
                filters=command.filters,
            )
        except RagError:
            raise
        except Exception as exc:
            raise RetrievalError(
                f"cannot retrieve chunks from {command.collection!r}: {exc}"
            ) from exc
        retrieval_ms = int((time.perf_counter() - retrieval_started) * 1000)

        if not chunks:
            return self._no_context(
                question=question,
                collection=command.collection,
                started=started,
                embed_ms=embed_ms,
                retrieval_ms=retrieval_ms,
            )

        decision = self._security.process_chunks(chunks)
        if not decision.chunks or decision.top_chunk_removed:
            if decision.removed:
                action = (
                    "sanitized_context"
                    if decision.sanitized_context
                    else "chunks_filtered"
                )
                return self._filtered(
                    question=question,
                    collection=command.collection,
                    started=started,
                    answer=FILTERED_ANSWER,
                    security_action=action,
                    embed_ms=embed_ms,
                    retrieval_ms=retrieval_ms,
                    filtered_chunks=decision.removed_count,
                    sanitized_chunks=len(decision.sanitized),
                )
            return self._no_context(
                question=question,
                collection=command.collection,
                started=started,
                embed_ms=embed_ms,
                retrieval_ms=retrieval_ms,
            )

        examples = self._load_examples(command.collection, question)
        messages = self._prompt_builder.build(question, decision.chunks, examples)

        generation_started = time.perf_counter()
        try:
            generation = self._llm.generate(messages)
        except RagError:
            raise
        except Exception as exc:
            raise LLMGenerationError(
                f"LLM {self._llm.provider}/{self._llm.model_name} failed: {exc}"
            ) from exc
        generation_ms = int((time.perf_counter() - generation_started) * 1000)

        if not (generation.text or "").strip():
            raise LLMGenerationError("LLM returned an empty answer")
        if not isinstance(generation, LLMGeneration):  # pragma: no cover - defensive
            raise LLMGenerationError("LLM adapter returned an unexpected result")

        if self._security.output_is_unsafe(
            generation.text,
            blocked_terms=decision.secret_terms,
        ):
            LOGGER.warning(
                "prompt-injection guard blocked LLM output with sensitive data"
            )
            return self._filtered(
                question=question,
                collection=command.collection,
                started=started,
                answer=OUTPUT_BLOCKED_ANSWER,
                security_action="output_blocked",
                embed_ms=embed_ms,
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
                filtered_chunks=decision.removed_count,
                sanitized_chunks=len(decision.sanitized),
            )

        security_action = "none"
        if decision.sanitized_context:
            security_action = "sanitized_context"
        elif decision.removed:
            security_action = "chunks_filtered"

        return RagAnswer(
            answer=generation.text.strip(),
            question=question,
            collection=command.collection,
            sources=list(decision.chunks),
            model=generation.model or self._llm.model_name,
            usage=dict(generation.usage),
            engine=self.engine,
            status="answered",
            few_shot_example_ids=[example.id for example in examples],
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            embedding_ms=embed_ms,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            security_action=security_action,
            filtered_chunks=decision.removed_count,
            sanitized_chunks=len(decision.sanitized),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _load_examples(self, collection: str, question: str) -> list:
        if self._few_shot_limit <= 0:
            return []
        try:
            return self._few_shot_provider.get_examples(
                collection,
                question,
                limit=self._few_shot_limit,
            )
        except Exception as exc:  # noqa: BLE001 - few-shot is optional  # pragma: no cover
            LOGGER.warning("few-shot examples are unavailable: %s", exc)
            return []

    def _no_context(
        self,
        *,
        question: str,
        collection: str,
        started: float,
        embed_ms: int = 0,
        retrieval_ms: int = 0,
    ) -> RagAnswer:
        return RagAnswer(
            answer=NO_CONTEXT_ANSWER,
            question=question,
            collection=collection,
            sources=[],
            model=None,
            usage={},
            engine=self.engine,
            status="no_context",
            few_shot_example_ids=[],
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            embedding_ms=embed_ms,
            retrieval_ms=retrieval_ms,
            generation_ms=0,
        )

    def _filtered(
        self,
        *,
        question: str,
        collection: str,
        started: float,
        answer: str,
        security_action: str,
        embed_ms: int = 0,
        retrieval_ms: int = 0,
        generation_ms: int = 0,
        filtered_chunks: int = 0,
        sanitized_chunks: int = 0,
    ) -> RagAnswer:
        return RagAnswer(
            answer=answer,
            question=question,
            collection=collection,
            sources=[],
            model=None,
            usage={},
            engine=self.engine,
            status="filtered",
            few_shot_example_ids=[],
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            embedding_ms=embed_ms,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            security_action=security_action,
            filtered_chunks=filtered_chunks,
            sanitized_chunks=sanitized_chunks,
        )
