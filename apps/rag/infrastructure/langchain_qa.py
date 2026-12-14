"""Optional LangChain RetrievalQA pipeline.

The default ``direct`` engine implements the same steps explicitly. This
adapter exists to show the ready-made chain and to let the service run with
``RAG_ENGINE=langchain``.

Under the hood ``RetrievalQA`` with ``chain_type="stuff"`` does exactly this:

1. the question is passed to a retriever;
2. the retriever embeds the question and asks the vector store for top-k
   documents;
3. ``StuffDocumentsChain`` concatenates those documents into ``{context}``;
4. the prompt (``{context}`` + ``{question}`` + our CoT/few-shot text) is sent
   to the LLM;
5. the result and, with ``return_source_documents=True``, the source documents
   are returned.

LangChain 1.x moved ``RetrievalQA`` to ``langchain-classic``. If that package
is not installed, the adapter falls back to the modern
``create_retrieval_chain`` + ``create_stuff_documents_chain`` pair, which is the
official replacement with the same retrieval -> stuff -> LLM flow.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from apps.rag.application.prompt import PromptBuilder
from apps.rag.application.security import (
    FILTERED_ANSWER,
    OUTPUT_BLOCKED_ANSWER,
    QUESTION_BLOCKED_ANSWER,
    PromptInjectionGuard,
)
from apps.rag.application.use_cases import NO_CONTEXT_ANSWER
from apps.rag.config import Settings
from apps.rag.domain import (
    ChatModelPort,
    EmbeddingProviderPort,
    FewShotProviderPort,
    LLMGenerationError,
    RagAnswer,
    RagError,
    RagQuestion,
    RetrievedChunk,
    RetrieverPort,
    normalize_question,
    resolve_top_k,
    validate_collection_name,
)
from apps.rag.infrastructure.llm import LangChainChatModel


class DomainLangChainRetriever(BaseRetriever):
    """Exposes the domain retriever as a LangChain ``BaseRetriever``."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    retriever: Any
    embedder_provider: Any
    collection: str
    top_k: int
    score_threshold: float | None = None
    filters: dict[str, Any] | None = None
    security_guard: Any = None

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Any = None,
    ) -> list[Document]:
        spec = self.retriever.collection_spec(self.collection)
        embedder = self.embedder_provider.get_embedder(spec)
        vector = embedder.embed_query(query)
        chunks = self.retriever.retrieve(
            self.collection,
            vector,
            self.top_k,
            query_text=query,
            score_threshold=self.score_threshold,
            filters=self.filters,
        )
        if self.security_guard is not None:
            chunks = self.security_guard.process_chunks(chunks).chunks

        documents: list[Document] = []
        for index, chunk in enumerate(chunks, start=1):
            header = f"[{index}] {chunk.source_path}"
            if chunk.section:
                header += f" · {chunk.section}"
            documents.append(
                Document(
                    page_content=f"{header}\n{chunk.text}",
                    metadata={
                        "chunk_id": chunk.chunk_id,
                        "source_path": chunk.source_path,
                        "title": chunk.title,
                        "section": chunk.section,
                        "chunk_index": chunk.chunk_index,
                        "score": chunk.score,
                        "distance": chunk.distance,
                        "text": chunk.text,
                    },
                )
            )
        return documents


class LangChainRetrievalQaPipeline:
    engine = "langchain"

    def __init__(
        self,
        retriever: RetrieverPort,
        embedder_provider: EmbeddingProviderPort,
        llm: ChatModelPort,
        few_shot_provider: FewShotProviderPort,
        prompt_builder: PromptBuilder,
        settings: Settings,
        *,
        security_guard: PromptInjectionGuard | None = None,
    ) -> None:
        if not isinstance(llm, LangChainChatModel):
            raise TypeError(
                "RAG_ENGINE=langchain requires a LangChain chat model adapter"
            )
        self._retriever = retriever
        self._embedder_provider = embedder_provider
        self._llm = llm
        self._few_shot_provider = few_shot_provider
        self._prompt_builder = prompt_builder
        self._settings = settings
        self._security = security_guard or PromptInjectionGuard.disabled()

    def answer(self, command: RagQuestion) -> RagAnswer:
        started = time.perf_counter()
        question = normalize_question(
            command.question,
            max_chars=4000,
        )
        validate_collection_name(command.collection)
        top_k = resolve_top_k(
            command.top_k,
            default=self._settings.retrieval_default_top_k,
            maximum=self._settings.retrieval_max_top_k,
        )
        score_threshold = (
            self._settings.score_threshold
            if command.score_threshold is None
            else command.score_threshold
        )

        if self._security.question_is_malicious(question):
            return self._filtered(
                question,
                command.collection,
                started,
                answer=QUESTION_BLOCKED_ANSWER,
                security_action="question_blocked",
            )

        spec = self._retriever.collection_spec(command.collection)
        if spec.count <= 0:
            return self._no_context(question, command.collection, started)

        examples: list = []
        if self._settings.few_shot_enabled and self._settings.few_shot_k > 0:
            try:
                examples = self._few_shot_provider.get_examples(
                    command.collection,
                    question,
                    limit=self._settings.few_shot_k,
                )
            except Exception:  # noqa: BLE001 - few-shot is optional
                examples = []

        lc_retriever = DomainLangChainRetriever(
            retriever=self._retriever,
            embedder_provider=self._embedder_provider,
            collection=command.collection,
            top_k=top_k,
            score_threshold=score_threshold,
            filters=dict(command.filters) if command.filters else None,
            security_guard=self._security,
        )

        retrieval_qa = _load_retrieval_qa()
        try:
            if retrieval_qa is not None:
                answer_text, documents = self._run_legacy_qa(
                    retrieval_qa,
                    lc_retriever,
                    examples,
                    question,
                )
            else:
                answer_text, documents = self._run_modern_chain(
                    lc_retriever,
                    examples,
                    question,
                )
        except RagError:
            raise
        except Exception as exc:
            raise LLMGenerationError(f"LangChain RAG chain failed: {exc}") from exc

        if not documents:
            return self._no_context(question, command.collection, started)
        if not (answer_text or "").strip():
            raise LLMGenerationError("LangChain RAG chain returned an empty answer")
        if self._security.output_is_unsafe(answer_text):
            return self._filtered(
                question,
                command.collection,
                started,
                answer=OUTPUT_BLOCKED_ANSWER,
                security_action="output_blocked",
            )

        sources = [_document_to_chunk(document) for document in documents]
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        return RagAnswer(
            answer=answer_text.strip(),
            question=question,
            collection=command.collection,
            sources=sources,
            model=self._llm.model_name,
            usage={},
            engine=self.engine,
            status="answered",
            few_shot_example_ids=[example.id for example in examples],
            elapsed_ms=elapsed_ms,
            embedding_ms=0,
            retrieval_ms=0,
            generation_ms=elapsed_ms,
        )

    # ------------------------------------------------------------------
    # Chain builders
    # ------------------------------------------------------------------

    def _run_legacy_qa(
        self,
        retrieval_qa: Any,
        retriever: BaseRetriever,
        examples: Sequence[Any],
        question: str,
    ) -> tuple[str, list[Document]]:
        from langchain_core.prompts import PromptTemplate

        prompt_text = self._prompt_builder.build_text_prompt(
            examples,
            question_variable="question",
            context_variable="context",
        )
        prompt = PromptTemplate(
            template=prompt_text,
            input_variables=["context", "question"],
        )
        chain = retrieval_qa.from_chain_type(
            llm=self._llm.inner,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt},
        )
        result = chain.invoke({"query": question})
        answer = result.get("result") or result.get("answer") or ""
        documents = result.get("source_documents") or []
        return str(answer), list(documents)

    def _run_modern_chain(
        self,
        retriever: BaseRetriever,
        examples: Sequence[Any],
        question: str,
    ) -> tuple[str, list[Document]]:
        from langchain_core.prompts import ChatPromptTemplate

        create_retrieval_chain = _load_create_retrieval_chain()
        create_stuff_documents_chain = _load_create_stuff_documents_chain()

        prompt_text = self._prompt_builder.build_text_prompt(
            examples,
            question_variable="input",
            context_variable="context",
        )
        prompt = ChatPromptTemplate.from_template(prompt_text)
        combine_chain = create_stuff_documents_chain(self._llm.inner, prompt)
        chain = create_retrieval_chain(retriever, combine_chain)
        result = chain.invoke({"input": question})
        answer = result.get("answer") or ""
        documents = result.get("context") or []
        return str(answer), list(documents)

    def _no_context(
        self,
        question: str,
        collection: str,
        started: float,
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
            embedding_ms=0,
            retrieval_ms=0,
            generation_ms=0,
        )

    def _filtered(
        self,
        question: str,
        collection: str,
        started: float,
        *,
        answer: str,
        security_action: str,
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
            embedding_ms=0,
            retrieval_ms=0,
            generation_ms=0,
            security_action=security_action,
        )


# ---------------------------------------------------------------------------
# Import shims for LangChain 1.x / legacy versions
# ---------------------------------------------------------------------------


def _load_retrieval_qa() -> Any | None:
    try:
        from langchain_classic.chains import RetrievalQA

        return RetrievalQA
    except ImportError:
        pass
    try:
        from langchain.chains import RetrievalQA

        return RetrievalQA
    except ImportError:
        return None


def _load_create_retrieval_chain() -> Any:
    try:
        from langchain.chains import create_retrieval_chain

        return create_retrieval_chain
    except ImportError:
        from langchain_classic.chains import create_retrieval_chain

        return create_retrieval_chain


def _load_create_stuff_documents_chain() -> Any:
    try:
        from langchain.chains.combine_documents import (
            create_stuff_documents_chain,
        )

        return create_stuff_documents_chain
    except ImportError:
        from langchain_classic.chains.combine_documents import (
            create_stuff_documents_chain,
        )

        return create_stuff_documents_chain


def _document_to_chunk(document: Document) -> RetrievedChunk:
    metadata: Mapping[str, Any] = document.metadata or {}
    raw_index = metadata.get("chunk_index")
    try:
        chunk_index = int(raw_index) if raw_index is not None else None
    except (TypeError, ValueError):
        chunk_index = None

    score = metadata.get("score")
    distance = metadata.get("distance")
    return RetrievedChunk(
        chunk_id=str(metadata.get("chunk_id") or ""),
        text=str(metadata.get("text") or document.page_content),
        source_path=str(metadata.get("source_path") or ""),
        title=str(metadata["title"]) if metadata.get("title") else None,
        section=str(metadata.get("section") or ""),
        chunk_index=chunk_index,
        score=float(score) if isinstance(score, (int, float)) else None,
        distance=float(distance) if isinstance(distance, (int, float)) else None,
        metadata=dict(metadata),
    )
