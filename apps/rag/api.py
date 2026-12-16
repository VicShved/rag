"""FastAPI presentation layer for the RAG service."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from apps.rag.config import Settings, get_settings
from apps.rag.container import RagContainer, create_container
from apps.rag.domain import (
    FewShotExample,
    MetadataValue,
    RagAnswer,
    RagError,
    RagPipelinePort,
    RagQuestion,
    RetrievedChunk,
    validate_collection_name,
)

LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=4000)
    collection: str = "knowledge_base"
    top_k: int | None = Field(default=None, ge=1, le=50)
    score_threshold: float | None = None
    filters: dict[str, MetadataValue] | None = None

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        item = value.strip()
        if not item:
            raise ValueError("question must not be empty")
        return item

    @field_validator("collection")
    @classmethod
    def validate_collection(cls, value: str) -> str:
        try:
            validate_collection_name(value)
        except RagError as exc:
            raise ValueError(exc.message) from exc
        return value

    def to_domain(self) -> RagQuestion:
        return RagQuestion(
            question=self.question,
            collection=self.collection,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
            filters=self.filters,
        )


class SourceResponse(BaseModel):
    chunk_id: str
    source_path: str
    title: str | None = None
    section: str = ""
    chunk_index: int | None = None
    score: float | None = None
    distance: float | None = None
    text: str

    @classmethod
    def from_domain(cls, chunk: RetrievedChunk) -> SourceResponse:
        return cls(
            chunk_id=chunk.chunk_id,
            source_path=chunk.source_path,
            title=chunk.title,
            section=chunk.section,
            chunk_index=chunk.chunk_index,
            score=chunk.score,
            distance=chunk.distance,
            text=chunk.text,
        )


class AnswerResponse(BaseModel):
    answer: str
    question: str
    collection: str
    sources: list[SourceResponse]
    model: str | None
    usage: dict[str, int]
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

    @classmethod
    def from_domain(cls, result: RagAnswer) -> AnswerResponse:
        return cls(
            answer=result.answer,
            question=result.question,
            collection=result.collection,
            sources=[SourceResponse.from_domain(chunk) for chunk in result.sources],
            model=result.model,
            usage=dict(result.usage),
            engine=result.engine,
            status=result.status,
            few_shot_example_ids=list(result.few_shot_example_ids),
            elapsed_ms=result.elapsed_ms,
            embedding_ms=result.embedding_ms,
            retrieval_ms=result.retrieval_ms,
            generation_ms=result.generation_ms,
            security_action=result.security_action,
            filtered_chunks=result.filtered_chunks,
            sanitized_chunks=result.sanitized_chunks,
        )


class FewShotExampleResponse(BaseModel):
    id: str
    question: str
    answer: str
    source_path: str
    chunk_id: str | None = None
    context: str

    @classmethod
    def from_domain(cls, example: FewShotExample) -> FewShotExampleResponse:
        return cls(
            id=example.id,
            question=example.question,
            answer=example.answer,
            source_path=example.source_path,
            chunk_id=example.chunk_id,
            context=example.context,
        )


class ExamplesResponse(BaseModel):
    collection: str
    examples: list[FewShotExampleResponse]


class CollectionResponse(BaseModel):
    name: str
    count: int
    embedding_model: str
    embedding_dim: int | None
    normalize_embeddings: bool
    distance: str


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_container(request: Request) -> RagContainer:
    return request.app.state.container


def get_pipeline(request: Request) -> RagPipelinePort:
    pipeline = request.app.state.pipeline
    if pipeline is None:
        # Build the LLM/chain on the first query, not at startup. This keeps
        # /health and /docs available even if an API key is not configured yet.
        pipeline = request.app.state.container.pipeline
        request.app.state.pipeline = pipeline
    return pipeline


router = APIRouter(prefix="/api/v1")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post(
    "/query",
    response_model=AnswerResponse,
    summary="Ask a question over the knowledge base",
)
@router.post(
    "/ask",
    response_model=AnswerResponse,
    include_in_schema=False,
)
def query(
    payload: QueryRequest,
    pipeline: RagPipelinePort = Depends(get_pipeline),  # noqa: B008
) -> AnswerResponse:
    result = pipeline.answer(payload.to_domain())
    return AnswerResponse.from_domain(result)


@router.get(
    "/health",
    summary="Health check and effective configuration",
)
def health(
    settings: Settings = Depends(get_app_settings),  # noqa: B008
    container: RagContainer = Depends(get_container),  # noqa: B008
) -> dict[str, Any]:
    return {
        "status": "ok",
        "app": settings.app_name,
        "engine": settings.rag_engine,
        "llm_provider": settings.llm_provider,
        "llm_model": container.llm_display_model(),
        "vector_store": settings.vector_store,
        "qdrant_url": settings.qdrant_url,
        "retrieval_mode": settings.retrieval_mode,
        "default_collection": settings.default_collection,
        "embedding_model": settings.default_embedding_model,
        "few_shot_enabled": settings.few_shot_enabled,
        "security_enabled": settings.security_enabled,
        "security_layers": {
            "pre_prompt": settings.security_enabled
            and settings.security_pre_prompt,
            "filter_questions": settings.security_enabled
            and settings.security_filter_questions,
            "filter_chunks": settings.security_enabled
            and settings.security_filter_chunks,
            "sanitize_context": settings.security_enabled
            and settings.security_sanitize_context,
            "output_guard": settings.security_enabled
            and settings.security_output_guard,
        },
    }


@router.get(
    "/collections/{collection}",
    response_model=CollectionResponse,
    summary="Get collection statistics and embedding metadata",
)
def get_collection(
    collection: str,
    container: RagContainer = Depends(get_container),  # noqa: B008
) -> CollectionResponse:
    validate_collection_name(collection)
    spec = container.retriever.collection_spec(collection)
    return CollectionResponse(
        name=spec.name,
        count=spec.count,
        embedding_model=spec.embedding_model,
        embedding_dim=spec.embedding_dim,
        normalize_embeddings=spec.normalize_embeddings,
        distance=spec.distance,
    )


@router.get(
    "/examples",
    response_model=ExamplesResponse,
    summary="Show few-shot examples grounded in the collection",
)
def get_examples(
    collection: str = Query(default="knowledge_base"),
    question: str = Query(default="", max_length=4000),
    limit: int = Query(default=2, ge=0, le=10),
    settings: Settings = Depends(get_app_settings),  # noqa: B008
    container: RagContainer = Depends(get_container),  # noqa: B008
) -> ExamplesResponse:
    validate_collection_name(collection)

    if not settings.few_shot_enabled:
        return ExamplesResponse(collection=collection, examples=[])

    examples = container.few_shot_provider.get_examples(
        collection,
        question,
        limit=limit,
    )
    return ExamplesResponse(
        collection=collection,
        examples=[FewShotExampleResponse.from_domain(item) for item in examples],
    )


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------


def create_app(
    settings: Settings | None = None,
    *,
    container: RagContainer | None = None,
    pipeline: RagPipelinePort | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings or get_settings()
        app.state.container = container or create_container(app.state.settings)
        app.state.pipeline = pipeline
        yield

    app = FastAPI(
        title="RAG Service",
        version="0.1.0",
        description=(
            "Retrieval-Augmented Generation over the knowledge_base Qdrant "
            "collection with few-shot prompting and Chain-of-Thought."
        ),
        lifespan=lifespan,
    )

    @app.exception_handler(RagError)
    async def rag_error_handler(request: Request, exc: RagError) -> JSONResponse:
        LOGGER.warning("RAG request failed [%s]: %s", exc.code, exc.message)
        return JSONResponse(
            status_code=exc.http_status,
            content={"detail": {"code": exc.code, "message": exc.message}},
        )

    app.include_router(router)
    return app


app = create_app()
