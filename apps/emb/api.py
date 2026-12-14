"""FastAPI presentation layer for the embedding service."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from apps.emb import metrics
from apps.emb.build_index import create_vector_store, resolve_input_paths
from apps.emb.config import Settings, get_settings
from apps.emb.domain import (
    BuildIndexCommand,
    ChunkCorruptedError,
    CollectionMismatchError,
    ConfigError,
    EmbError,
    InputPathError,
    InvalidParameterError,
    ModelLoadError,
    SourceEncodingError,
    SourceFileChangedError,
    UnsupportedFileTypeError,
    VectorStoreError,
    validate_collection_name,
)
from apps.emb.jobs import JobManager

LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class IndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    paths: list[str] = Field(min_length=1, max_length=1000)
    model_name: str | None = None
    chunk_size: int | None = Field(default=None, ge=1)
    chunk_overlap: int | None = Field(default=None, ge=0)
    embedding_dim: int | None = Field(default=None, ge=1)
    collection: str = "knowledge_base"
    distance: Literal["cosine", "l2", "ip"] = "cosine"
    write_mode: Literal["upsert", "replace"] = "upsert"
    normalize_embeddings: bool = True

    @field_validator("paths")
    @classmethod
    def validate_paths(cls, values: list[str]) -> list[str]:
        normalized: list[str] = []
        for value in values:
            item = value.strip()
            if not item:
                raise ValueError("paths must not contain empty values")
            if "\x00" in item:
                raise ValueError("paths must not contain null bytes")
            normalized.append(item)
        return normalized

    @field_validator("model_name")
    @classmethod
    def normalize_model_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        item = value.strip()
        return item or None

    @model_validator(mode="after")
    def validate_parameters(self) -> "IndexRequest":
        try:
            validate_collection_name(self.collection)
        except InvalidParameterError as exc:
            raise ValueError(exc.message) from exc

        if (
            self.chunk_size is not None
            and self.chunk_overlap is not None
            and self.chunk_overlap >= self.chunk_size
        ):
            raise ValueError("chunk_overlap must be less than chunk_size")
        return self

    def to_command(self) -> BuildIndexCommand:
        return BuildIndexCommand(
            paths=tuple(self.paths),
            model_name=self.model_name,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            embedding_dim=self.embedding_dim,
            collection=self.collection,
            distance=self.distance,
            write_mode=self.write_mode,
            normalize_embeddings=self.normalize_embeddings,
        )


class IndexAcceptedResponse(BaseModel):
    job_id: str
    status: str
    status_url: str


class JobResponse(BaseModel):
    job_id: str
    status: str
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    file_count: int = 0
    queue_wait_ms: int | None = None
    processing_ms: int | None = None
    total_ms: int | None = None
    progress: dict[str, Any]
    resolved_params: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None


class ChunkResponse(BaseModel):
    chunk_id: str
    text: str
    metadata: dict[str, Any]


class CollectionResponse(BaseModel):
    name: str
    count: int
    metadata: dict[str, Any]


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_job_manager(request: Request) -> JobManager:
    return request.app.state.job_manager


def _error_status(exc: EmbError) -> int:
    if isinstance(
        exc,
        (
            InputPathError,
            UnsupportedFileTypeError,
            SourceEncodingError,
            InvalidParameterError,
        ),
    ):
        return 422
    if isinstance(exc, (CollectionMismatchError, SourceFileChangedError, ChunkCorruptedError)):
        return 409
    if isinstance(exc, (ConfigError, ModelLoadError)):
        return 500
    if isinstance(exc, VectorStoreError):
        return 502
    return 400


router = APIRouter(prefix="/api/v1")


@router.post(
    "/index",
    status_code=202,
    response_model=IndexAcceptedResponse,
    summary="Queue a markdown indexing job",
)
def queue_index(
    payload: IndexRequest,
    settings: Settings = Depends(get_app_settings),
    manager: JobManager = Depends(get_job_manager),
) -> IndexAcceptedResponse:
    # Fail fast on bad paths; model-dependent validation happens in the job.
    input_files = resolve_input_paths(payload.paths, settings)
    job_id = manager.submit(
        payload.to_command(),
        settings,
        file_count=len(input_files),
    )
    return IndexAcceptedResponse(
        job_id=job_id,
        status="queued",
        status_url=f"/api/v1/jobs/{job_id}",
    )


@router.get(
    "/jobs/{job_id}",
    response_model=JobResponse,
    summary="Get indexing job status",
)
def get_job(
    job_id: str,
    manager: JobManager = Depends(get_job_manager),
) -> dict[str, Any]:
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job


@router.get(
    "/jobs/{job_id}/records",
    summary="Download intermediate embeddings records as JSONL",
)
def get_job_records(
    job_id: str,
    manager: JobManager = Depends(get_job_manager),
) -> FileResponse:
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")

    result = job.get("result") or {}
    records_path = result.get("records_path")
    if not records_path or not Path(records_path).is_file():
        raise HTTPException(status_code=404, detail="records artifact not found")

    return FileResponse(
        records_path,
        media_type="application/x-ndjson",
        filename=Path(records_path).name,
    )


@router.get(
    "/chunks/{chunk_id}",
    response_model=ChunkResponse,
    summary="Get a chunk stored in the vector database",
)
def get_chunk(
    chunk_id: str,
    collection: str = Query(default="knowledge_base"),
    settings: Settings = Depends(get_app_settings),
) -> ChunkResponse:
    try:
        validate_collection_name(collection)
    except InvalidParameterError as exc:
        raise HTTPException(status_code=422, detail=exc.message) from exc

    store = create_vector_store(settings)
    record = store.get_record(collection, chunk_id)
    if record is None:
        raise HTTPException(status_code=404, detail="chunk not found")

    text, metadata = record
    return ChunkResponse(
        chunk_id=chunk_id,
        text=text or "",
        metadata=dict(metadata),
    )


@router.get(
    "/collections/{collection}",
    response_model=CollectionResponse,
    summary="Get collection statistics",
)
def get_collection(
    collection: str,
    settings: Settings = Depends(get_app_settings),
) -> CollectionResponse:
    try:
        validate_collection_name(collection)
    except InvalidParameterError as exc:
        raise HTTPException(status_code=422, detail=exc.message) from exc

    store = create_vector_store(settings)
    try:
        info = store.collection_info(collection)
    except Exception as exc:
        raise HTTPException(
            status_code=404,
            detail=f"collection not found: {collection}",
        ) from exc
    return CollectionResponse(**info)


@router.get("/health", summary="Health check")
def health(settings: Settings = Depends(get_app_settings)) -> dict[str, Any]:
    return {
        "status": "ok",
        "app": settings.app_name,
        "vector_store": settings.vector_store,
        "qdrant_url": settings.qdrant_url,
        "default_embedding_model": settings.default_embedding_model,
    }


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------


def create_app(
    settings: Settings | None = None,
    job_manager: JobManager | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings or get_settings()
        app.state.job_manager = job_manager or JobManager(
            max_workers=app.state.settings.job_max_workers
        )
        try:
            yield
        finally:
            if job_manager is None:
                app.state.job_manager.shutdown()

    app = FastAPI(
        title="Embedding Index Service",
        version="0.1.0",
        description="Markdown chunking, embedding and vector index building.",
        lifespan=lifespan,
    )

    @app.exception_handler(EmbError)
    async def emb_error_handler(request: Request, exc: EmbError) -> JSONResponse:
        return JSONResponse(
            status_code=_error_status(exc),
            content={"detail": {"code": exc.code, "message": exc.message}},
        )

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        payload, content_type = metrics.render_metrics()
        return Response(content=payload, media_type=content_type)

    app.include_router(router)
    return app


app = create_app()
