"""Prometheus metrics for the embedding/indexing service.

All metrics are process-local. If the service is run with multiple uvicorn
workers, each worker keeps its own queue and its own metric values; use one
worker or Prometheus multiprocess mode for a shared view.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

# ---------------------------------------------------------------------------
# Queue / jobs
# ---------------------------------------------------------------------------

JOBS_QUEUED = Gauge(
    "emb_index_jobs_queued",
    "Index jobs waiting for a worker",
)
JOBS_RUNNING = Gauge(
    "emb_index_jobs_running",
    "Index jobs currently running",
)
FILES_QUEUED = Gauge(
    "emb_index_files_queued",
    "Files belonging to queued index jobs",
)

JOBS_TOTAL = Counter(
    "emb_index_jobs_total",
    "Completed index jobs",
    ["status"],
)
ERRORS_TOTAL = Counter(
    "emb_index_errors_total",
    "Index job errors by code",
    ["code"],
)
FILES_TOTAL = Counter(
    "emb_index_files_total",
    "Files successfully indexed",
)
CHUNKS_TOTAL = Counter(
    "emb_index_chunks_total",
    "Chunks successfully indexed",
)

QUEUE_WAIT = Histogram(
    "emb_index_queue_wait_seconds",
    "Time between submitting and starting an index job",
    buckets=(0.01, 0.05, 0.1, 0.5, 1, 5, 15, 60, 300),
)

JOB_DURATION = Histogram(
    "emb_index_job_duration_seconds",
    "Processing time of all files in one index job",
    buckets=(0.1, 0.5, 1, 5, 10, 30, 60, 120, 300, 600, 1800, 3600),
)
JOB_DURATION_LAST = Gauge(
    "emb_index_job_duration_seconds_last",
    "Duration of the last completed index job, seconds",
)
LAST_JOB_FINISHED_TIMESTAMP = Gauge(
    "emb_index_last_job_finished_timestamp_seconds",
    "Unix timestamp when the last index job finished",
)
LAST_JOB_FILES = Gauge(
    "emb_index_last_job_files",
    "Number of files in the last index job",
)
LAST_JOB_CHUNKS = Gauge(
    "emb_index_last_job_chunks",
    "Number of chunks produced by the last index job",
)

# ---------------------------------------------------------------------------
# Embedding batches
# ---------------------------------------------------------------------------

EMBEDDING_BATCH_DURATION = Histogram(
    "emb_embedding_duration_seconds",
    "Time spent in one embed_documents batch call",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
)
EMBEDDING_DURATION_MIN = Gauge(
    "emb_embedding_duration_seconds_min",
    "Minimum embedding batch duration since process start, seconds",
)
EMBEDDING_DURATION_AVG = Gauge(
    "emb_embedding_duration_seconds_avg",
    "Average embedding batch duration since process start, seconds",
)
EMBEDDING_DURATION_MAX = Gauge(
    "emb_embedding_duration_seconds_max",
    "Maximum embedding batch duration since process start, seconds",
)
EMBEDDING_DURATION_LAST = Gauge(
    "emb_embedding_duration_seconds_last",
    "Duration of the last embedding batch, seconds",
)
EMBEDDING_LAST_PROCESSED_TIMESTAMP = Gauge(
    "emb_embedding_last_processed_timestamp_seconds",
    "Unix timestamp when the last embedding batch finished",
)

MODEL_LOAD_DURATION = Histogram(
    "emb_model_load_duration_seconds",
    "Time spent loading an embedding model",
    buckets=(0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300),
)

# ---------------------------------------------------------------------------
# Internal state
# ---------------------------------------------------------------------------

_job_lock = threading.Lock()
_embedding_lock = threading.Lock()

_embedding_count = 0
_embedding_total = 0.0
_embedding_min: float | None = None
_embedding_max: float | None = None


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def job_queued(file_count: int = 0) -> None:
    with _job_lock:
        JOBS_QUEUED.inc()
        if file_count > 0:
            FILES_QUEUED.inc(file_count)


def job_started(file_count: int = 0) -> None:
    with _job_lock:
        JOBS_QUEUED.dec()
        if file_count > 0:
            FILES_QUEUED.dec(file_count)
        JOBS_RUNNING.inc()


def observe_queue_wait(seconds: float) -> None:
    if seconds >= 0:
        QUEUE_WAIT.observe(seconds)


def job_finished(
    *,
    status: str,
    duration_seconds: float,
    file_count: int,
    chunks: int,
    error_code: str | None = None,
) -> None:
    with _job_lock:
        JOBS_RUNNING.dec()

    JOB_DURATION.observe(duration_seconds)
    JOB_DURATION_LAST.set(duration_seconds)
    LAST_JOB_FINISHED_TIMESTAMP.set(time.time())
    LAST_JOB_FILES.set(file_count)
    LAST_JOB_CHUNKS.set(chunks)
    JOBS_TOTAL.labels(status=status).inc()

    if status == "succeeded":
        FILES_TOTAL.inc(file_count)
        CHUNKS_TOTAL.inc(chunks)

    if error_code:
        ERRORS_TOTAL.labels(code=error_code).inc()


def observe_embedding_batch(seconds: float) -> None:
    global _embedding_count, _embedding_total, _embedding_min, _embedding_max

    if seconds < 0:
        return

    EMBEDDING_BATCH_DURATION.observe(seconds)
    EMBEDDING_DURATION_LAST.set(seconds)
    EMBEDDING_LAST_PROCESSED_TIMESTAMP.set(time.time())

    with _embedding_lock:
        _embedding_count += 1
        _embedding_total += seconds
        _embedding_min = seconds if _embedding_min is None else min(_embedding_min, seconds)
        _embedding_max = seconds if _embedding_max is None else max(_embedding_max, seconds)

        EMBEDDING_DURATION_MIN.set(_embedding_min)
        EMBEDDING_DURATION_AVG.set(_embedding_total / _embedding_count)
        EMBEDDING_DURATION_MAX.set(_embedding_max)


def observe_model_load(seconds: float) -> None:
    if seconds >= 0:
        MODEL_LOAD_DURATION.observe(seconds)


def render_metrics() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST


def snapshot() -> dict[str, Any]:
    """Small helper for tests/debugging; not used by the HTTP layer."""
    with _embedding_lock:
        return {
            "embedding_count": _embedding_count,
            "embedding_total": _embedding_total,
            "embedding_min": _embedding_min,
            "embedding_max": _embedding_max,
        }
