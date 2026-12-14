"""In-memory asynchronous job registry for index-building tasks."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from typing import Any

from apps.emb import metrics
from apps.emb.build_index import build_index
from apps.emb.config import Settings
from apps.emb.domain import BuildIndexCommand, BuildIndexResult, EmbError, Progress

LOGGER = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class JobRecord:
    job_id: str
    status: str = "queued"
    created_at: str = field(default_factory=_now)
    started_at: str | None = None
    finished_at: str | None = None
    file_count: int = 0
    queue_wait_ms: int | None = None
    processing_ms: int | None = None
    total_ms: int | None = None
    progress: Progress = field(default_factory=lambda: Progress(stage="queued"))
    result: BuildIndexResult | None = None
    error: dict[str, Any] | None = None
    queued_at_monotonic: float = field(default_factory=time.monotonic)


def _job_to_dict(job: JobRecord) -> dict[str, Any]:
    result = asdict(job.result) if job.result is not None else None
    resolved_params = None
    if result is not None:
        resolved_params = result.pop("params", None)

    return {
        "job_id": job.job_id,
        "status": job.status,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
        "file_count": job.file_count,
        "queue_wait_ms": job.queue_wait_ms,
        "processing_ms": job.processing_ms,
        "total_ms": job.total_ms,
        "progress": asdict(job.progress),
        "resolved_params": resolved_params,
        "result": result,
        "error": job.error,
    }


class JobManager:
    """Runs indexing jobs in a background thread pool.

    The registry is intentionally in-memory for the MVP: jobs are lost on
    restart, while records.jsonl artifacts remain on disk.
    """

    def __init__(self, max_workers: int = 1) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, max_workers),
            thread_name_prefix="emb-job",
        )
        self._jobs: dict[str, JobRecord] = {}
        self._futures: dict[str, Future[Any]] = {}
        self._lock = threading.Lock()

    def submit(
        self,
        command: BuildIndexCommand,
        settings: Settings,
        *,
        file_count: int = 0,
    ) -> str:
        job_id = f"job_{uuid.uuid4().hex}"
        command = replace(command, job_id=job_id)

        with self._lock:
            self._jobs[job_id] = JobRecord(
                job_id=job_id,
                file_count=file_count,
            )

        metrics.job_queued(file_count)
        future = self._executor.submit(self._run, job_id, command, settings)
        with self._lock:
            self._futures[job_id] = future

        return job_id

    def _run(
        self,
        job_id: str,
        command: BuildIndexCommand,
        settings: Settings,
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            file_count = job.file_count
            queued_at = job.queued_at_monotonic

        started_monotonic = time.monotonic()
        queue_wait = max(0.0, started_monotonic - queued_at)
        metrics.job_started(file_count)
        metrics.observe_queue_wait(queue_wait)

        self._update(
            job_id,
            status="running",
            started_at=_now(),
            queue_wait_ms=int(queue_wait * 1000),
            progress=Progress(stage="validating"),
        )

        def on_progress(progress: Progress) -> None:
            self._update(job_id, progress=progress)

        try:
            result = build_index(
                command,
                settings,
                progress_callback=on_progress,
                on_embedding_batch=metrics.observe_embedding_batch,
                on_model_load=metrics.observe_model_load,
            )
        except EmbError as exc:
            LOGGER.error("job %s failed: %s: %s", job_id, exc.code, exc.message)
            self._finish_failed(
                job_id,
                started_monotonic=started_monotonic,
                queued_at=queued_at,
                file_count=file_count,
                error={"code": exc.code, "message": exc.message},
            )
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.exception("job %s failed with an unexpected error", job_id)
            self._finish_failed(
                job_id,
                started_monotonic=started_monotonic,
                queued_at=queued_at,
                file_count=file_count,
                error={"code": "internal_error", "message": str(exc)},
            )
        else:
            finished_monotonic = time.monotonic()
            processing = finished_monotonic - started_monotonic
            total = finished_monotonic - queued_at
            indexed_files = len(result.files)

            metrics.job_finished(
                status="succeeded",
                duration_seconds=processing,
                file_count=indexed_files,
                chunks=result.total_chunks,
            )
            self._update(
                job_id,
                status="succeeded",
                finished_at=_now(),
                processing_ms=int(processing * 1000),
                total_ms=int(total * 1000),
                result=result,
                progress=Progress(
                    stage="done",
                    files_total=indexed_files,
                    files_done=indexed_files,
                    chunks_done=result.total_chunks,
                ),
            )

    def _finish_failed(
        self,
        job_id: str,
        *,
        started_monotonic: float,
        queued_at: float,
        file_count: int,
        error: dict[str, Any],
    ) -> None:
        finished_monotonic = time.monotonic()
        processing = finished_monotonic - started_monotonic
        total = finished_monotonic - queued_at

        metrics.job_finished(
            status="failed",
            duration_seconds=processing,
            file_count=file_count,
            chunks=0,
            error_code=str(error.get("code") or "unknown"),
        )
        self._update(
            job_id,
            status="failed",
            finished_at=_now(),
            processing_ms=int(processing * 1000),
            total_ms=int(total * 1000),
            error=error,
        )

    def _update(self, job_id: str, **updates: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            for key, value in updates.items():
                setattr(job, key, value)

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return _job_to_dict(job)

    def wait(self, job_id: str, timeout: float | None = None) -> dict[str, Any] | None:
        with self._lock:
            future = self._futures.get(job_id)
        if future is not None:
            future.result(timeout=timeout)
        return self.get(job_id)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=False)
