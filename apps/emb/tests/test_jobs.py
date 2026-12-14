from __future__ import annotations

from pathlib import Path

from apps.emb.config import Settings
from apps.emb.domain import (
    BuildIndexCommand,
    BuildIndexResult,
    Progress,
    ResolvedParams,
)
from apps.emb.jobs import JobManager


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        allowed_input_roots=str(tmp_path),
        records_dir=tmp_path / "records",
        store_records_artifact=False,
    )


def test_job_manager_completes_a_job(tmp_path: Path, monkeypatch) -> None:
    import apps.emb.jobs as jobs

    def fake_build_index(command, settings, progress_callback=None, **kwargs):
        if progress_callback is not None:
            progress_callback(
                Progress(
                    stage="done",
                    files_total=1,
                    files_done=1,
                    chunks_done=3,
                )
            )
        return BuildIndexResult(
            params=ResolvedParams(
                model_name="fake-model",
                chunk_size=100,
                chunk_overlap=15,
                chunk_unit="tokens",
                embedding_dim=8,
                collection="test",
                distance="cosine",
                write_mode="upsert",
                normalize_embeddings=True,
            ),
            files=[],
            total_chunks=3,
            upserted=3,
            deleted_stale=0,
            elapsed_ms=1,
            records_path=None,
        )

    monkeypatch.setattr(jobs, "build_index", fake_build_index)

    manager = JobManager(max_workers=1)
    try:
        job_id = manager.submit(
            BuildIndexCommand(paths=["doc.md"], collection="test"),
            make_settings(tmp_path),
            file_count=1,
        )
        job = manager.wait(job_id, timeout=5)
    finally:
        manager.shutdown()

    assert job is not None
    assert job["status"] == "succeeded"
    assert job["resolved_params"]["model_name"] == "fake-model"
    assert job["result"]["total_chunks"] == 3
    assert job["error"] is None
    assert job["file_count"] == 1
    assert job["processing_ms"] is not None
    assert job["total_ms"] is not None
    assert job["processing_ms"] >= 0
    assert job["total_ms"] >= job["processing_ms"]
