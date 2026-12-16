from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from apps.emb import metrics
from apps.emb.api import create_app
from apps.emb.config import Settings
from apps.emb.tests.test_api import FakeJobManager


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        allowed_input_roots=str(tmp_path),
        records_dir=tmp_path / "records",
        store_records_artifact=False,
    )


def test_metrics_endpoint_exposes_expected_series(tmp_path: Path) -> None:
    metrics.observe_embedding_batch(0.25)
    app = create_app(settings=make_settings(tmp_path), job_manager=FakeJobManager())

    with TestClient(app) as client:
        response = client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")

    body = response.text
    assert "emb_index_jobs_queued" in body
    assert "emb_index_files_queued" in body
    assert "emb_embedding_duration_seconds" in body
    assert "emb_embedding_duration_seconds_min" in body
    assert "emb_embedding_duration_seconds_avg" in body
    assert "emb_embedding_duration_seconds_max" in body
    assert "emb_embedding_duration_seconds_last" in body
    assert "emb_embedding_last_processed_timestamp_seconds" in body
    assert "emb_index_job_duration_seconds" in body
    assert "emb_index_job_duration_seconds_last" in body
    assert "emb_index_last_job_finished_timestamp_seconds" in body
    assert "emb_model_load_duration_seconds" in body
