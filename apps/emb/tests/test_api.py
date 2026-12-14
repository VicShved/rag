from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from apps.emb.api import create_app
from apps.emb.config import Settings


class FakeJobManager:
    def __init__(self) -> None:
        self.submitted = None
        self.file_count = 0
        self.jobs: dict[str, dict] = {}

    def submit(self, command, settings, *, file_count: int = 0):
        self.submitted = (command, settings)
        self.file_count = file_count
        self.jobs["job_test"] = {
            "job_id": "job_test",
            "status": "queued",
            "created_at": "2026-01-01T00:00:00+00:00",
            "started_at": None,
            "finished_at": None,
            "file_count": file_count,
            "queue_wait_ms": None,
            "processing_ms": None,
            "total_ms": None,
            "progress": {
                "stage": "queued",
                "files_total": 0,
                "files_done": 0,
                "chunks_done": 0,
                "current_file": None,
            },
            "resolved_params": None,
            "result": None,
            "error": None,
        }
        return "job_test"

    def get(self, job_id: str):
        return self.jobs.get(job_id)

    def shutdown(self) -> None:
        pass


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        allowed_input_roots=str(tmp_path),
        records_dir=tmp_path / "records",
        store_records_artifact=False,
        default_embedding_model="fake-model",
    )


def make_document(tmp_path: Path) -> Path:
    path = tmp_path / "doc.md"
    path.write_text("# Title\n\nText", encoding="utf-8")
    return path


def test_queue_index_accepts_minimal_payload(tmp_path: Path) -> None:
    path = make_document(tmp_path)
    manager = FakeJobManager()
    app = create_app(settings=make_settings(tmp_path), job_manager=manager)

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/index",
            json={"paths": [str(path)]},
        )

    assert response.status_code == 202
    assert response.json()["job_id"] == "job_test"
    assert manager.submitted is not None
    command, _ = manager.submitted
    assert command.collection == "knowledge_base"
    assert command.distance == "cosine"
    assert command.write_mode == "upsert"
    assert command.chunk_size is None
    assert command.chunk_overlap is None
    assert command.embedding_dim is None
    assert manager.file_count == 1


def test_queue_index_rejects_path_outside_roots(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("# Outside", encoding="utf-8")

    manager = FakeJobManager()
    app = create_app(
        settings=make_settings(tmp_path).model_copy(
            update={"allowed_input_roots": str(allowed)}
        ),
        job_manager=manager,
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/index",
            json={"paths": [str(outside)]},
        )

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "input_path_error"
    assert manager.submitted is None


def test_queue_index_rejects_invalid_collection(tmp_path: Path) -> None:
    manager = FakeJobManager()
    app = create_app(settings=make_settings(tmp_path), job_manager=manager)

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/index",
            json={"paths": ["doc.md"], "collection": "x"},
        )

    assert response.status_code == 422


def test_queue_index_rejects_overlap_not_less_than_chunk_size(
    tmp_path: Path,
) -> None:
    manager = FakeJobManager()
    app = create_app(settings=make_settings(tmp_path), job_manager=manager)

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/index",
            json={
                "paths": ["doc.md"],
                "chunk_size": 100,
                "chunk_overlap": 100,
            },
        )

    assert response.status_code == 422


def test_job_status_and_health(tmp_path: Path) -> None:
    make_document(tmp_path)
    manager = FakeJobManager()
    app = create_app(settings=make_settings(tmp_path), job_manager=manager)

    with TestClient(app) as client:
        assert client.get("/api/v1/health").status_code == 200
        assert client.get("/api/v1/jobs/unknown").status_code == 404

        client.post("/api/v1/index", json={"paths": ["doc.md"]})
        response = client.get("/api/v1/jobs/job_test")

    assert response.status_code == 200
    assert response.json()["job_id"] == "job_test"
    assert response.json()["status"] == "queued"
