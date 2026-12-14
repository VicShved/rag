from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("qdrant_client")

from apps.rag.config import Settings
from apps.rag.infrastructure.qdrant import QdrantRetriever

ID_A = "00000000-0000-0000-0000-000000000001"
ID_B = "00000000-0000-0000-0000-000000000002"


def test_qdrant_retriever_reads_collection_metadata_and_chunks(
    tmp_path: Path,
) -> None:
    from qdrant_client import QdrantClient, models

    qdrant_path = tmp_path / "qdrant"
    client = QdrantClient(path=str(qdrant_path))
    client.create_collection(
        "knowledge_base",
        vectors_config=models.VectorParams(
            size=2,
            distance=models.Distance.COSINE,
        ),
        metadata={
            "embedding_model": "fake-model",
            "embedding_dim": 2,
            "normalize_embeddings": True,
            "distance": "cosine",
        },
    )
    client.upsert(
        "knowledge_base",
        points=[
            models.PointStruct(
                id=ID_A,
                vector=[1.0, 0.0],
                payload={
                    "text": "Первый документ",
                    "source_path": "knowledge_base/a.md",
                    "source_name": "a.md",
                    "title": "A",
                    "section": "Раздел",
                    "chunk_index": 0,
                },
            ),
            models.PointStruct(
                id=ID_B,
                vector=[0.0, 1.0],
                payload={
                    "text": "Второй документ",
                    "source_path": "knowledge_base/b.md",
                    "source_name": "b.md",
                    "title": "B",
                    "section": "Раздел",
                    "chunk_index": 0,
                },
            ),
        ],
        wait=True,
    )
    client.close()

    settings = Settings(
        project_root=tmp_path,
        qdrant_local_path=qdrant_path,
    )
    retriever = QdrantRetriever(settings)

    spec = retriever.collection_spec("knowledge_base")
    assert spec.embedding_model == "fake-model"
    assert spec.embedding_dim == 2
    assert spec.normalize_embeddings is True
    assert spec.distance == "cosine"
    assert spec.count == 2

    chunks = retriever.retrieve("knowledge_base", [1.0, 0.0], 1)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == ID_A
    assert chunks[0].source_path == "knowledge_base/a.md"
    assert chunks[0].score == pytest.approx(1.0)
    assert chunks[0].distance == pytest.approx(0.0)

    by_source = retriever.get_by_source(
        "knowledge_base",
        "knowledge_base/b.md",
    )
    assert by_source[0].text == "Второй документ"

    filtered = retriever.retrieve(
        "knowledge_base",
        [1.0, 0.0],
        5,
        filters={"source_path": "knowledge_base/b.md"},
    )
    assert [chunk.chunk_id for chunk in filtered] == [ID_B]
