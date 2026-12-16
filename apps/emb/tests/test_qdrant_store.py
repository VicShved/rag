from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("qdrant_client")

from apps.emb.build_index import QdrantVectorStore, build_index  # noqa: E402
from apps.emb.config import Settings  # noqa: E402
from apps.emb.domain import BuildIndexCommand  # noqa: E402


class WordTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        return text.split()


class FakeEmbedder:
    model_name = "fake-model"
    native_dimension = 8
    max_seq_length = 512
    tokenizer = WordTokenizer()

    def embed_documents(self, texts):
        return [[float(index + 1) for index in range(8)] for _ in texts]

    def embed_query(self, text: str):
        return [1.0] * 8


def test_qdrant_roundtrip_and_stale_cleanup(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text(
        "# Title\n\n## Section\n\n" + "word " * 80,
        encoding="utf-8",
    )
    settings = Settings(
        project_root=tmp_path,
        allowed_input_roots=str(tmp_path),
        qdrant_local_path=tmp_path / "qdrant",
        records_dir=tmp_path / "records",
        store_records_artifact=False,
        default_embedding_model="fake-model",
    )
    store = QdrantVectorStore(settings)

    first = build_index(
        BuildIndexCommand(
            paths=[str(doc)],
            chunk_size=20,
            chunk_overlap=3,
            collection="test_collection",
        ),
        settings,
        embedder=FakeEmbedder(),
        vector_store=store,
    )

    assert first.total_chunks > 1
    assert store.count("test_collection") == first.total_chunks

    client = store._get_client()
    info = client.get_collection("test_collection")
    assert info.config.metadata["embedding_model"] == "fake-model"
    assert info.config.metadata["embedding_dim"] == 8
    assert info.config.metadata["distance"] == "cosine"
    assert info.config.metadata["embedding_query_prefix"] == "query:"
    assert info.config.metadata["embedding_document_prefix"] == "passage:"

    points, _ = client.scroll(
        "test_collection",
        limit=1,
        with_payload=False,
    )
    chunk_id = str(points[0].id)
    text, metadata = store.get_record("test_collection", chunk_id)
    assert text
    assert metadata["source_path"] == "doc.md"

    second = build_index(
        BuildIndexCommand(
            paths=[str(doc)],
            chunk_size=30,
            chunk_overlap=3,
            collection="test_collection",
        ),
        settings,
        embedder=FakeEmbedder(),
        vector_store=store,
    )

    assert second.deleted_stale > 0
    assert store.count("test_collection") == second.total_chunks


def test_qdrant_collection_metadata_rejects_another_model(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text("# Title\n\n" + "word " * 40, encoding="utf-8")
    settings = Settings(
        project_root=tmp_path,
        allowed_input_roots=str(tmp_path),
        qdrant_local_path=tmp_path / "qdrant",
        records_dir=tmp_path / "records",
        store_records_artifact=False,
        default_embedding_model="fake-model",
    )
    store = QdrantVectorStore(settings)
    build_index(
        BuildIndexCommand(
            paths=[str(doc)],
            chunk_size=20,
            chunk_overlap=3,
            collection="test_collection",
        ),
        settings,
        embedder=FakeEmbedder(),
        vector_store=store,
    )

    with pytest.raises(Exception, match="uses model"):
        build_index(
            BuildIndexCommand(
                paths=[str(doc)],
                chunk_size=20,
                chunk_overlap=3,
                collection="test_collection",
                model_name="another-model",
            ),
            settings,
            embedder=FakeEmbedder(),
            vector_store=store,
        )
