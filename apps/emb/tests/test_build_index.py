from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest

from apps.emb.build_index import (
    MarkdownChunker,
    build_index,
    resolve_input_paths,
    restore_chunk_text,
)
from apps.emb.config import Settings
from apps.emb.domain import (
    BuildIndexCommand,
    ChunkCorruptedError,
    EmbeddingRecord,
    InputPathError,
    SourceFileChangedError,
)


class WordTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        return text.split()


class FakeEmbedder:
    model_name = "fake-model"
    native_dimension = 8
    max_seq_length = 512
    tokenizer = WordTokenizer()

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_documents(self, texts):
        self.calls.append(list(texts))
        return [
            [float(index + 1) for index in range(self.native_dimension)]
            for _ in texts
        ]

    def embed_query(self, text: str):
        return [1.0] * self.native_dimension


class FakeVectorStore:
    def __init__(self) -> None:
        self.collections: dict[str, dict[str, EmbeddingRecord]] = {}

    def ensure_collection(self, params) -> None:
        self.collections.setdefault(params.collection, {})

    def upsert(self, collection: str, records) -> int:
        target = self.collections.setdefault(collection, {})
        for record in records:
            target[record.id] = record
        return len(records)

    def delete_stale(self, collection: str, source_path: str, keep_ids: set[str]) -> int:
        target = self.collections.setdefault(collection, {})
        stale = [
            chunk_id
            for chunk_id, record in target.items()
            if record.metadata.get("source_path") == source_path
            and chunk_id not in keep_ids
        ]
        for chunk_id in stale:
            del target[chunk_id]
        return len(stale)

    def drop_collection(self, collection: str) -> None:
        self.collections.pop(collection, None)

    def count(self, collection: str) -> int:
        return len(self.collections.get(collection, {}))

    def get_record(self, collection: str, chunk_id: str):
        record = self.collections.get(collection, {}).get(chunk_id)
        if record is None:
            return None
        return record.text, record.metadata

    def collection_info(self, collection: str):
        target = self.collections.get(collection, {})
        return {"name": collection, "count": len(target), "metadata": {}}


def make_settings(tmp_path: Path, **overrides) -> Settings:
    values = {
        "project_root": tmp_path,
        "allowed_input_roots": str(tmp_path),
        "records_dir": tmp_path / "records",
        "store_records_artifact": False,
        "default_embedding_model": "fake-model",
    }
    values.update(overrides)
    return Settings(**values)


def make_document(tmp_path: Path) -> Path:
    path = tmp_path / "doc.md"
    path.write_text(
        "# Title\n\n"
        "## Section One\n\n"
        + "word " * 80
        + "\n\n## Section Two\n\n"
        + "other " * 80,
        encoding="utf-8",
    )
    return path


def test_directory_scan_skips_readme(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("# Readme\n\nCorpus notes.", encoding="utf-8")
    (tmp_path / "doc.md").write_text("# Doc\n\nKnowledge.", encoding="utf-8")

    files = resolve_input_paths([str(tmp_path)], make_settings(tmp_path))

    assert [item.source_path for item in files] == ["doc.md"]


def test_build_index_stores_text_metadata_and_offsets(tmp_path: Path) -> None:
    path = make_document(tmp_path)
    settings = make_settings(tmp_path)
    embedder = FakeEmbedder()
    store = FakeVectorStore()

    result = build_index(
        BuildIndexCommand(
            paths=[str(path)],
            chunk_size=20,
            chunk_overlap=3,
            collection="test",
        ),
        settings,
        embedder=embedder,
        vector_store=store,
        chunker=MarkdownChunker(),
    )

    assert result.params.chunk_size == 20
    assert result.params.chunk_overlap == 3
    assert result.params.chunk_unit == "tokens"
    assert result.params.embedding_dim == 8
    assert result.params.normalize_embeddings is True
    assert result.total_chunks > 1
    assert store.count("test") == result.total_chunks

    source_text = path.read_text(encoding="utf-8")
    records = list(store.collections["test"].values())
    assert all(record.text for record in records)

    for record in records:
        metadata = record.metadata
        assert metadata["source_path"] == "doc.md"
        assert metadata["encoding"] == "utf-8"
        assert metadata["chunk_sha256"] == hashlib.sha256(
            record.text.encode("utf-8")
        ).hexdigest()
        assert source_text[metadata["char_start"] : metadata["char_end"]] == record.text
        assert len(record.embedding) == 8

    stored_text, stored_metadata = store.get_record("test", records[0].id)
    assert stored_text == records[0].text
    assert stored_metadata == records[0].metadata

    assert any("Section" in record.metadata["section"] for record in records)

    restored = restore_chunk_text(
        records[0].metadata,
        settings.input_roots,
        project_root=settings.project_root,
    )
    assert restored == records[0].text


def test_defaults_are_resolved_from_model(tmp_path: Path) -> None:
    path = make_document(tmp_path)
    settings = make_settings(tmp_path)
    store = FakeVectorStore()

    result = build_index(
        BuildIndexCommand(paths=[str(path)], collection="test"),
        settings,
        embedder=FakeEmbedder(),
        vector_store=store,
    )

    assert result.params.chunk_size == 510
    assert result.params.chunk_overlap == 76
    assert result.params.embedding_dim == 8
    assert result.params.collection == "test"
    assert result.params.distance == "cosine"
    assert result.params.write_mode == "upsert"


def test_dimension_is_truncated_and_normalized(tmp_path: Path) -> None:
    path = make_document(tmp_path)
    settings = make_settings(tmp_path)
    store = FakeVectorStore()

    build_index(
        BuildIndexCommand(
            paths=[str(path)],
            chunk_size=20,
            chunk_overlap=2,
            embedding_dim=4,
            collection="test",
        ),
        settings,
        embedder=FakeEmbedder(),
        vector_store=store,
    )

    for record in store.collections["test"].values():
        assert len(record.embedding) == 4
        norm = sum(value * value for value in record.embedding) ** 0.5
        assert norm == pytest.approx(1.0)


def test_embedding_batches_are_reported(tmp_path: Path) -> None:
    path = make_document(tmp_path)
    settings = make_settings(tmp_path, embedding_batch_size=3)
    store = FakeVectorStore()
    durations: list[float] = []

    result = build_index(
        BuildIndexCommand(
            paths=[str(path)],
            chunk_size=20,
            chunk_overlap=2,
            collection="test",
        ),
        settings,
        embedder=FakeEmbedder(),
        vector_store=store,
        on_embedding_batch=durations.append,
    )

    expected_batches = math.ceil(result.total_chunks / 3)
    assert len(durations) == expected_batches
    assert all(duration >= 0 for duration in durations)


def test_paths_outside_allowed_roots_are_rejected(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("# Outside", encoding="utf-8")

    settings = make_settings(
        tmp_path,
        allowed_input_roots=str(allowed),
    )

    with pytest.raises(InputPathError):
        resolve_input_paths([str(outside)], settings)


def test_stale_chunks_are_removed_on_reindex(tmp_path: Path) -> None:
    path = make_document(tmp_path)
    settings = make_settings(tmp_path)
    store = FakeVectorStore()
    store.collections["test"] = {
        "old-chunk": EmbeddingRecord(
            id="old-chunk",
            text="old",
            embedding=[0.0] * 8,
            metadata={"source_path": "doc.md"},
        )
    }

    result = build_index(
        BuildIndexCommand(
            paths=[str(path)],
            chunk_size=20,
            chunk_overlap=2,
            collection="test",
        ),
        settings,
        embedder=FakeEmbedder(),
        vector_store=store,
    )

    assert "old-chunk" not in store.collections["test"]
    assert store.count("test") == result.total_chunks
    assert result.deleted_stale == 1


def test_restore_detects_changed_source(tmp_path: Path) -> None:
    path = make_document(tmp_path)
    settings = make_settings(tmp_path)
    store = FakeVectorStore()

    build_index(
        BuildIndexCommand(
            paths=[str(path)],
            chunk_size=20,
            chunk_overlap=2,
            collection="test",
        ),
        settings,
        embedder=FakeEmbedder(),
        vector_store=store,
    )

    record = next(iter(store.collections["test"].values()))
    path.write_text(path.read_text(encoding="utf-8") + "\nchanged", encoding="utf-8")

    with pytest.raises(SourceFileChangedError):
        restore_chunk_text(
            record.metadata,
            settings.input_roots,
            project_root=settings.project_root,
        )


def test_restore_detects_corrupted_chunk_hash(tmp_path: Path) -> None:
    path = make_document(tmp_path)
    settings = make_settings(tmp_path)
    store = FakeVectorStore()

    build_index(
        BuildIndexCommand(
            paths=[str(path)],
            chunk_size=20,
            chunk_overlap=2,
            collection="test",
        ),
        settings,
        embedder=FakeEmbedder(),
        vector_store=store,
    )

    record = next(iter(store.collections["test"].values()))
    metadata = dict(record.metadata)
    metadata["chunk_sha256"] = "0" * 64

    with pytest.raises(ChunkCorruptedError):
        restore_chunk_text(
            metadata,
            settings.input_roots,
            project_root=settings.project_root,
        )
