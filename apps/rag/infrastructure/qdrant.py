"""Qdrant adapter for nearest-neighbour search.

The adapter reads the collection written by ``apps/emb``. It implements only
the operations the RAG domain needs (``RetrieverPort``), so the application
layer stays independent of Qdrant.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from apps.rag.config import Settings
from apps.rag.domain import (
    CollectionIncompatibleError,
    CollectionNotFoundError,
    CollectionSpec,
    InvalidQuestionError,
    MetadataValue,
    RetrievalError,
    RetrievedChunk,
    RetrieverPort,
)

_QDRANT_DISTANCE_NAME = {
    "Cosine": "cosine",
    "Euclid": "l2",
    "Dot": "ip",
    "Manhattan": "manhattan",
}


class QdrantRetriever(RetrieverPort):
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: Any = None
        self._models: Any = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Client / collection helpers
    # ------------------------------------------------------------------

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        with self._lock:
            if self._client is not None:
                return self._client
            try:
                from qdrant_client import QdrantClient, models
            except ImportError as exc:  # pragma: no cover - dependency guard
                raise RetrievalError(
                    "qdrant-client is not installed; run pip install -r requirements.txt"
                ) from exc

            self._models = models
            local_path = self._settings.resolved_qdrant_local_path
            if local_path is not None:
                local_path.mkdir(parents=True, exist_ok=True)
                self._client = QdrantClient(path=str(local_path))
            else:
                self._client = QdrantClient(
                    url=self._settings.qdrant_url,
                    api_key=self._settings.qdrant_api_key_value,
                    timeout=self._settings.qdrant_timeout,
                )
            return self._client

    def close(self) -> None:
        client = self._client
        self._client = None
        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass

    def _get_collection(self, collection: str) -> Any:
        client = self._get_client()
        try:
            return client.get_collection(collection)
        except Exception as exc:
            raise CollectionNotFoundError(
                f"collection {collection!r} is not available: {exc}"
            ) from exc

    @staticmethod
    def _vector_params(info: Any) -> Any:
        vectors = info.config.params.vectors
        if isinstance(vectors, dict):
            return next(iter(vectors.values()), None)
        return vectors

    def collection_spec(self, collection: str) -> CollectionSpec:
        info = self._get_collection(collection)
        metadata: Mapping[str, Any] = dict(info.config.metadata or {})
        vectors = self._vector_params(info)

        raw_dimension = metadata.get("embedding_dim")
        if raw_dimension is None:
            raw_dimension = getattr(vectors, "size", None)
        try:
            embedding_dim = int(raw_dimension) if raw_dimension is not None else None
        except (TypeError, ValueError):
            embedding_dim = None

        raw_distance = getattr(vectors, "distance", None)
        distance_value = getattr(raw_distance, "value", str(raw_distance))
        distance = _QDRANT_DISTANCE_NAME.get(str(distance_value), "cosine")
        if metadata.get("distance"):
            distance = str(metadata["distance"])

        raw_normalize = metadata.get("normalize_embeddings")
        if raw_normalize is None:
            normalize = self._settings.normalize_embeddings
        else:
            normalize = bool(raw_normalize)

        model = metadata.get("embedding_model") or self._settings.default_embedding_model

        try:
            count = int(
                self._get_client()
                .count(collection_name=collection, exact=True)
                .count
            )
        except Exception as exc:
            raise RetrievalError(
                f"cannot read collection {collection!r} statistics: {exc}"
            ) from exc

        return CollectionSpec(
            name=collection,
            embedding_model=str(model),
            embedding_dim=embedding_dim,
            normalize_embeddings=normalize,
            distance=distance,
            count=count,
            metadata=dict(metadata),
        )

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(
        self,
        collection: str,
        query_vector: Sequence[float],
        top_k: int,
        *,
        score_threshold: float | None = None,
        filters: Mapping[str, MetadataValue] | None = None,
    ) -> list[RetrievedChunk]:
        if top_k < 1:
            raise InvalidQuestionError("top_k must be positive")
        if not query_vector:
            raise RetrievalError("query vector is empty")

        spec = self.collection_spec(collection)
        if spec.embedding_dim is not None and len(query_vector) != spec.embedding_dim:
            raise CollectionIncompatibleError(
                f"query vector has {len(query_vector)} dimensions, "
                f"collection {collection!r} expects {spec.embedding_dim}"
            )

        query_filter = self._build_filter(filters)
        try:
            response = self._get_client().query_points(
                collection_name=collection,
                query=[float(value) for value in query_vector],
                limit=top_k,
                query_filter=query_filter,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            raise RetrievalError(
                f"Qdrant query failed for collection {collection!r}: {exc}"
            ) from exc

        chunks: list[RetrievedChunk] = []
        for point in response.points:
            payload = dict(point.payload or {})
            text = str(payload.pop("text", "") or "")
            distance, score = self._score(point.score, spec.distance)

            if (
                score_threshold is not None
                and score is not None
                and score < score_threshold
            ):
                continue

            chunks.append(
                self._make_chunk(
                    chunk_id=str(point.id),
                    text=text,
                    metadata=payload,
                    distance=distance,
                    score=score,
                )
            )

        return chunks

    def get_by_source(
        self,
        collection: str,
        source_path: str,
        *,
        limit: int = 20,
    ) -> list[RetrievedChunk]:
        if limit < 1:
            raise ValueError("limit must be positive")
        self._get_collection(collection)

        candidates = [source_path, Path(source_path).as_posix()]
        source_name = Path(source_path).name
        if source_name and source_name not in candidates:
            candidates.append(source_name)

        for candidate in candidates:
            chunks = self._scroll_by_filter(
                collection,
                key="source_path",
                value=candidate,
                limit=limit,
            )
            if chunks:
                return chunks

        # Indexes built with a different root may store only source_name.
        return self._scroll_by_filter(
            collection,
            key="source_name",
            value=source_name,
            limit=limit,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_filter(
        self,
        filters: Mapping[str, MetadataValue] | None,
    ) -> Any:
        if not filters:
            return None
        self._get_client()
        must = [
            self._models.FieldCondition(
                key=key,
                match=self._models.MatchValue(value=value),
            )
            for key, value in filters.items()
        ]
        return self._models.Filter(must=must)

    def _scroll_by_filter(
        self,
        collection: str,
        *,
        key: str,
        value: Any,
        limit: int,
    ) -> list[RetrievedChunk]:
        self._get_client()
        scroll_filter = self._models.Filter(
            must=[
                self._models.FieldCondition(
                    key=key,
                    match=self._models.MatchValue(value=value),
                )
            ]
        )
        try:
            points, _ = self._get_client().scroll(
                collection_name=collection,
                scroll_filter=scroll_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            raise RetrievalError(
                f"Qdrant scroll failed for collection {collection!r}: {exc}"
            ) from exc

        chunks: list[RetrievedChunk] = []
        for point in points:
            payload = dict(point.payload or {})
            text = str(payload.pop("text", "") or "")
            chunks.append(
                self._make_chunk(
                    chunk_id=str(point.id),
                    text=text,
                    metadata=payload,
                    distance=None,
                    score=None,
                )
            )
        chunks.sort(
            key=lambda chunk: chunk.chunk_index if chunk.chunk_index is not None else 0
        )
        return chunks

    @staticmethod
    def _make_chunk(
        *,
        chunk_id: str,
        text: str,
        metadata: Mapping[str, Any],
        distance: float | None,
        score: float | None,
    ) -> RetrievedChunk:
        raw_index = metadata.get("chunk_index")
        try:
            chunk_index = int(raw_index) if raw_index is not None else None
        except (TypeError, ValueError):
            chunk_index = None

        return RetrievedChunk(
            chunk_id=chunk_id,
            text=text,
            source_path=str(metadata.get("source_path") or ""),
            title=str(metadata["title"]) if metadata.get("title") else None,
            section=str(metadata.get("section") or ""),
            chunk_index=chunk_index,
            score=score,
            distance=distance,
            metadata=dict(metadata),
        )

    @staticmethod
    def _as_float(value: Any) -> float | None:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @classmethod
    def _score(
        cls,
        raw_score: Any,
        space: str,
    ) -> tuple[float | None, float | None]:
        """Return ``(distance, similarity)``; lower distance is always better."""

        value = cls._as_float(raw_score)
        if value is None:
            return None, None
        if space == "cosine":
            return 1.0 - value, value
        if space == "ip":
            return -value, value
        # Qdrant returns Euclidean distance directly: lower is better.
        return value, -value
