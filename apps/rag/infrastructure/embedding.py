"""Embedding adapter that mirrors the model used when the index was built.

The index is produced by ``apps.emb``. To guarantee that queries and documents
live in the same vector space, this adapter reuses the exact same HuggingFace
embedder and the same truncation/normalization helpers from that package.
"""

from __future__ import annotations

import threading
from typing import Any

from apps.rag.config import Settings
from apps.rag.domain import (
    CollectionIncompatibleError,
    CollectionSpec,
    EmbedderPort,
    EmbeddingError,
    EmbeddingProviderPort,
)


class CollectionEmbedder(EmbedderPort):
    """Wraps the indexing embedder and applies collection-specific post-processing."""

    def __init__(
        self,
        inner: Any,
        spec: CollectionSpec,
        apply_params: Any,
    ) -> None:
        self._inner = inner
        self._apply_params = apply_params
        self.model_name = spec.embedding_model
        self.native_dimension = int(inner.native_dimension)
        self.target_dimension = spec.embedding_dim or self.native_dimension
        self.normalize_embeddings = spec.normalize_embeddings

        if self.target_dimension > self.native_dimension:
            raise CollectionIncompatibleError(
                f"collection {spec.name!r} requests {self.target_dimension} dimensions, "
                f"but model {self.model_name!r} produces {self.native_dimension}"
            )

    def embed_query(self, text: str) -> list[float]:
        try:
            raw = self._inner.embed_query(text)
            vectors = self._apply_params(
                [raw],
                native_dimension=self.native_dimension,
                target_dimension=self.target_dimension,
                normalize=self.normalize_embeddings,
            )
        except CollectionIncompatibleError:
            raise
        except Exception as exc:
            raise EmbeddingError(
                f"cannot embed query with {self.model_name!r}: {exc}"
            ) from exc
        return [float(value) for value in vectors[0]]


class HuggingFaceEmbeddingProvider(EmbeddingProviderPort):
    """Loads and caches embedders per (model, dimension, normalization)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._cache: dict[tuple[Any, ...], CollectionEmbedder] = {}
        self._lock = threading.Lock()

    def get_embedder(self, spec: CollectionSpec) -> EmbedderPort:
        key = (
            spec.embedding_model,
            spec.embedding_dim,
            spec.normalize_embeddings,
        )
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                return cached

            # Imported lazily: application/domain tests and API tests should
            # not require torch / sentence-transformers.
            from apps.emb.build_index import (
                apply_embedding_params,
                get_huggingface_embedder,
            )
            from apps.emb.config import Settings as EmbSettings

            query_prefix = spec.metadata.get("embedding_query_prefix")
            document_prefix = spec.metadata.get("embedding_document_prefix")
            if query_prefix is None:
                query_prefix = self._settings.embedding_query_prefix
            if document_prefix is None:
                document_prefix = self._settings.embedding_document_prefix

            emb_settings = EmbSettings(
                project_root=self._settings.project_root,
                default_embedding_model=spec.embedding_model,
                embedding_device=self._settings.embedding_device,
                embedding_batch_size=self._settings.embedding_batch_size,
                embedding_max_seq_length=self._settings.embedding_max_seq_length,
                embedding_query_prefix=str(query_prefix),
                embedding_document_prefix=str(document_prefix),
                trust_remote_code=self._settings.trust_remote_code,
                model_cache_dir=self._settings.resolved_model_cache_dir,
                normalize_embeddings=spec.normalize_embeddings,
            )

            try:
                inner = get_huggingface_embedder(emb_settings, spec.embedding_model)
            except Exception as exc:
                raise EmbeddingError(
                    f"cannot load embedding model {spec.embedding_model!r}: {exc}"
                ) from exc

            embedder = CollectionEmbedder(inner, spec, apply_embedding_params)
            self._cache[key] = embedder
            return embedder
