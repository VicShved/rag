"""Qdrant adapter for nearest-neighbour search.

The adapter reads the collection written by ``apps/emb``. It implements only
the operations the RAG domain needs (``RetrieverPort``), so the application
layer stays independent of Qdrant.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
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

_TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+")
_CYRILLIC_RE = re.compile(r"[а-яё]")

_STOPWORDS = {
    "а", "без", "более", "бы", "был", "была", "были", "было", "быть",
    "в", "вам", "вас", "весь", "во", "вот", "все", "всё", "вы", "где",
    "да", "даже", "для", "до", "его", "ее", "её", "если", "есть", "еще",
    "ещё", "же", "за", "здесь", "и", "из", "или", "им", "их", "к", "как",
    "какая", "какие", "какой", "когда", "кто", "куда", "ли", "меня",
    "мне", "может", "мы", "на", "надо", "наш", "не", "него", "нее",
    "неё", "нет", "ни", "но", "ну", "о", "об", "однако", "он", "она",
    "они", "оно", "от", "очень", "по", "под", "при", "с", "со", "так",
    "также", "такая", "такие", "такое", "такой", "там", "те", "тем",
    "то", "того", "тоже", "той", "только", "том", "ты", "у", "уже",
    "чего", "чей", "чем", "что", "чтобы", "чье", "чья", "эта", "эти",
    "это", "я", "находится", "называется", "расскажи", "скажи",
    "подскажи", "пожалуйста", "почему", "сколько", "стоит",
    "сегодня", "вчера", "завтра", "сейчас", "приготовить", "сделать",
    "найти", "получить", "использовать", "работать", "являться", "стать",
    "мочь", "хотеть", "знать", "видеть", "дать", "взять", "идти",
    "прийти", "говорить", "сказать", "думать", "понимать", "делать",
    "создать", "рассказать", "показать", "объяснить", "описать",
    "сравнить", "перечислить", "написать",
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do",
    "does", "for", "from", "how", "in", "is", "it", "of", "on", "or",
    "that", "the", "this", "to", "was", "what", "when", "where", "which",
    "who", "why", "with",
}


class _RussianTokenizer:
    """Lowercase, stopword and light-stem tokens for BM25."""

    def __init__(self) -> None:
        self._stemmer: Any = None
        try:
            import snowballstemmer

            self._stemmer = snowballstemmer.stemmer("russian")
        except Exception:  # noqa: BLE001 - stemming is optional
            self._stemmer = None

    def tokenize(self, text: str) -> list[str]:
        tokens: list[str] = []
        for raw in _TOKEN_RE.findall(text or ""):
            token = raw.lower()
            if len(token) < 2 or token in _STOPWORDS:
                continue
            if self._stemmer is not None and _CYRILLIC_RE.search(token):
                try:
                    token = self._stemmer.stemWord(token)
                except Exception:  # noqa: BLE001 - keep the raw token
                    pass
            if token and token not in _STOPWORDS:
                tokens.append(token)
        return tokens


@dataclass
class _LexicalIndex:
    count: int
    chunks: list[RetrievedChunk] = field(default_factory=list)
    bm25: Any = None
    vocabulary: set[str] = field(default_factory=set)


class QdrantRetriever(RetrieverPort):
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: Any = None
        self._models: Any = None
        self._lock = threading.Lock()
        self._lexical_lock = threading.Lock()
        self._lexical_cache: dict[str, _LexicalIndex] = {}
        self._tokenizer = _RussianTokenizer()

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
        query_text: str | None = None,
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

        if self._settings.retrieval_mode == "hybrid" and query_text:
            return self._hybrid_retrieve(
                collection,
                query_vector,
                top_k,
                query_text=query_text,
                spec=spec,
                score_threshold=score_threshold,
                filters=filters,
            )

        return self._dense_retrieve(
            collection,
            query_vector,
            top_k,
            spec=spec,
            score_threshold=score_threshold,
            filters=filters,
        )

    def _dense_retrieve(
        self,
        collection: str,
        query_vector: Sequence[float],
        limit: int,
        *,
        spec: CollectionSpec,
        score_threshold: float | None,
        filters: Mapping[str, MetadataValue] | None,
    ) -> list[RetrievedChunk]:
        query_filter = self._build_filter(filters)
        try:
            response = self._get_client().query_points(
                collection_name=collection,
                query=[float(value) for value in query_vector],
                limit=limit,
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

    def _hybrid_retrieve(
        self,
        collection: str,
        query_vector: Sequence[float],
        top_k: int,
        *,
        query_text: str,
        spec: CollectionSpec,
        score_threshold: float | None,
        filters: Mapping[str, MetadataValue] | None,
    ) -> list[RetrievedChunk]:
        dense_limit = max(top_k, self._settings.hybrid_dense_candidates)
        dense = self._dense_retrieve(
            collection,
            query_vector,
            dense_limit,
            spec=spec,
            score_threshold=None,
            filters=filters,
        )
        lexical = self._lexical_retrieve(
            collection,
            query_text,
            self._settings.hybrid_lexical_candidates,
            filters=filters,
        )

        # No lexical evidence means the question is outside the corpus.
        if not lexical:
            return []

        fused = self._rrf(
            dense,
            lexical,
            k=self._settings.hybrid_rrf_k,
            dense_weight=self._settings.hybrid_dense_weight,
            lexical_weight=self._settings.hybrid_lexical_weight,
        )
        chunks: list[RetrievedChunk] = []
        for hybrid_score, chunk in fused:
            if (
                score_threshold is not None
                and chunk.score is not None
                and chunk.score < score_threshold
            ):
                continue
            chunks.append(
                replace(
                    chunk,
                    metadata={
                        **chunk.metadata,
                        "hybrid_score": round(hybrid_score, 6),
                    },
                )
            )
            if len(chunks) >= top_k:
                break
        return chunks

    def _lexical_retrieve(
        self,
        collection: str,
        query_text: str,
        limit: int,
        *,
        filters: Mapping[str, MetadataValue] | None,
    ) -> list[RetrievedChunk]:
        tokens = list(dict.fromkeys(self._tokenizer.tokenize(query_text)))
        if not tokens:
            return []

        index = self._get_lexical_index(collection)
        if index.bm25 is None or not index.chunks:
            return []

        # A single generic word is not enough evidence for a multi-word
        # question; this is the main guard against answering out-of-corpus
        # questions with dense-only noise.
        matched = [token for token in tokens if token in index.vocabulary]
        if not matched:
            return []
        if len(tokens) >= 2 and len(matched) < 2:
            return []

        scores = index.bm25.get_scores(tokens)
        if len(scores) == 0 or float(max(scores)) <= 0:
            return []

        order = sorted(
            range(len(scores)),
            key=lambda position: float(scores[position]),
            reverse=True,
        )
        chunks: list[RetrievedChunk] = []
        for position in order:
            score = float(scores[position])
            if score <= 0:
                break
            chunk = index.chunks[position]
            if filters and any(
                chunk.metadata.get(key) != value
                for key, value in filters.items()
            ):
                continue
            chunks.append(
                replace(
                    chunk,
                    score=None,
                    distance=None,
                    metadata={**chunk.metadata, "bm25_score": score},
                )
            )
            if len(chunks) >= limit:
                break
        return chunks

    def _get_lexical_index(self, collection: str) -> _LexicalIndex:
        client = self._get_client()
        try:
            count = int(client.count(collection_name=collection, exact=True).count)
        except Exception as exc:
            raise RetrievalError(
                f"cannot count collection {collection!r}: {exc}"
            ) from exc

        with self._lexical_lock:
            cached = self._lexical_cache.get(collection)
            if cached is not None and cached.count == count:
                return cached

            points: list[Any] = []
            offset: Any = None
            while True:
                batch, offset = client.scroll(
                    collection_name=collection,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                points.extend(batch)
                if offset is None:
                    break

            chunks: list[RetrievedChunk] = []
            corpus: list[list[str]] = []
            vocabulary: set[str] = set()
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
                tokens = self._tokenizer.tokenize(text)
                corpus.append(tokens)
                vocabulary.update(tokens)

            try:
                from rank_bm25 import BM25Okapi
            except ImportError as exc:  # pragma: no cover - dependency guard
                raise RetrievalError(
                    "rank-bm25 is not installed; run pip install -r requirements.txt"
                ) from exc

            index = _LexicalIndex(
                count=count,
                chunks=chunks,
                bm25=BM25Okapi(corpus) if corpus else None,
                vocabulary=vocabulary,
            )
            self._lexical_cache[collection] = index
            return index

    @staticmethod
    def _rrf(
        dense: Sequence[RetrievedChunk],
        lexical: Sequence[RetrievedChunk],
        *,
        k: int,
        dense_weight: float,
        lexical_weight: float,
    ) -> list[tuple[float, RetrievedChunk]]:
        scores: dict[str, float] = {}
        chunks: dict[str, RetrievedChunk] = {}
        for rank, chunk in enumerate(dense, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + (
                dense_weight / (k + rank)
            )
            chunks.setdefault(chunk.chunk_id, chunk)
        for rank, chunk in enumerate(lexical, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + (
                lexical_weight / (k + rank)
            )
            chunks.setdefault(chunk.chunk_id, chunk)
        return sorted(
            ((score, chunks[chunk_id]) for chunk_id, score in scores.items()),
            key=lambda item: item[0],
            reverse=True,
        )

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
