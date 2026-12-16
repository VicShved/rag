"""Markdown indexing pipeline: load -> chunk -> embed -> persist.

The module deliberately keeps the pipeline and the Qdrant adapter in one
place, as requested. Framework-free types live in ``domain.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from apps.emb.config import Settings, get_settings
from apps.emb.domain import (
    BuildIndexCommand,
    BuildIndexResult,
    Chunk,
    ChunkCorruptedError,
    ChunkingError,
    CollectionMismatchError,
    ConfigError,
    EmbedderPort,
    EmbeddingRecord,
    EmbError,
    FileIndexResult,
    InputPathError,
    InvalidParameterError,
    ModelLoadError,
    Progress,
    ResolvedParams,
    SourceDocument,
    SourceEncodingError,
    SourceFileChangedError,
    UnsupportedFileTypeError,
    VectorStoreError,
    VectorStorePort,
    validate_collection_name,
)

LOGGER = logging.getLogger(__name__)

HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)
H1_RE = re.compile(r"^[ \t]*#[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)


# ---------------------------------------------------------------------------
# Input paths
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedInputFile:
    absolute_path: Path
    source_path: str
    size: int


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256(text.encode("utf-8"))


def _is_inside(path: Path, roots: Sequence[Path]) -> bool:
    return any(path == root or path.is_relative_to(root) for root in roots)


def _relative_source_path(path: Path, settings: Settings) -> str:
    try:
        return path.relative_to(settings.project_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def resolve_input_paths(
    raw_paths: Sequence[str],
    settings: Settings,
) -> list[ResolvedInputFile]:
    """Resolve API/CLI paths, enforce allowed roots and file limits."""

    roots = settings.input_roots
    if not roots:
        raise ConfigError("ALLOWED_INPUT_ROOTS is empty")

    extensions = settings.extensions or (".md",)
    max_file_bytes = settings.max_file_size_mb * 1024 * 1024
    max_total_bytes = settings.max_total_size_mb * 1024 * 1024

    resolved_files: list[ResolvedInputFile] = []
    seen: set[Path] = set()
    total_bytes = 0

    def add_file(path: Path, *, explicit: bool) -> None:
        nonlocal total_bytes

        try:
            resolved = path.resolve(strict=True)
        except OSError as exc:
            if explicit:
                raise InputPathError(f"path does not exist: {path}") from exc
            return

        if not _is_inside(resolved, roots):
            if explicit:
                raise InputPathError(
                    f"path is outside allowed input roots: {path}"
                )
            return

        if not resolved.is_file():
            if explicit:
                raise InputPathError(f"not a file: {path}")
            return

        if not explicit and resolved.name.lower() in settings.excluded_names:
            return

        if resolved.suffix.lower() not in extensions:
            if explicit:
                raise UnsupportedFileTypeError(
                    f"unsupported file type: {resolved.suffix}; "
                    f"allowed: {', '.join(extensions)}"
                )
            return

        if resolved in seen:
            return

        size = resolved.stat().st_size
        if size > max_file_bytes:
            raise InputPathError(
                f"file is too large: {resolved} ({size} bytes, "
                f"limit {max_file_bytes} bytes)"
            )

        total_bytes += size
        if total_bytes > max_total_bytes:
            raise InputPathError(
                f"total input size exceeds limit: {max_total_bytes} bytes"
            )

        seen.add(resolved)
        if len(seen) > settings.max_files:
            raise InputPathError(
                f"too many files: {len(seen)} (limit {settings.max_files})"
            )

        resolved_files.append(
            ResolvedInputFile(
                absolute_path=resolved,
                source_path=_relative_source_path(resolved, settings),
                size=size,
            )
        )

    for raw in raw_paths:
        value = (raw or "").strip()
        if not value:
            raise InputPathError("empty input path")
        if "\x00" in value:
            raise InputPathError("input path contains a null byte")

        raw_path = Path(value).expanduser()
        candidates: list[Path] = []
        if raw_path.is_absolute():
            candidates.append(raw_path)
        else:
            candidates.append(settings.project_root / raw_path)
            for root in roots:
                candidates.append(root / raw_path)
            candidates.append(raw_path)

        found = False
        found_outside = False
        for candidate in candidates:
            try:
                resolved = candidate.resolve(strict=True)
            except OSError:
                continue

            if not _is_inside(resolved, roots):
                found_outside = True
                continue

            found = True
            if resolved.is_dir():
                for child in sorted(resolved.rglob("*")):
                    if child.is_file():
                        add_file(child, explicit=False)
            else:
                add_file(resolved, explicit=True)
            break

        if not found:
            if found_outside:
                raise InputPathError(
                    f"path is outside allowed input roots: {value}"
                )
            raise InputPathError(f"path does not exist: {value}")

    if not resolved_files:
        raise InputPathError("no supported files found")

    return sorted(resolved_files, key=lambda item: item.source_path)


# ---------------------------------------------------------------------------
# Markdown loading / chunking
# ---------------------------------------------------------------------------


def extract_title(text: str) -> str | None:
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            frontmatter = text[3:end]
            for line in frontmatter.splitlines():
                if line.lower().startswith("title:"):
                    value = line.split(":", 1)[1].strip().strip("'\"")
                    if value:
                        return value

    match = H1_RE.search(text)
    if match:
        return match.group(1).strip()
    return None


def load_source_document(file: ResolvedInputFile) -> SourceDocument:
    try:
        raw = file.absolute_path.read_bytes()
    except OSError as exc:
        raise InputPathError(f"cannot read file: {file.absolute_path}") from exc

    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SourceEncodingError(
            f"file is not valid UTF-8: {file.absolute_path}"
        ) from exc

    return SourceDocument(
        source_path=file.source_path,
        text=text,
        sha256=_sha256(raw),
        title=extract_title(text),
        encoding="utf-8",
    )


def _heading_path(text: str, position: int) -> str:
    stack: list[tuple[int, str]] = []
    for match in HEADING_RE.finditer(text, 0, position):
        level = len(match.group(1))
        title = match.group(2).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
    return " > ".join(title for _, title in stack)


def _document_id(source_path: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, source_path))


class MarkdownChunker:
    """Token-aware markdown splitter with exact character offsets."""

    def split(
        self,
        document: SourceDocument,
        chunk_size: int,
        chunk_overlap: int,
        tokenizer: Any,
    ) -> list[Chunk]:
        if tokenizer is None:
            raise ChunkingError("tokenizer is required for token-based chunking")

        def token_length(value: str) -> int:
            # Prefer the fast tokenizer backend: it counts tokens without
            # emitting "sequence longer than model maximum" warnings for the
            # whole document. Fall back for slow/custom tokenizers.
            backend = getattr(tokenizer, "backend_tokenizer", None)
            if backend is not None:
                try:
                    return len(backend.encode(value, add_special_tokens=False).ids)
                except Exception:
                    pass
            if hasattr(tokenizer, "tokenize"):
                try:
                    return len(tokenizer.tokenize(value))
                except Exception:
                    pass
            try:
                return len(tokenizer.encode(value, add_special_tokens=False))
            except TypeError:
                return len(tokenizer.encode(value))

        splitter = RecursiveCharacterTextSplitter.from_language(
            Language.MARKDOWN,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=token_length,
            keep_separator=True,
            add_start_index=True,
            strip_whitespace=True,
        )

        parts = splitter.create_documents([document.text])
        located: list[tuple[str, int, int]] = []
        search_from = 0

        for part in parts:
            text = part.page_content
            if not text.strip():
                continue

            start = self._find_start(
                document.text,
                text,
                part.metadata.get("start_index"),
                search_from,
            )
            end = start + len(text)
            if document.text[start:end] != text:
                raise ChunkingError(
                    f"cannot locate chunk in {document.source_path} at offset {start}"
                )

            search_from = start + 1
            located.append((text, start, end))

        total = len(located)
        document_id = _document_id(document.source_path)
        chunks: list[Chunk] = []

        for index, (text, start, end) in enumerate(located):
            chunks.append(
                Chunk(
                    document_id=document_id,
                    source_path=document.source_path,
                    source_sha256=document.sha256,
                    chunk_index=index,
                    chunk_total=total,
                    text=text,
                    char_start=start,
                    char_end=end,
                    section=_heading_path(document.text, start),
                    title=document.title,
                )
            )

        return chunks

    @staticmethod
    def _find_start(
        source: str,
        chunk_text: str,
        start_index: Any,
        search_from: int,
    ) -> int:
        if isinstance(start_index, int) and start_index >= 0:
            if source[start_index : start_index + len(chunk_text)] == chunk_text:
                return start_index

        position = source.find(chunk_text, search_from)
        if position == -1:
            position = source.find(chunk_text)
        if position == -1:
            raise ChunkingError("chunk text was not found in the source document")
        return position


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


def resolve_device(device: str) -> str:
    if device and device.lower() != "auto":
        return device

    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class HuggingFaceEmbedder:
    """Thin LangChain wrapper that exposes model metadata needed by the pipeline."""

    def __init__(
        self,
        model_name: str,
        *,
        device: str,
        batch_size: int,
        cache_dir: Path,
        trust_remote_code: bool,
        max_seq_length: int | None = None,
        query_prefix: str = "",
        document_prefix: str = "",
    ) -> None:
        from langchain_huggingface import HuggingFaceEmbeddings

        self.model_name = model_name
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        resolved_device = resolve_device(device)

        # langchain-huggingface 0.1 used ``model_name`` while newer versions
        # use ``model``. Support both instead of pinning a single release.
        try:
            import inspect

            embedding_params = inspect.signature(HuggingFaceEmbeddings).parameters
            model_key = "model" if "model" in embedding_params else "model_name"
            embedding_kwargs = {
                model_key: model_name,
                "cache_folder": str(cache_dir),
                "model_kwargs": {
                    "device": resolved_device,
                    "trust_remote_code": trust_remote_code,
                },
                "encode_kwargs": {
                    # Dimension truncation and L2 normalization are applied
                    # by the pipeline so both are handled consistently.
                    "normalize_embeddings": False,
                    "batch_size": batch_size,
                },
                "show_progress": False,
            }
            embedding_kwargs = {
                key: value
                for key, value in embedding_kwargs.items()
                if key in embedding_params
            }
            self._embeddings = HuggingFaceEmbeddings(**embedding_kwargs)
        except Exception as exc:
            raise ModelLoadError(
                f"cannot load embedding model {model_name!r}: {exc}"
            ) from exc

        client = getattr(self._embeddings, "client", None)
        if client is None:
            client = getattr(self._embeddings, "_client", None)
        if client is None:
            raise ModelLoadError(
                f"cannot inspect embedding model {model_name!r}"
            )

        # Sentence-transformers may ship a conservative 128-token cap even
        # when the underlying transformer supports 512 positions. Use the
        # architectural limit as the upper bound and let config raise the cap.
        model_max_length: int | None = None
        try:
            model_max_length = int(
                client[0].auto_model.config.max_position_embeddings
            )
        except Exception:
            model_max_length = None

        if max_seq_length is not None:
            target_length = max_seq_length
            if model_max_length is not None:
                target_length = min(target_length, model_max_length)
            try:
                client.max_seq_length = target_length
            except Exception as exc:  # noqa: BLE001 - keep the model default
                LOGGER.warning(
                    "cannot set max_seq_length=%d for %s: %s",
                    target_length,
                    model_name,
                    exc,
                )

        try:
            dimension = client.get_sentence_embedding_dimension()
        except Exception:
            dimension = None

        if not dimension:
            try:
                dimension = len(self._embeddings.embed_query("dimension probe"))
            except Exception as exc:
                raise ModelLoadError(
                    f"cannot determine dimension of {model_name!r}"
                ) from exc

        self.native_dimension = int(dimension)
        self.max_seq_length = int(
            getattr(client, "max_seq_length", model_max_length or 512) or 512
        )

        tokenizer = getattr(client, "tokenizer", None)
        if tokenizer is None:
            try:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(
                    model_name,
                    cache_dir=str(cache_dir),
                    trust_remote_code=trust_remote_code,
                )
            except Exception as exc:
                raise ModelLoadError(
                    f"cannot load tokenizer for {model_name!r}"
                ) from exc
        self.tokenizer = tokenizer

    @staticmethod
    def _with_prefix(text: str, prefix: str) -> str:
        if not prefix:
            return text
        if prefix.endswith((" ", "\n", "\t")):
            return prefix + text
        return f"{prefix} {text}"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        prepared = [self._with_prefix(text, self.document_prefix) for text in texts]
        vectors = self._embeddings.embed_documents(prepared)
        return [[float(value) for value in vector] for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        prepared = self._with_prefix(text, self.query_prefix)
        return [float(value) for value in self._embeddings.embed_query(prepared)]


_embedder_cache: dict[tuple[Any, ...], HuggingFaceEmbedder] = {}
_embedder_lock = threading.Lock()


def get_huggingface_embedder(
    settings: Settings,
    model_name: str,
) -> HuggingFaceEmbedder:
    key = (
        model_name,
        settings.embedding_device,
        settings.embedding_batch_size,
        settings.embedding_max_seq_length,
        settings.embedding_query_prefix,
        settings.embedding_document_prefix,
        str(settings.resolved_model_cache_dir),
        settings.trust_remote_code,
    )
    with _embedder_lock:
        cached = _embedder_cache.get(key)
        if cached is None:
            cache_dir = settings.resolved_model_cache_dir
            cache_dir.mkdir(parents=True, exist_ok=True)
            cached = HuggingFaceEmbedder(
                model_name,
                device=settings.embedding_device,
                batch_size=settings.embedding_batch_size,
                cache_dir=cache_dir,
                trust_remote_code=settings.trust_remote_code,
                max_seq_length=settings.embedding_max_seq_length,
                query_prefix=settings.embedding_query_prefix,
                document_prefix=settings.embedding_document_prefix,
            )
            _embedder_cache[key] = cached
        return cached


def apply_embedding_params(
    vectors: Sequence[Sequence[float]],
    *,
    native_dimension: int,
    target_dimension: int,
    normalize: bool,
) -> list[list[float]]:
    if target_dimension > native_dimension:
        raise InvalidParameterError(
            f"embedding_dim={target_dimension} exceeds model dimension "
            f"{native_dimension}"
        )

    result: list[list[float]] = []
    for vector in vectors:
        values = [float(value) for value in vector]
        if len(values) < target_dimension:
            raise InvalidParameterError(
                f"model returned a vector of {len(values)} dimensions, "
                f"requested {target_dimension}"
            )

        values = values[:target_dimension]
        if normalize:
            norm = math.sqrt(sum(value * value for value in values))
            if norm == 0:
                raise InvalidParameterError("cannot normalize a zero-length vector")
            values = [value / norm for value in values]
        result.append(values)

    return result


# ---------------------------------------------------------------------------
# Parameter resolution
# ---------------------------------------------------------------------------


def resolve_params(
    command: BuildIndexCommand,
    settings: Settings,
    embedder: EmbedderPort,
) -> ResolvedParams:
    model_name = (
        command.model_name
        or getattr(embedder, "model_name", None)
        or settings.default_embedding_model
    )
    if not model_name:
        raise ConfigError("model_name is not provided and DEFAULT_EMBEDDING_MODEL is empty")

    validate_collection_name(command.collection)

    if command.distance not in {"cosine", "l2", "ip"}:
        raise InvalidParameterError("distance must be one of: cosine, l2, ip")
    if command.write_mode not in {"upsert", "replace"}:
        raise InvalidParameterError("write_mode must be one of: upsert, replace")

    if command.chunk_size is not None:
        chunk_size = command.chunk_size
        if chunk_size <= 0:
            raise InvalidParameterError("chunk_size must be positive")
        if chunk_size > embedder.max_seq_length:
            raise InvalidParameterError(
                f"chunk_size={chunk_size} exceeds model max_seq_length="
                f"{embedder.max_seq_length}"
            )
    else:
        available = embedder.max_seq_length - settings.chunk_size_reserve_tokens
        if available < 1:
            raise InvalidParameterError(
                f"model max_seq_length={embedder.max_seq_length} is too small"
            )
        chunk_size = min(available, settings.chunk_size_cap_tokens)
        # Respect the configured minimum when the model has enough room;
        # never exceed the model's own context window.
        chunk_size = max(
            chunk_size,
            min(settings.min_chunk_size_tokens, available),
        )

    if command.chunk_overlap is not None:
        chunk_overlap = command.chunk_overlap
    else:
        chunk_overlap = int(0.15 * chunk_size)

    if chunk_overlap < 0:
        raise InvalidParameterError("chunk_overlap cannot be negative")
    if chunk_overlap >= chunk_size:
        raise InvalidParameterError(
            f"chunk_overlap={chunk_overlap} must be less than chunk_size={chunk_size}"
        )

    if command.embedding_dim is not None:
        embedding_dim = command.embedding_dim
        if embedding_dim <= 0:
            raise InvalidParameterError("embedding_dim must be positive")
        if embedding_dim > embedder.native_dimension:
            raise InvalidParameterError(
                f"embedding_dim={embedding_dim} exceeds model dimension "
                f"{embedder.native_dimension}"
            )
        if embedding_dim < embedder.native_dimension:
            LOGGER.warning(
                "truncating embeddings from %d to %d dimensions; "
                "quality may degrade for non-Matryoshka models",
                embedder.native_dimension,
                embedding_dim,
            )
    else:
        embedding_dim = embedder.native_dimension

    normalize = (
        command.normalize_embeddings
        if command.normalize_embeddings is not None
        else settings.normalize_embeddings
    )

    return ResolvedParams(
        model_name=model_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        chunk_unit="tokens",
        embedding_dim=embedding_dim,
        collection=command.collection,
        distance=command.distance,
        write_mode=command.write_mode,
        normalize_embeddings=normalize,
    )


# ---------------------------------------------------------------------------
# Qdrant adapter
# ---------------------------------------------------------------------------

_QDRANT_DISTANCE_NAME = {
    "Cosine": "cosine",
    "Euclid": "l2",
    "Dot": "ip",
    "Manhattan": "manhattan",
}


class QdrantVectorStore:
    """Qdrant adapter implementing ``VectorStorePort``.

    Production mode talks to a Qdrant server (``QDRANT_URL``). Tests and
    offline demos can use an embedded database via ``QDRANT_LOCAL_PATH``.
    Chunk text is stored in the payload under the ``text`` key.
    """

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
                raise ConfigError(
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
                LOGGER.debug("cannot close Qdrant client", exc_info=True)

    def _distance(self, name: str) -> Any:
        self._get_client()
        mapping = {
            "cosine": self._models.Distance.COSINE,
            "l2": self._models.Distance.EUCLID,
            "ip": self._models.Distance.DOT,
        }
        try:
            return mapping[name]
        except KeyError as exc:
            raise InvalidParameterError(
                f"unsupported distance: {name!r}"
            ) from exc

    def _collection_metadata(self, params: ResolvedParams) -> dict[str, Any]:
        return {
            "embedding_model": params.model_name,
            "embedding_dim": params.embedding_dim,
            "chunk_size": params.chunk_size,
            "chunk_overlap": params.chunk_overlap,
            "chunk_unit": params.chunk_unit,
            "normalize_embeddings": params.normalize_embeddings,
            "embedding_query_prefix": self._settings.embedding_query_prefix,
            "embedding_document_prefix": self._settings.embedding_document_prefix,
            "distance": params.distance,
            "index_version": self._settings.index_version,
            "created_by": "apps/emb",
        }

    @staticmethod
    def _vector_params(info: Any) -> Any:
        vectors = info.config.params.vectors
        if isinstance(vectors, dict):
            return next(iter(vectors.values()), None)
        return vectors

    def _check_compatibility(self, params: ResolvedParams, info: Any) -> None:
        vectors = self._vector_params(info)
        size = getattr(vectors, "size", None)
        if size is not None and int(size) != params.embedding_dim:
            raise CollectionMismatchError(
                f"collection {params.collection!r} uses dimension "
                f"{size}, requested {params.embedding_dim}"
            )

        raw_distance = getattr(vectors, "distance", None)
        distance_value = getattr(raw_distance, "value", str(raw_distance))
        existing_distance = _QDRANT_DISTANCE_NAME.get(str(distance_value))
        if existing_distance and existing_distance != params.distance:
            raise CollectionMismatchError(
                f"collection {params.collection!r} uses distance "
                f"{existing_distance!r}, requested {params.distance!r}"
            )

        metadata = dict(info.config.metadata or {})
        existing_model = metadata.get("embedding_model")
        if existing_model and existing_model != params.model_name:
            raise CollectionMismatchError(
                f"collection {params.collection!r} uses model "
                f"{existing_model!r}, requested {params.model_name!r}"
            )

        existing_dim = metadata.get("embedding_dim")
        if existing_dim is not None and int(existing_dim) != params.embedding_dim:
            raise CollectionMismatchError(
                f"collection {params.collection!r} uses embedding_dim="
                f"{existing_dim}, requested {params.embedding_dim}"
            )

        existing_normalize = metadata.get("normalize_embeddings")
        if (
            existing_normalize is not None
            and bool(existing_normalize) != params.normalize_embeddings
        ):
            raise CollectionMismatchError(
                f"collection {params.collection!r} uses "
                f"normalize_embeddings={bool(existing_normalize)}, "
                f"requested {params.normalize_embeddings}"
            )

        for key in ("embedding_query_prefix", "embedding_document_prefix"):
            existing_value = metadata.get(key)
            requested_value = getattr(self._settings, key)
            if existing_value is not None and existing_value != requested_value:
                raise CollectionMismatchError(
                    f"collection {params.collection!r} uses {key}="
                    f"{existing_value!r}, requested {requested_value!r}"
                )

        if not metadata:
            LOGGER.warning(
                "collection %s has no compatibility metadata; proceeding",
                params.collection,
            )

    def _ensure_payload_indexes(self, collection: str) -> None:
        if self._settings.resolved_qdrant_local_path is not None:
            # Payload indexes have no effect in embedded Qdrant.
            return
        client = self._get_client()
        for field in ("source_path", "source_name", "document_id"):
            try:
                client.create_payload_index(
                    collection_name=collection,
                    field_name=field,
                    field_schema=self._models.PayloadSchemaType.KEYWORD,
                    wait=True,
                )
            except Exception as exc:  # noqa: BLE001 - an existing index is fine
                LOGGER.debug(
                    "payload index %s for %s is already present or unsupported: %s",
                    field,
                    collection,
                    exc,
                )

    # ------------------------------------------------------------------
    # VectorStorePort
    # ------------------------------------------------------------------

    def ensure_collection(self, params: ResolvedParams) -> None:
        client = self._get_client()
        metadata = self._collection_metadata(params)

        try:
            exists = client.collection_exists(params.collection)
        except Exception:  # noqa: BLE001 - older clients have no collection_exists
            try:
                client.get_collection(params.collection)
                exists = True
            except Exception:
                exists = False

        if not exists:
            try:
                client.create_collection(
                    collection_name=params.collection,
                    vectors_config=self._models.VectorParams(
                        size=params.embedding_dim,
                        distance=self._distance(params.distance),
                    ),
                    metadata=metadata,
                )
            except Exception as exc:
                raise VectorStoreError(
                    f"cannot create Qdrant collection {params.collection!r}: {exc}"
                ) from exc
        else:
            try:
                info = client.get_collection(params.collection)
            except Exception as exc:
                raise VectorStoreError(
                    f"cannot read Qdrant collection {params.collection!r}: {exc}"
                ) from exc
            self._check_compatibility(params, info)
            if not info.config.metadata:
                try:
                    client.update_collection(
                        collection_name=params.collection,
                        metadata=metadata,
                    )
                except Exception as exc:  # noqa: BLE001 - metadata is advisory
                    LOGGER.warning(
                        "cannot update metadata for collection %s: %s",
                        params.collection,
                        exc,
                    )

        self._ensure_payload_indexes(params.collection)

    def upsert(
        self,
        collection: str,
        records: Sequence[EmbeddingRecord],
    ) -> int:
        if not records:
            return 0

        client = self._get_client()
        batch_size = 256
        for offset in range(0, len(records), batch_size):
            batch = records[offset : offset + batch_size]
            points = [
                self._models.PointStruct(
                    id=record.id,
                    vector=[float(value) for value in record.embedding],
                    payload={**record.metadata, "text": record.text},
                )
                for record in batch
            ]
            try:
                client.upsert(
                    collection_name=collection,
                    points=points,
                    wait=True,
                )
            except Exception as exc:
                raise VectorStoreError(
                    f"Qdrant upsert into {collection!r} failed: {exc}"
                ) from exc
        return len(records)

    def delete_stale(
        self,
        collection: str,
        source_path: str,
        keep_ids: set[str],
    ) -> int:
        client = self._get_client()
        scroll_filter = self._models.Filter(
            must=[
                self._models.FieldCondition(
                    key="source_path",
                    match=self._models.MatchValue(value=source_path),
                )
            ]
        )

        stale_ids: list[str] = []
        offset: Any = None
        while True:
            points, offset = client.scroll(
                collection_name=collection,
                scroll_filter=scroll_filter,
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            for point in points:
                chunk_id = str(point.id)
                if chunk_id not in keep_ids:
                    stale_ids.append(chunk_id)
            if offset is None:
                break

        if stale_ids:
            try:
                client.delete(
                    collection_name=collection,
                    points_selector=self._models.PointIdsList(points=stale_ids),
                    wait=True,
                )
            except Exception as exc:
                raise VectorStoreError(
                    f"Qdrant delete from {collection!r} failed: {exc}"
                ) from exc
        return len(stale_ids)

    def drop_collection(self, collection: str) -> None:
        client = self._get_client()
        try:
            if client.collection_exists(collection):
                client.delete_collection(collection)
        except Exception:  # noqa: BLE001 - absence is expected
            LOGGER.debug("collection %s does not exist", collection)

    def count(self, collection: str) -> int:
        client = self._get_client()
        return int(client.count(collection_name=collection, exact=True).count)

    def get_record(
        self,
        collection: str,
        chunk_id: str,
    ) -> tuple[str | None, Mapping[str, Any]] | None:
        client = self._get_client()
        try:
            records = client.retrieve(
                collection_name=collection,
                ids=[chunk_id],
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"cannot read chunk {chunk_id!r} from {collection!r}: {exc}"
            ) from exc
        if not records:
            return None

        payload = dict(records[0].payload or {})
        text = payload.pop("text", None)
        return (str(text) if text is not None else None), payload

    def collection_info(self, collection: str) -> dict[str, Any]:
        client = self._get_client()
        try:
            info = client.get_collection(collection)
        except Exception as exc:
            raise VectorStoreError(
                f"cannot read Qdrant collection {collection!r}: {exc}"
            ) from exc
        return {
            "name": collection,
            "count": self.count(collection),
            "metadata": dict(info.config.metadata or {}),
        }


_vector_store_cache: dict[tuple[Any, ...], QdrantVectorStore] = {}
_vector_store_lock = threading.Lock()


def create_vector_store(settings: Settings) -> VectorStorePort:
    if settings.vector_store != "qdrant":
        raise ConfigError(f"unsupported vector store: {settings.vector_store}")

    local_path = settings.resolved_qdrant_local_path
    key = (
        settings.vector_store,
        settings.qdrant_url,
        str(local_path) if local_path is not None else None,
        settings.qdrant_timeout,
    )
    with _vector_store_lock:
        cached = _vector_store_cache.get(key)
        if cached is None:
            cached = QdrantVectorStore(settings)
            _vector_store_cache[key] = cached
        return cached


# ---------------------------------------------------------------------------
# Metadata / restoration
# ---------------------------------------------------------------------------


def _build_metadata(
    chunk: Chunk,
    params: ResolvedParams,
    settings: Settings,
    created_at: str,
) -> dict[str, Any]:
    return {
        "source_path": chunk.source_path,
        "source_name": Path(chunk.source_path).name,
        "source_sha256": chunk.source_sha256,
        "encoding": "utf-8",
        "document_id": chunk.document_id,
        "chunk_id": chunk.chunk_id,
        "chunk_index": chunk.chunk_index,
        "chunk_total": chunk.chunk_total,
        "char_start": chunk.char_start,
        "char_end": chunk.char_end,
        "chunk_char_length": chunk.char_length,
        "chunk_sha256": chunk.chunk_sha256,
        "section": chunk.section,
        "title": chunk.title or "",
        "embedding_model": params.model_name,
        "embedding_dim": params.embedding_dim,
        "chunk_unit": params.chunk_unit,
        "chunk_size": params.chunk_size,
        "chunk_overlap": params.chunk_overlap,
        "created_at": created_at,
        "index_version": settings.index_version,
    }


def _resolve_metadata_source(
    source_path: str,
    input_roots: Sequence[Path],
    project_root: Path | None,
) -> Path:
    roots = [Path(root).resolve() for root in input_roots]
    if not roots:
        raise ConfigError("input_roots is required to restore chunk text")

    raw = Path(source_path).expanduser()
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        if project_root is not None:
            candidates.append(Path(project_root) / raw)
        for root in roots:
            candidates.append(root / raw)
        candidates.append(raw)

    found = False
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            continue
        found = True
        if _is_inside(resolved, roots):
            return resolved

    if found:
        raise InputPathError(
            f"source path is outside allowed input roots: {source_path}"
        )
    raise InputPathError(f"source file not found: {source_path}")


def restore_chunk_text(
    metadata: Mapping[str, Any],
    input_roots: Sequence[Path],
    *,
    project_root: Path | None = None,
    verify_source_hash: bool = True,
) -> str:
    """Restore chunk text from metadata and the original file on disk.

    The database is the primary source of chunk text in the current version;
    this helper is used for integrity checks and as a recovery path.
    """

    source_path = metadata.get("source_path")
    if not source_path:
        raise InputPathError("metadata does not contain source_path")

    try:
        char_start = int(metadata["char_start"])
        char_end = int(metadata["char_end"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ChunkCorruptedError(
            "metadata does not contain valid char_start/char_end"
        ) from exc

    if char_start < 0 or char_end < char_start:
        raise ChunkCorruptedError("invalid character range in metadata")

    source = _resolve_metadata_source(str(source_path), input_roots, project_root)
    try:
        raw = source.read_bytes()
    except OSError as exc:
        raise InputPathError(f"cannot read source file: {source}") from exc

    if verify_source_hash:
        expected_source_hash = metadata.get("source_sha256")
        if not expected_source_hash:
            raise SourceFileChangedError(
                "metadata does not contain source_sha256"
            )
        actual_source_hash = _sha256(raw)
        if actual_source_hash != expected_source_hash:
            raise SourceFileChangedError(
                f"source file has changed: {source_path} "
                f"(expected {expected_source_hash}, got {actual_source_hash})"
            )

    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SourceEncodingError(
            f"source file is not valid UTF-8: {source_path}"
        ) from exc

    chunk_text = text[char_start:char_end]
    expected_chunk_hash = metadata.get("chunk_sha256")
    if expected_chunk_hash and _sha256_text(chunk_text) != expected_chunk_hash:
        raise ChunkCorruptedError(
            f"restored chunk does not match chunk_sha256: {source_path}"
        )

    return chunk_text


# ---------------------------------------------------------------------------
# Use case
# ---------------------------------------------------------------------------


def build_index(
    command: BuildIndexCommand,
    settings: Settings | None = None,
    *,
    embedder: EmbedderPort | None = None,
    vector_store: VectorStorePort | None = None,
    chunker: MarkdownChunker | None = None,
    progress_callback: Callable[[Progress], None] | None = None,
    on_embedding_batch: Callable[[float], None] | None = None,
    on_model_load: Callable[[float], None] | None = None,
) -> BuildIndexResult:
    settings = settings or get_settings()
    chunker = chunker or MarkdownChunker()
    started_at = time.perf_counter()
    created_at = datetime.now(timezone.utc).isoformat()
    job_id = command.job_id or f"cli-{uuid.uuid4().hex}"
    progress = Progress(stage="validating")
    records_path: Path | None = None
    records_file = None

    def notify(stage: str, **updates: Any) -> None:
        progress.stage = stage
        for key, value in updates.items():
            setattr(progress, key, value)
        if progress_callback is not None:
            progress_callback(replace(progress))

    try:
        notify("validating")
        input_files = resolve_input_paths(command.paths, settings)
        notify("validating", files_total=len(input_files))

        if embedder is None:
            notify("loading_model")
            model_name = command.model_name or settings.default_embedding_model
            load_started = time.perf_counter()
            embedder = get_huggingface_embedder(settings, model_name)
            if on_model_load is not None:
                on_model_load(time.perf_counter() - load_started)

        params = resolve_params(command, settings, embedder)
        vector_store = vector_store or create_vector_store(settings)

        if params.write_mode == "replace":
            vector_store.drop_collection(params.collection)
        vector_store.ensure_collection(params)

        if settings.store_records_artifact:
            records_dir = settings.resolved_records_dir
            records_dir.mkdir(parents=True, exist_ok=True)
            safe_job_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", job_id)
            records_path = records_dir / f"{safe_job_id}.jsonl"
            records_file = records_path.open("w", encoding="utf-8")

        file_results: list[FileIndexResult] = []
        total_chunks = 0
        total_upserted = 0
        total_deleted = 0

        for index, input_file in enumerate(input_files, start=1):
            notify("reading", current_file=input_file.source_path)
            document = load_source_document(input_file)

            notify("chunking", current_file=input_file.source_path)
            chunks = chunker.split(
                document,
                params.chunk_size,
                params.chunk_overlap,
                embedder.tokenizer,
            )

            records: list[EmbeddingRecord] = []
            if chunks:
                notify("embedding", current_file=input_file.source_path)
                texts = [chunk.text for chunk in chunks]
                vectors: list[list[float]] = []
                batch_size = max(1, settings.embedding_batch_size)

                for offset in range(0, len(texts), batch_size):
                    batch = texts[offset : offset + batch_size]
                    embed_started = time.perf_counter()
                    batch_vectors = embedder.embed_documents(batch)
                    if on_embedding_batch is not None:
                        on_embedding_batch(time.perf_counter() - embed_started)
                    vectors.extend(batch_vectors)

                vectors = apply_embedding_params(
                    vectors,
                    native_dimension=embedder.native_dimension,
                    target_dimension=params.embedding_dim,
                    normalize=params.normalize_embeddings,
                )
                records = [
                    EmbeddingRecord(
                        id=chunk.chunk_id,
                        text=chunk.text,
                        embedding=vector,
                        metadata=_build_metadata(chunk, params, settings, created_at),
                    )
                    for chunk, vector in zip(chunks, vectors, strict=True)
                ]

            notify("saving", current_file=input_file.source_path)
            upserted = vector_store.upsert(params.collection, records)
            keep_ids = {record.id for record in records}
            deleted = vector_store.delete_stale(
                params.collection,
                document.source_path,
                keep_ids,
            )

            if records_file is not None:
                for record in records:
                    records_file.write(
                        json.dumps(
                            {
                                "id": record.id,
                                "text": record.text,
                                "embedding": record.embedding,
                                "metadata": record.metadata,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            total_chunks += len(records)
            total_upserted += upserted
            total_deleted += deleted
            file_results.append(
                FileIndexResult(
                    source_path=document.source_path,
                    source_sha256=document.sha256,
                    title=document.title,
                    chunks=len(records),
                    upserted=upserted,
                    deleted_stale=deleted,
                )
            )
            notify(
                "processing",
                files_done=index,
                chunks_done=total_chunks,
                current_file=input_file.source_path,
            )

        notify("done", files_done=len(input_files), chunks_done=total_chunks)
        return BuildIndexResult(
            params=params,
            files=file_results,
            total_chunks=total_chunks,
            upserted=total_upserted,
            deleted_stale=total_deleted,
            elapsed_ms=int((time.perf_counter() - started_at) * 1000),
            records_path=str(records_path) if records_path else None,
        )
    finally:
        if records_file is not None:
            records_file.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a vector index from markdown files.",
    )
    parser.add_argument(
        "--paths",
        nargs="+",
        required=True,
        help="Files or directories inside ALLOWED_INPUT_ROOTS.",
    )
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--chunk-size", type=int, default=None, help="Chunk size in tokens.")
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=None,
        help="Chunk overlap in tokens (default: 15%% of chunk size).",
    )
    parser.add_argument("--embedding-dim", type=int, default=None)
    parser.add_argument("--collection", default="knowledge_base")
    parser.add_argument(
        "--distance",
        choices=["cosine", "l2", "ip"],
        default="cosine",
    )
    parser.add_argument(
        "--write-mode",
        choices=["upsert", "replace"],
        default="upsert",
    )
    parser.add_argument(
        "--normalize-embeddings",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--no-records",
        action="store_true",
        help="Do not write the intermediate records.jsonl artifact.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.no_records:
        settings = settings.model_copy(update={"store_records_artifact": False})

    command = BuildIndexCommand(
        paths=tuple(args.paths),
        model_name=args.model_name,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        embedding_dim=args.embedding_dim,
        collection=args.collection,
        distance=args.distance,
        write_mode=args.write_mode,
        normalize_embeddings=args.normalize_embeddings,
    )

    try:
        result = build_index(command, settings)
    except EmbError as exc:
        LOGGER.error("%s: %s", exc.code, exc.message)
        return 1
    finally:
        for store in list(_vector_store_cache.values()):
            store.close()

    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
