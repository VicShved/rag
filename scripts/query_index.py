"""Query the Qdrant index without calling an LLM.

Usage:
    python scripts/query_index.py "Кто такой Вальдо Меро?" --top-k 3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from apps.rag.config import get_settings  # noqa: E402
from apps.rag.infrastructure.embedding import (  # noqa: E402
    HuggingFaceEmbeddingProvider,
)
from apps.rag.infrastructure.qdrant import QdrantRetriever  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Embed a question and print the closest Qdrant chunks.",
    )
    parser.add_argument("question", help="Natural-language query")
    parser.add_argument("--collection", default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=None)
    args = parser.parse_args(argv)

    settings = get_settings()
    collection = args.collection or settings.default_collection
    retriever = QdrantRetriever(settings)

    started = time.perf_counter()
    spec = retriever.collection_spec(collection)
    embedder = HuggingFaceEmbeddingProvider(settings).get_embedder(spec)
    query_vector = embedder.embed_query(args.question)
    embedding_ms = int((time.perf_counter() - started) * 1000)

    retrieval_started = time.perf_counter()
    chunks = retriever.retrieve(
        collection,
        query_vector,
        args.top_k,
        score_threshold=args.min_score,
    )
    retrieval_ms = int((time.perf_counter() - retrieval_started) * 1000)

    payload = {
        "question": args.question,
        "collection": collection,
        "embedding_model": spec.embedding_model,
        "embedding_dim": spec.embedding_dim,
        "indexed_chunks": spec.count,
        "embedding_ms": embedding_ms,
        "retrieval_ms": retrieval_ms,
        "results": [
            {
                "rank": rank,
                "score": chunk.score,
                "distance": chunk.distance,
                "chunk_id": chunk.chunk_id,
                "source_path": chunk.source_path,
                "title": chunk.title,
                "section": chunk.section,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
            }
            for rank, chunk in enumerate(chunks, start=1)
        ],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    retriever.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
