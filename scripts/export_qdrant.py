"""Export a Qdrant collection to a portable gzipped JSON artifact.

Usage:
    python scripts/export_qdrant.py --collection knowledge_base \
        --output index/knowledge_base.json.gz

The artifact contains collection metadata, vector size/distance and every
point (id, vector, payload). It can be restored with ``restore_qdrant.py``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from apps.emb.config import get_settings  # noqa: E402


def create_client(settings: Any) -> Any:
    from qdrant_client import QdrantClient

    local_path = settings.resolved_qdrant_local_path
    if local_path is not None:
        return QdrantClient(path=str(local_path))
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key_value,
        timeout=settings.qdrant_timeout,
    )


def vector_params(info: Any) -> Any:
    vectors = info.config.params.vectors
    if isinstance(vectors, dict):
        return next(iter(vectors.values()), None)
    return vectors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export a Qdrant collection.")
    parser.add_argument("--collection", default="knowledge_base")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "index" / "knowledge_base.json.gz",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args(argv)

    settings = get_settings()
    client = create_client(settings)

    info = client.get_collection(args.collection)
    vectors = vector_params(info)
    metadata = dict(info.config.metadata or {})

    points: list[dict[str, Any]] = []
    offset: Any = None
    while True:
        batch, offset = client.scroll(
            collection_name=args.collection,
            limit=args.batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )
        for point in batch:
            points.append(
                {
                    "id": str(point.id),
                    "vector": list(point.vector or []),
                    "payload": dict(point.payload or {}),
                }
            )
        if offset is None:
            break

    artifact = {
        "collection": args.collection,
        "embedding_dim": int(getattr(vectors, "size", 0) or 0),
        "distance": str(metadata.get("distance") or "cosine"),
        "metadata": metadata,
        "points": points,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, "wt", encoding="utf-8") as handle:
        json.dump(artifact, handle, ensure_ascii=False)

    print(
        json.dumps(
            {
                "output": str(args.output),
                "collection": args.collection,
                "points": len(points),
                "size_bytes": args.output.stat().st_size,
                "metadata": metadata,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
