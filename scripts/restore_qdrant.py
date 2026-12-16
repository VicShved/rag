"""Restore a collection from an artifact produced by ``export_qdrant.py``.

Usage:
    python scripts/restore_qdrant.py index/knowledge_base.json.gz --replace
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
        local_path.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(local_path))
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key_value,
        timeout=settings.qdrant_timeout,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Restore a Qdrant collection.")
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--collection", default=None)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args(argv)

    with gzip.open(args.artifact, "rt", encoding="utf-8") as handle:
        artifact = json.load(handle)

    collection = args.collection or artifact["collection"]
    metadata = dict(artifact.get("metadata") or {})
    embedding_dim = int(artifact["embedding_dim"])
    distance_name = str(artifact.get("distance") or metadata.get("distance") or "cosine")
    points = artifact.get("points") or []

    from qdrant_client import models

    distances = {
        "cosine": models.Distance.COSINE,
        "l2": models.Distance.EUCLID,
        "ip": models.Distance.DOT,
    }
    distance = distances.get(distance_name, models.Distance.COSINE)

    settings = get_settings()
    client = create_client(settings)

    if client.collection_exists(collection):
        if not args.replace:
            raise SystemExit(
                f"collection {collection!r} already exists; pass --replace to overwrite"
            )
        client.delete_collection(collection)

    client.create_collection(
        collection_name=collection,
        vectors_config=models.VectorParams(size=embedding_dim, distance=distance),
        metadata=metadata,
    )

    for offset in range(0, len(points), args.batch_size):
        batch = points[offset : offset + args.batch_size]
        client.upsert(
            collection_name=collection,
            points=[
                models.PointStruct(
                    id=item["id"],
                    vector=[float(value) for value in item["vector"]],
                    payload=dict(item.get("payload") or {}),
                )
                for item in batch
            ],
            wait=True,
        )

    if settings.resolved_qdrant_local_path is None:
        for field in ("source_path", "source_name", "document_id"):
            try:
                client.create_payload_index(
                    collection_name=collection,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                    wait=True,
                )
            except Exception:  # noqa: BLE001 - index may already exist
                pass

    print(
        json.dumps(
            {
                "collection": collection,
                "points": client.count(collection, exact=True).count,
                "embedding_dim": embedding_dim,
                "distance": distance_name,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
