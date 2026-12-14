"""Restore the portable Qdrant index only when the collection is empty.

The compose bootstrap service runs this before the Telegram bot starts.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from apps.emb.config import get_settings  # noqa: E402
from scripts.restore_qdrant import create_client, main as restore_main  # noqa: E402


def main() -> int:
    settings = get_settings()
    collection = os.environ.get("BOOTSTRAP_COLLECTION", "knowledge_base")
    artifact = Path(
        os.environ.get(
            "BOOTSTRAP_ARTIFACT",
            "index/knowledge_base.json.gz",
        )
    )

    client = create_client(settings)
    try:
        if client.collection_exists(collection):
            count = int(
                client.count(collection_name=collection, exact=True).count
            )
            if count > 0:
                print(
                    f"Qdrant collection {collection!r} already has {count} points; "
                    "skipping restore"
                )
                return 0
    finally:
        client.close()

    if not artifact.is_file():
        raise SystemExit(f"index artifact not found: {artifact}")

    print(f"restoring {artifact} into {collection!r}")
    return restore_main(
        [
            str(artifact),
            "--collection",
            collection,
            "--replace",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
