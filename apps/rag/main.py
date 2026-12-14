"""Uvicorn entrypoint for the RAG service."""

from __future__ import annotations

import uvicorn

from apps.rag.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "apps.rag.api:app",
        host=settings.api_host,
        port=settings.api_port,
    )


if __name__ == "__main__":
    main()
