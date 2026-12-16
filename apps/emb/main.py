"""Uvicorn entrypoint."""

from __future__ import annotations

import uvicorn

from apps.emb.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "apps.emb.api:app",
        host=settings.api_host,
        port=settings.api_port,
    )


if __name__ == "__main__":
    main()
