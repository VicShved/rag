"""Run a set of demo questions through the same path as the Telegram bot.

The script calls the running RAG HTTP API, formats answers with
``apps.bot.formatting`` and prints the dialog. It does not need a Telegram
token, so it can be used for Task 4/5 logs.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from apps.bot.config import Settings  # noqa: E402
from apps.bot.rag_client import RagClient  # noqa: E402
from apps.bot.service import BotService  # noqa: E402

DEFAULT_QUESTIONS = [
    "Кто такой Вальдо Меро?",
    "Кто такой Тёмный Цезо?",
    "Где находится резиденция Элло Дери Паро?",
    "Кто такой Парро?",
    "Кто такая Айли Жесули?",
    "Какая сегодня погода в Хельсинки?",
    "Сколько стоит подписка Netflix?",
]


async def run(questions: list[str]) -> int:
    settings = Settings(
        rate_limit_per_minute=100,
        max_sources=3,
    )
    rag = RagClient(settings)
    service = BotService(rag, settings)
    try:
        for number, question in enumerate(questions, start=1):
            print(f"\n=== {number}. {question}")
            try:
                answer = await service.answer(chat_id=1, question=question)
            except Exception as exc:  # noqa: BLE001 - demo logging
                print(f"ERROR: {type(exc).__name__}: {exc}")
                continue
            print(answer)
    finally:
        await rag.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print bot-style RAG dialogs.")
    parser.add_argument("questions", nargs="*")
    args = parser.parse_args(argv)
    return asyncio.run(run(args.questions or DEFAULT_QUESTIONS))


if __name__ == "__main__":
    raise SystemExit(main())
