"""Telegram bot entrypoint (aiogram 3, long polling)."""

from __future__ import annotations

import asyncio
import logging

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties

from apps.bot.config import Settings, get_settings
from apps.bot.handlers import router
from apps.bot.rag_client import RagClient
from apps.bot.service import BotService

LOGGER = logging.getLogger(__name__)


async def run(settings: Settings) -> None:
    token = settings.telegram_bot_token_value
    if not token:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN is not set; copy apps/bot/.env.example to .env"
        )

    bot = Bot(
        token=token,
        default=DefaultBotProperties(parse_mode=None),
    )
    dispatcher = Dispatcher()
    dispatcher.include_router(router)

    rag_client = RagClient(settings)
    service = BotService(rag_client, settings)

    try:
        LOGGER.info("starting Telegram long polling")
        await dispatcher.start_polling(bot, bot_service=service)
    finally:
        await rag_client.close()
        await bot.session.close()


def main() -> None:
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        asyncio.run(run(settings))
    except KeyboardInterrupt:
        LOGGER.info("bot stopped")


if __name__ == "__main__":
    main()
