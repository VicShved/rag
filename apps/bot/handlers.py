"""aiogram handlers for the Telegram interface."""

from __future__ import annotations

import logging

from aiogram import F, Router
from aiogram.enums import ChatAction
from aiogram.filters import Command, CommandStart
from aiogram.types import Message

from apps.bot.formatting import split_message
from apps.bot.rag_client import RagClientError
from apps.bot.service import (
    AccessDeniedError,
    BotService,
    EmptyQuestionError,
    QuestionTooLongError,
    RateLimitError,
)

LOGGER = logging.getLogger(__name__)

router = Router(name="rag_bot")

WELCOME_TEXT = (
    "Привет! Я RAG-бот по базе знаний QuantumForge.\n\n"
    "Задайте вопрос текстом или командой /ask <вопрос>.\n"
    "Например: «Кто такой Вальдо Меро?»\n\n"
    "Команды: /help, /id"
)

HELP_TEXT = (
    "Как пользоваться ботом:\n"
    "• Отправьте вопрос обычным текстом.\n"
    "• /ask <вопрос> — то же самое в виде команды.\n"
    "• /id — показать chat_id.\n\n"
    "Бот отвечает только по базе знаний. Если данных нет, "
    "он скажет «Я не знаю»."
)


async def _send_answer(
    message: Message,
    service: BotService,
    question: str,
) -> None:
    if not (question or "").strip():
        await message.answer("Напишите вопрос после команды, например: /ask Кто такой Вальдо Меро?")
        return

    try:
        await message.bot.send_chat_action(
            chat_id=message.chat.id,
            action=ChatAction.TYPING,
        )
    except Exception:  # noqa: BLE001 - typing is best-effort
        LOGGER.debug("cannot send chat action", exc_info=True)

    try:
        answer = await service.answer(message.chat.id, question)
    except EmptyQuestionError:
        await message.answer("Вопрос пустой. Напишите текстовый вопрос.")
        return
    except QuestionTooLongError:
        await message.answer(
            "Вопрос слишком длинный. Сократите его и попробуйте снова."
        )
        return
    except AccessDeniedError:
        await message.answer("Этот чат не имеет доступа к боту.")
        return
    except RateLimitError:
        await message.answer(
            "Слишком много запросов. Подождите минуту и попробуйте снова."
        )
        return
    except RagClientError as exc:
        LOGGER.warning("RAG request failed: %s", exc)
        await message.answer(
            "Не удалось получить ответ от RAG-сервиса. "
            "Попробуйте чуть позже."
        )
        return
    except Exception:  # noqa: BLE001 - do not leak internals to the chat
        LOGGER.exception("unexpected bot error")
        await message.answer("Внутренняя ошибка бота. Попробуйте позже.")
        return

    for part in split_message(answer, service.max_message_chars):
        await message.answer(part)


@router.message(CommandStart())
async def handle_start(message: Message) -> None:
    await message.answer(WELCOME_TEXT)


@router.message(Command("help"))
async def handle_help(message: Message) -> None:
    await message.answer(HELP_TEXT)


@router.message(Command("id"))
async def handle_id(message: Message) -> None:
    await message.answer(f"chat_id: {message.chat.id}")


@router.message(Command("ask"))
async def handle_ask(message: Message, bot_service: BotService) -> None:
    text = message.text or ""
    _, _, question = text.partition(" ")
    await _send_answer(message, bot_service, question)


@router.message(F.text & ~F.text.startswith("/"))
async def handle_question(message: Message, bot_service: BotService) -> None:
    await _send_answer(message, bot_service, message.text or "")


@router.message()
async def handle_unsupported(message: Message) -> None:
    await message.answer(
        "Я понимаю только текст. Напишите вопрос сообщением или /ask <вопрос>."
    )
