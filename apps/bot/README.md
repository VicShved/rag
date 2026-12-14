# bot — Telegram-интерфейс RAG-бота

Отдельный сервис на **aiogram 3**. Он не работает с Qdrant и эмбеддингами
напрямую, а вызывает RAG-ядро [`apps/rag`](../rag/README.md) по HTTP:

```text
Telegram → apps/bot → POST /api/v1/query → apps/rag → Qdrant
```

Так интерфейс можно заменить (веб, Slack, CLI), не меняя retrieval и промптинг.

## Команды

| Команда | Действие |
|---|---|
| `/start` | приветствие и примеры |
| `/help` | справка |
| `/ask <вопрос>` | задать вопрос |
| `/id` | показать `chat_id` |
| обычный текст | тоже считается вопросом |

Ответ приходит с компактным списком источников. Длинные ответы режутся на
сообщения по `MAX_MESSAGE_CHARS`; во время запроса показывается `typing…`.

## Настройки

```bash
cp .env.example .env
# отредактируйте TELEGRAM_BOT_TOKEN
```

| Переменная | По умолчанию |
|---|---|
| `TELEGRAM_BOT_TOKEN` | обязательна |
| `ALLOWED_CHAT_IDS` | пусто = все чаты |
| `RAG_API_URL` | `http://localhost:8001` |
| `RAG_TIMEOUT_SECONDS` | `90` |
| `RAG_COLLECTION` | `knowledge_base` |
| `RAG_TOP_K` | `6` |
| `RAG_SCORE_THRESHOLD` | не задан |
| `MAX_QUESTION_CHARS` | `4000` |
| `MAX_MESSAGE_CHARS` | `3900` |
| `SHOW_SOURCES` | `true` |
| `MAX_SOURCES` | `3` |
| `RATE_LIMIT_PER_MINUTE` | `10` |

Для корпоративного пилота задайте `ALLOWED_CHAT_IDS`: id можно узнать
командой `/id`.

## Запуск

Сначала поднимите Qdrant, RAG-сервис и восстановите индекс:

```bash
# из корня репозитория
docker compose up -d qdrant
python scripts/restore_qdrant.py index/knowledge_base.json.gz --replace
uvicorn apps.rag.api:app --port 8001
```

Затем запустите бота из корня репозитория:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r apps/bot/requirements.txt
cp apps/bot/.env.example apps/bot/.env
# отредактируйте apps/bot/.env
python -m apps.bot.main
```

Или весь стек одной командой из корня:

```bash
cp .env.example .env
# TELEGRAM_BOT_TOKEN=...
docker compose up -d --build
```

`index-bootstrap` восстановит `index/knowledge_base.json.gz` только если
коллекция `knowledge_base` пуста.

## LLM

Сервис бота не хранит ключи LLM. Режим задаётся в `apps/rag`:

- `LLM_PROVIDER=stub` — без ключей, экстрактивные ответы для проверки
  пайплайна и Telegram;
- `openai` — нужен `OPENAI_API_KEY`;
- `local` — Ollama/vLLM через OpenAI-совместимый API;
- `yandex` — YandexGPT.

## Проверка

```bash
pytest apps/bot/tests
```

Тесты не требуют Telegram-токена: HTTP-клиент проверяется через
`httpx.MockTransport`, форматирование и rate limit — отдельно. Логи диалогов
без Telegram:

```bash
python scripts/demo_bot_dialogues.py
```

## Ограничения

- История диалога не хранится: каждый вопрос независим.
- Long polling не требует публичного HTTPS; для webhook нужен reverse proxy.
- При `status=filtered` от RAG-сервиса бот показывает безопасный отказ и не
  пересылает потенциально опасный текст; защита от промпт-инъекций
  описана в [`docs/task5.md`](../../docs/task5.md).
