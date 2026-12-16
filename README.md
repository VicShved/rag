# rag

RAG-бот для корпоративной базы знаний QuantumForge Software.

## Сервисы

- [`apps/emb`](apps/emb/README.md) — построение эмбеддинг-индекса из Markdown
  в Qdrant.
- [`apps/rag`](apps/rag/README.md) — FastAPI RAG-сервис: гибридный поиск
  по Qdrant, few-shot prompting, Chain-of-Thought и ответ через OpenAI /
  YandexGPT / локальную модель.
- [`apps/bot`](apps/bot/README.md) — Telegram-интерфейс на aiogram 3;
  вызывает RAG-сервис по HTTP.

## Документация по заданиям

### Задание 1. Исследование моделей и инфраструктуры

Сравнены локальные и облачные LLM (русский и английский), модели
эмбеддингов, ChromaDB, FAISS, Qdrant и pgvector. Выбраны Qdrant, локальная
модель эмбеддингов `intfloat/multilingual-e5-small` на CPU (не требует GPU)
и облачная LLM (API); локальная LLM оставлена как fallback. В конкретной
реализации подключена облачная модель `deepseek-v4.1-flash` через OpenCode,
так как есть активная подписка OpenCode. Подробный отчёт:
[`docs/task1.md`](docs/task1.md).

### Задание 2. Подготовка базы знаний

Собрана обезличенная база по вымышленной вселенной «Орбитальные хроники»:
59 документов, словарь замен на 16 000+ соответствий, скрипты генерации и
проверки. Подробнее: [`docs/task2.md`](docs/task2.md) и
[`knowledge_base/README.md`](knowledge_base/README.md).

### Задание 3. Создание векторного индекса

Индекс собран в Qdrant: 2 738 чанков, модель
`intfloat/multilingual-e5-small`, 384 размерности. Переносимый артефакт —
[`index/knowledge_base.json.gz`](index/knowledge_base.json.gz). Подробнее:
[`docs/task3.md`](docs/task3.md) и [`index/README.md`](index/README.md).

### Задание 4. Реализация RAG-бота

RAG-бот собран как отдельный Telegram-сервис:
[`apps/bot`](apps/bot/README.md) на aiogram 3 ходит в
[`apps/rag`](apps/rag/README.md) по HTTP. В RAG-ядре — Qdrant, E5,
гибридный поиск dense + BM25, few-shot и Chain-of-Thought. Если ответа нет
в базе, бот отвечает «Я не знаю». Демо снято на модели
`deepseek-v4.1-flash` через OpenCode: 5 успешных диалогов и 2 отказа,
а также 10 скриншотов общей демонстрации (5 ответов + 5 «Я не знаю») —
[`docs/task4_results.md`](docs/task4_results.md) и
[`docs/screenshots/`](docs/screenshots/); описание реализации:
[`docs/task4.md`](docs/task4.md).

### Задание 5. Запуск, демонстрация и защита от промпт-инъекций

Добавлен злонамеренный документ
[`security/malicious_document.md`](security/malicious_document.md) и
проиндексирован в `knowledge_base` (2 739 точек вместе с базой). В
[`apps/rag/application/security.py`](apps/rag/application/security.py)
реализованы pre-prompt, фильтр вопросов и чанков, санитизация контекста и
output guard; бот показывает безопасный отказ при `status=filtered`.
Проведено сравнение уровней защиты (без защиты `stub` утекает `swordfish`,
с фильтрацией — отказ без вызова LLM и 10 демонстрационных запросов: 5
полезных ответов и 5 отказов/фильтраций. Логи:
[`docs/logs/task5_dialogues.log`](docs/logs/task5_dialogues.log),
[`docs/logs/task5_protection_levels_stub.log`](docs/logs/task5_protection_levels_stub.log),
[`docs/logs/task5_protection_levels_opencode.log`](docs/logs/task5_protection_levels_opencode.log).
Подробный отчёт: [`docs/task5.md`](docs/task5.md).

Все ответы по заданиям также собраны в
[`Project_template.md`](Project_template.md).

## Быстрый старт

Полный стек в Docker (Qdrant, индекс, RAG, Telegram-бот):

```bash
cp .env.example .env
# впишите TELEGRAM_BOT_TOKEN от BotFather
docker compose up -d --build
```

По умолчанию RAG-сервис использует внутренний HTTP-сервер OpenCode и модель
`deepseek-v4.1-flash`. Локально сервер доступен на `http://127.0.0.1:49374`,
пароль читается из `~/.config/opencode/service.json`. В `docker-compose`
поднимается `opencode-proxy`: `rag` ходит на `host.docker.internal:49375`,
а прокси пересылает запросы на host loopback `127.0.0.1:49374`; файл
`service.json` монтируется в контейнер. Для проверки без OpenCode можно
поставить `LLM_PROVIDER=stub`.

Локальный запуск без Docker:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r apps/emb/requirements.txt -r apps/rag/requirements.txt
pip install -r apps/bot/requirements.txt
cp apps/emb/.env.example apps/emb/.env
cp apps/rag/.env.example apps/rag/.env
cp apps/bot/.env.example apps/bot/.env
```

Поднять Qdrant и восстановить индекс:

```bash
docker compose up -d qdrant
python scripts/restore_qdrant.py index/knowledge_base.json.gz --replace
```

Запустить RAG-сервис и бота в двух терминалах:

```bash
uvicorn apps.rag.api:app --port 8001
python -m apps.bot.main
```

Проверить логи диалогов без Telegram:

```bash
python scripts/demo_bot_dialogues.py
```

Подробности — в [`apps/rag/README.md`](apps/rag/README.md) и
[`apps/bot/README.md`](apps/bot/README.md).
