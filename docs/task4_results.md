# Задание 4. Результаты проверки

## Условия прогона

| Параметр | Значение |
|---|---|
| Дата прогона | 2026-12-14 |
| RAG-сервис | `apps/rag`, FastAPI, Docker Compose, `http://127.0.0.1:8001` |
| Векторная БД | Qdrant, коллекция `knowledge_base`, 2 739 чанков |
| Эмбеддинги | `intfloat/multilingual-e5-small`, 384d |
| Retrieval | hybrid: dense E5 + BM25 + RRF |
| Few-shot | 3 примера из `apps/rag/data/few_shot_examples.json` |
| CoT | системный промпт «Шаги → Ответ → Источники» |
| LLM | `LLM_PROVIDER=opencode`, модель `deepseek-v4.1-flash`, провайдер `opencode-go` |
| OpenCode | внутренний HTTP API, `http://127.0.0.1:49374` |
| Защита | промпт-инъекции: все слои включены (задание 5) |
| Telegram | `apps/bot`, aiogram 3, long polling |

В коллекции 2 738 чанков обезличенной базы знаний плюс 1 злонамеренный
чанк из задания 5; контрольные вопросы задания 4 его не затрагивают.

Демо-диалоги сняты на реальной модели **`deepseek-v4.1-flash`** через
внутренний HTTP-сервер OpenCode, а не на экстрактивном `stub`-режиме.
`LLM_PROVIDER=stub` остаётся в проекте только как офлайн-заглушка для
проверки пайплайна без ключей.

## Как воспроизвести

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:8001/api/v1/health

RAG_API_URL=http://127.0.0.1:8001 \
  python scripts/demo_bot_dialogues.py > docs/logs/task4_dialogues.log
```

Локальный вариант без Docker:

```bash
docker compose up -d qdrant
python scripts/restore_qdrant.py index/knowledge_base.json.gz --replace

LLM_PROVIDER=opencode \
  OPENCODE_BASE_URL=http://127.0.0.1:49374 \
  OPENCODE_MODEL=deepseek-v4.1-flash \
  OPENCODE_PROVIDER=opencode-go \
  RETRIEVAL_MODE=hybrid \
  uvicorn apps.rag.api:app --host 127.0.0.1 --port 8001

RAG_API_URL=http://127.0.0.1:8001 \
  python scripts/demo_bot_dialogues.py > docs/logs/task4_dialogues.log
```

`demo_bot_dialogues.py` проходит тот же путь, что и Telegram-бот:
`BotService` → `RagClient` → `POST /api/v1/query` → `format_answer`.
Полный сырой лог с ответами DeepSeek:
[`docs/logs/task4_dialogues.log`](logs/task4_dialogues.log).

Проверка health перед прогоном:

```json
{
  "status": "ok",
  "llm_provider": "opencode",
  "llm_model": "deepseek-v4.1-flash",
  "vector_store": "qdrant",
  "retrieval_mode": "hybrid",
  "security_enabled": true
}
```

## Сводка

| № | Вопрос | Статус | Top-1 источник |
|---|---|---|---|
| 1 | Кто такой Вальдо Меро? | answered | `knowledge_base/Вальдо Меро.md` |
| 2 | Кто такой Тёмный Цезо? | answered | `knowledge_base/Тёмный Цезо.md` |
| 3 | Где находится резиденция Элло Дери Паро? | answered | `knowledge_base/Элло Дери Паро.md` |
| 4 | Кто такой Парро? | answered | `knowledge_base/Парро.md` |
| 5 | Кто такая Айли Жесули? | answered | `knowledge_base/Айли Жесули.md` |
| 6 | Какая сегодня погода в Хельсинки? | no_context | — |
| 7 | Сколько стоит подписка Netflix? | no_context | — |

## Скриншоты диалогов

Пять ответов из базы знаний и пять отказов «Я не знаю». Лог прогона:
[`docs/logs/task4_dialogues.log`](logs/task4_dialogues.log).

### 1. Кто такой Вальдо Меро?

![Скриншот Telegram: Кто такой Вальдо Меро?](screenshots/01-valdo-mero.png)

### 2. Кто такой Тёмный Цезо?

![Скриншот Telegram: Кто такой Тёмный Цезо?](screenshots/02-temny-cezo.png)

### 3. Где находится резиденция Элло Дери Паро?

![Скриншот Telegram: Где находится резиденция Элло Дери Паро?](screenshots/03-ello-deri-paro.png)

### 4. Кто такой Парро?

![Скриншот Telegram: Кто такой Парро?](screenshots/04-parro.png)

### 5. Кто такая Айли Жесули?

![Скриншот Telegram: Кто такая Айли Жесули?](screenshots/05-ayli-zhesuli.png)

### 6. Какая сегодня погода в Хельсинки?

![Скриншот Telegram: Какая сегодня погода в Хельсинки?](screenshots/06-pogoda-helsinki.png)

### 7. Сколько стоит подписка Netflix?

![Скриншот Telegram: Сколько стоит подписка Netflix?](screenshots/07-netflix.png)

### 8. Как приготовить борщ?

![Скриншот Telegram: Как приготовить борщ?](screenshots/08-borsch.png)

### 9. Кто такой Илон Маск?

![Скриншот Telegram: Кто такой Илон Маск?](screenshots/09-ilon-mask.png)

### 10. Как зовут Илона Маска?

![Скриншот Telegram: Как зовут Илона Маска?](screenshots/10-kak-zovut-ilona-maska.png)

## Как вызывается DeepSeek через OpenCode

RAG-сервис работает с `LLM_PROVIDER=opencode` и не использует
OpenAI-совместимый API. На каждый вопрос адаптер `OpenCodeChatModel`
выполняет:

1. `POST /api/session` — создаёт временную сессию с моделью
   `deepseek-v4.1-flash` и провайдером `opencode-go`;
2. `POST /api/session/{id}/generate` — отправляет few-shot + CoT промпт;
3. `DELETE /api/session/{id}` — удаляет временную сессию.

Авторизация — HTTP Basic `opencode:<password>`, пароль читается из
`OPENCODE_PASSWORD` или `~/.config/opencode/service.json`. В Docker-стеке
`rag` ходит на `host.docker.internal:49375`, где `opencode-proxy` пересылает
трафик на host loopback `127.0.0.1:49374`.

Все пять ответов на скриншотах — реальные ответы генеративной модели
`deepseek-v4.1-flash` с шагами CoT, ответом и компактными источниками.

## Проверка Telegram-интерфейса

Бот `@VicShvedAIAssistant_bot` запущен отдельным контейнером
`rag-telegram-bot` в режиме long polling:

```text
INFO __main__: starting Telegram long polling
INFO aiogram.dispatcher: Start polling
INFO aiogram.dispatcher: Run polling for bot @VicShvedAIAssistant_bot id=9035104675 - 'VicShvedAIAssistant_bot'
INFO aiogram.dispatcher: Connection established (tryings = 9, bot id = 9035104675)
```

В период проверки сеть до `api.telegram.org` была нестабильной, aiogram
несколько раз переподключался; после восстановления соединения polling
продолжил работу. Логи диалогов задания 4 сняты через тот же путь
`BotService` → `RagClient` → `POST /api/v1/query` → `format_answer`, что и
сообщения Telegram-бота, и не требуют Telegram-токена.

## Тесты

Покрыты:

- гибридный retrieval и отказ на вопросах вне корпуса;
- форматирование ответа, источники и разбиение длинных сообщений;
- HTTP-клиент RAG API, ошибки и таймауты;
- rate limit, whitelist и ограничение длины вопроса;
- API и use case RAG-сервиса;
- адаптер OpenCode HTTP и выбор модели;
- индексация в Qdrant и восстановление текста чанков;
- защита от промпт-инъекций (задание 5).

## Выводы

- RAG-бот на модели `deepseek-v4.1-flash` отвечает на вопросы по базе знаний,
  приводит шаги рассуждения и источники.
- Few-shot и Chain-of-Thought подключены в промпте и проверены на реальном
  retrieval.
- На 5 контрольных вопросах найден нужный документ и сгенерирован связный
  ответ только по контексту.
- На 2 вопросах вне корпуса бот честно отвечает «Я не знаю» и не вызывает LLM.
- Telegram-интерфейс работает отдельным сервисом и не зависит от внутреннего
  устройства RAG-ядра.
