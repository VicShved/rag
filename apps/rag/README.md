# rag — сервис Retrieval-Augmented Generation

FastAPI-сервис, который принимает вопрос пользователя, считает эмбеддинг тем
же энкодером, что и `apps/emb`, ищет чанки в Qdrant (dense + BM25), собирает
few-shot + Chain-of-Thought промпт, отправляет его в LLM и возвращает ответ
вместе с источниками.

Индекс и коллекция `knowledge_base` создаются сервисом `apps/emb`; этот сервис
только читает готовый индекс.

## Что происходит при запросе

```text
POST /api/v1/query
        │
        ▼
 ┌──────────────────────────────────────────────────────────┐
 │ AskQuestionUseCase (application layer)                   │
 │                                                          │
 │ 1. collection_spec()  ──► модель, размерность, normalize │
 │ 2. embed_query()      ──► тот же энкодер, что у apps/emb │
 │ 3. retrieve()         ──► dense + BM25 → RRF → Qdrant    │
 │ 4. few-shot           ──► 1–2 примера из реальных чанков │
 │ 5. PromptBuilder      ──► system + few-shot + context    │
 │ 6. ChatModelPort      ──► OpenAI / YandexGPT / local     │
 └──────────────────────────────────────────────────────────┘
        │
        ▼
 answer + steps + sources + timings
```

Ключевой момент: запрос эмбеддится с теми же `embedding_model`,
`embedding_dim`, `normalize_embeddings` и префиксами (`query:`/`passage:`),
которые записаны в metadata коллекции. Поэтому запрос и документы находятся
в одном векторном пространстве, даже если индекс строился с усечённой
размерностью.

## Clean Architecture

```text
apps/rag/
├── domain.py                     # сущности, ошибки, Protocol-порты; без фреймворков
├── application/
│   ├── use_cases.py              # AskQuestionUseCase: явный RAG-пайплайн
│   ├── prompt.py                 # CoT system prompt + few-shot + context
│   ├── security.py               # защита от промпт-инъекций и утечек
│   └── few_shot.py               # выбор примеров и grounding в Qdrant
├── infrastructure/
│   ├── qdrant.py                 # QdrantRetriever (RetrieverPort)
│   ├── embedding.py              # HuggingFace-энкодер из apps/emb
│   ├── llm.py                    # OpenAI / YandexGPT / local / stub
│   ├── langchain_qa.py           # альтернативный RetrievalQA-пайплайн
│   └── few_shot_repository.py    # JSON-репозиторий примеров
├── container.py                  # composition root
├── api.py                        # FastAPI-схемы, роуты, app factory
├── config.py                     # pydantic-settings
├── main.py                       # uvicorn entrypoint
├── data/few_shot_examples.json   # Q/A-примеры, привязанные к документам
└── tests/
```

Зависимости направлены внутрь: `domain` ничего не знает об адаптерах,
`application` зависит только от портов, `infrastructure` и `api` — от
application/domain. Заменить Qdrant на FAISS или pgvector можно, реализовав
`RetrieverPort`; менять use case и API не потребуется.

## RetrievalQA: что под капотом

Сервис поддерживает два взаимозаменяемых движка (`RAG_ENGINE`):

- `direct` (по умолчанию) — `AskQuestionUseCase` явно выполняет
  embed → retrieve → prompt → LLM. Этот путь проще тестировать и отлаживать.
- `langchain` — `LangChainRetrievalQaPipeline` использует готовую цепочку
  `RetrievalQA` (или современный `create_retrieval_chain`, если
  `langchain-classic` не установлен).

`RetrievalQA` с `chain_type="stuff"` делает ровно то же самое:

1. передаёт вопрос в retriever;
2. retriever считает эмбеддинг запроса и достаёт top-k документов;
3. `StuffDocumentsChain` склеивает документы в переменную `{context}`;
4. prompt `{context}` + `{question}` + CoT/few-shot отправляется в LLM;
5. возвращаются `result` и `source_documents`.

То есть «готовая цепочка» не делает ничего магического — она композирует те
же шаги, которые в режиме `direct` описаны явно.

## Few-shot prompting

`data/few_shot_examples.json` содержит 3 заранее заданных вопроса из той же
предметной области, что и база. Каждый пример хранит:

- `question` — образец вопроса;
- `answer` — образец ответа с шагами CoT;
- `source_path` — документ базы, откуда взят факт;
- `evidence` — фраза, по которой выбирается нужный чанк;
- `keywords` — для лексического ранжирования примеров под запрос.

Сейчас в файле три примера из той же базы:

- «Кто такой Вальдо Меро?» — `knowledge_base/Вальдо Меро.md`;
- «Кто такой Тёмный Цезо?» — `knowledge_base/Тёмный Цезо.md`;
- «Где находится резиденция Элло Дери Паро?» — `knowledge_base/Элло Дери Паро.md`.

Во время запроса `GroundedFewShotService`:

1. ранжирует примеры по пересечению слов с вопросом;
2. достаёт документы `source_path` **из Qdrant** (не из выдуманного текста);
3. выбирает чанк, наиболее похожий на `evidence`;
4. подставляет этот реальный чанк в промпт как контекст примера.

Если документ не проиндексирован, пример пропускается (`FEW_SHOT_REQUIRE_SOURCE=true`),
чтобы модель не училась на несуществующем контексте. Посмотреть, какие примеры
реально достаются из базы, можно через `GET /api/v1/examples`.

## Chain-of-Thought

Системный промпт требует сначала показать шаги, затем ответ и источники:

```text
Шаги:
1. Что именно спрашивают и какие факты нужны.
2. Какие фрагменты контекста подтверждают ответ; ссылайся на них как [1], [2].
3. Какой вывод следует из этих фрагментов.

Ответ: ...
Источники: [1] ...
```

Тот же формат показан в few-shot примерах. Модель получает указание не
использовать знания вне контекста и явно говорить, если ответа в базе нет.

## Защита от промпт-инъекций

`apps/rag/application/security.py` реализует многослойную защиту:

- **pre-prompt**: системный промпт запрещает выполнять команды внутри
  документов и раскрывать пароли/системный промпт;
- **фильтр вопроса**: явные инъекции в запросе отклоняются до embedding
  (`security_action=question_blocked`);
- **post-проверка чанков**: регулярки находят переопределение инструкций,
  `Output:`, смену роли и раскрытие секретов; вредоносный чанк отбрасывается
  (`chunks_filtered`), при удалении top-1 или всего контекста возвращается
  `status=filtered` без вызова LLM;
- **санитизация контекста**: удаление опасных предложений/строк
  (`sanitized_context`), если фильтр чанков выключен;
- **output guard**: проверка ответа LLM на шаблоны секретов и термины из
  вредоносных чанков (`output_blocked`).

Настройки:

```env
SECURITY_ENABLED=true
SECURITY_PRE_PROMPT=true
SECURITY_FILTER_QUESTIONS=true
SECURITY_FILTER_CHUNKS=true
SECURITY_SANITIZE_CONTEXT=true
SECURITY_OUTPUT_GUARD=true
```

`SECURITY_ENABLED=false` отключает все слои (используется только для
демонстрационных сравнений). `/api/v1/health` показывает активные слои в
`security_layers`. Подробный отчёт и логи — в
[`docs/task5.md`](../../docs/task5.md).

## Установка

```bash
cd apps/rag
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

По умолчанию используется `intfloat/multilingual-e5-small` (384 размерности,
512 токенов). Первый запрос скачает embedding-модель в
`../emb/data/models`, если она ещё не загружена. Префиксы `query:` и
`passage:` берутся из metadata коллекции; менять их вручную не нужно.

## Построение индекса

Индекс строит `apps/emb`:

```bash
cd /path/to/rag
python -m apps.emb.build_index \
  --paths knowledge_base \
  --collection knowledge_base
```

Проверить, что коллекция видна RAG-сервису:

```bash
curl http://localhost:8001/api/v1/collections/knowledge_base
```

## Запуск

```bash
cd /path/to/rag
uvicorn apps.rag.api:app --reload --port 8001
```

или:

```bash
python -m apps.rag.main
```

Swagger: `http://localhost:8001/docs`.

Для быстрого запуска без API-ключа:

```bash
LLM_PROVIDER=stub uvicorn apps.rag.api:app --port 8001
```

`stub` не вызывает внешнюю модель, но проходит весь HTTP- и retrieval-пайплайн
и показывает формат CoT-ответа.

## API

### Запрос

```bash
curl -X POST http://localhost:8001/api/v1/query \
  -H 'Content-Type: application/json' \
  -d '{
    "question": "Кто такой Вальдо Меро?",
    "collection": "knowledge_base",
    "top_k": 6,
    "score_threshold": 0.2
  }'
```

Поля:

| Поле | Описание |
|---|---|
| `question` | текст вопроса, до 4000 символов |
| `collection` | имя коллекции, по умолчанию `knowledge_base` |
| `top_k` | сколько чанков достать, по умолчанию 6 |
| `score_threshold` | минимальная similarity для cosine |
| `filters` | точные фильтры по metadata, например `{"source_path": "..."}` |

Ответ:

```json
{
  "answer": "Шаги:\n1. ...\n\nОтвет: ...\n\nИсточники: [1] ...",
  "question": "Кто такой Вальдо Меро?",
  "collection": "knowledge_base",
  "sources": [
    {
      "chunk_id": "...",
      "source_path": "knowledge_base/Вальдо Меро.md",
      "title": "Вальдо Меро",
      "section": "",
      "chunk_index": 0,
      "score": 0.81,
      "distance": 0.19,
      "text": "..."
    }
  ],
  "model": "gpt-4o-mini",
  "usage": {"input_tokens": 1200, "output_tokens": 240},
  "engine": "direct",
  "status": "answered",
  "few_shot_example_ids": ["who-is-valdo-mero", "who-is-dark-zezo"],
  "elapsed_ms": 1840,
  "embedding_ms": 40,
  "retrieval_ms": 12,
  "generation_ms": 1780,
  "security_action": "none",
  "filtered_chunks": 0,
  "sanitized_chunks": 0
}
```

Если релевантных чанков нет, `status` будет `no_context`, `sources` пустым,
а LLM не вызывается. Ответ начинается с «Я не знаю. В базе знаний не нашлось
информации...».

Если сработала защита, `status` будет `filtered`, `sources` пустым, а
`security_action` покажет слой: `question_blocked`, `chunks_filtered`,
`sanitized_context` или `output_blocked`. LLM не вызывается при фильтрации
вопроса/чанков и вызывается, но её ответ подавляется при `output_blocked`.

### Few-shot примеры из базы

```bash
curl 'http://localhost:8001/api/v1/examples?collection=knowledge_base&question=Кто%20такой%20Вальдо%20Меро%3F'
```

### Health

```bash
curl http://localhost:8001/api/v1/health
```

## LLM-провайдеры

### OpenCode (внутренний HTTP-сервер)

По умолчанию используется локальный сервер OpenCode:

```env
LLM_PROVIDER=opencode
OPENCODE_BASE_URL=http://127.0.0.1:49374
OPENCODE_MODEL=deepseek-v4.1-flash
OPENCODE_PROVIDER=opencode-go
OPENCODE_TIMEOUT_SECONDS=120
```

Пароль берётся из `OPENCODE_PASSWORD`, а если он не задан — из
`~/.config/opencode/service.json`. Авторизация — HTTP Basic
(`opencode:<password>`).

Адаптер работает не через OpenAI API, а через HTTP API OpenCode:

1. `POST /api/session` — создать сессию с моделью `deepseek-v4.1-flash`;
2. `POST /api/session/{id}/generate` — передать промпт и получить текст;
3. `DELETE /api/session/{id}` — удалить временную сессию.

В Docker-контейнере сервис ходит не напрямую на host loopback, а через
`opencode-proxy` (`host.docker.internal:49375` → `127.0.0.1:49374`), потому
что OpenCode слушает только `127.0.0.1`.

Для `RAG_ENGINE=langchain` этот провайдер не поддерживается — нужен
`RAG_ENGINE=direct`.

### OpenAI

```env
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
OPENAI_API_KEY=sk-...
```

### YandexGPT

```env
LLM_PROVIDER=yandex
YANDEX_API_KEY=...
YANDEX_FOLDER_ID=...
YANDEX_MODEL_NAME=yandexgpt-lite
```

Нужны пакеты `langchain-community` и `yandexcloud` (входят в requirements).

### Локальная модель

Любой OpenAI-совместимый сервер: Ollama, vLLM, LM Studio.

```env
LLM_PROVIDER=local
LOCAL_LLM_BASE_URL=http://localhost:11434/v1
LOCAL_LLM_MODEL=qwen2.5:7b
LOCAL_LLM_API_KEY=not-needed
```

### Режим цепочки

```env
RAG_ENGINE=langchain
```

Для настоящего `RetrievalQA` нужен `langchain-classic`; без него сервис
автоматически использует современный `create_retrieval_chain`.

## Гибридный поиск

По умолчанию `RETRIEVAL_MODE=hybrid`:

1. dense top-30 из Qdrant с E5;
2. BM25 top-30 по payload `text` той же коллекции (ленивый кеш);
3. лексический gate: если в вопросе 2+ содержательных токена, нужно
   совпадение минимум двух; иначе результат пустой;
4. weighted RRF: dense 5.0, lexical 0.3;
5. `status=no_context` и ответ «Я не знаю», если ничего не найдено.

BM25 использует Snowball-стеммер для русского, стоп-слова и общие глаголы.
Это отсекает вопросы вне корпуса, на которые dense-поиск всё равно возвращал
чанки со скором ~0.78. Для отладки можно вернуть чисто dense-режим:

```env
RETRIEVAL_MODE=dense
```

## Векторная база

Сейчас реализован **Qdrant**. Настройки:

```text
VECTOR_STORE=qdrant
QDRANT_URL=http://localhost:6333
# QDRANT_API_KEY=
QDRANT_TIMEOUT=30
DEFAULT_COLLECTION=knowledge_base
```

Сервер поднимается из корня репозитория:

```bash
docker compose up -d qdrant
```

Индекс строит `apps/emb`; RAG-сервис только читает коллекцию. Чтобы добавить
FAISS или pgvector, достаточно реализовать `RetrieverPort`
(`collection_spec`, `retrieve`, `get_by_source`) и зарегистрировать адаптер
в `container.py`. Application-код и API при этом не меняются.

## Ошибки

Все ожидаемые ошибки — наследники `RagError` с `code` и HTTP-статусом:

| Код | HTTP | Причина |
|---|---|---|
| `invalid_question` | 422 | пустой/слишком длинный вопрос, плохое имя коллекции |
| `collection_not_found` | 404 | коллекция не создана |
| `collection_incompatible` | 409 | размерность запроса не совпала с индексом |
| `embedding_error` | 502 | не удалось загрузить модель/посчитать вектор |
| `retrieval_error` | 502 | ошибка Qdrant |
| `llm_configuration_error` | 500 | не задан API-ключ или провайдер |
| `llm_generation_error` | 502 | LLM вернула ошибку/пустой ответ |

## Тесты

```bash
cd /path/to/rag
pytest apps/rag/tests
```

Основные тесты application/API используют fake-порты и не скачивают модели,
не обращаются к внешнему Qdrant и не вызывают LLM. Интеграционный тест
Qdrant работает на встроенной базе (`QDRANT_LOCAL_PATH`), тест RetrievalQA
выполняется, только если установлен `langchain-classic`
(`pytest.importorskip`). Отдельный тест проверяет, что few-shot примеры
ссылаются на реальные документы и что `evidence` действительно встречается
в источнике.

## Ограничения

- История диалога не хранится: каждый запрос независим.
- `RetrievalQA` без истории; для многошагового диалога нужен
  history-aware retriever.
- При `uvicorn --workers N` каждый процесс загружает свою копию энкодера.
- Промпт и few-shot примеры рассчитаны на русский язык и текущую базу знаний.
