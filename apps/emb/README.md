# emb — сервис построения эмбеддинг-индекса

FastAPI-сервис читает markdown-файлы, режет их на чанки, считает эмбеддинги
через HuggingFace-модель и сохраняет результат в Qdrant. Готовый индекс
читает RAG-сервис [`apps/rag`](../rag/README.md).

## Возможности

- асинхронная индексация через очередь задач;
- передача путей к файлам на сервере, без upload;
- токеновый чанкинг с точными character offsets;
- параметры по умолчанию берутся из конфигурации модели;
- хранение текста чанка и метаданных в Qdrant (`payload["text"]`);
- промежуточный `records.jsonl` с эмбеддингами и метаданными;
- Prometheus-метрики очереди, job-ов и батчей эмбеддингов;
- `VectorStorePort` и Qdrant-адаптер с проверкой совместимости коллекции.

## Структура

```text
apps/emb/
├── build_index.py   # пайплайн: чтение → чанки → эмбеддинги → Qdrant + CLI
├── domain.py        # сущности, DTO, Protocol-порты, ошибки
├── jobs.py          # in-memory реестр async-задач
├── config.py        # настройки через pydantic-settings
├── api.py           # FastAPI-роуты и схемы
├── main.py          # uvicorn entrypoint
└── tests/
```

`domain.py` не зависит от FastAPI, LangChain и Qdrant. `build_index.py`
содержит основную логику и инфраструктурные адаптеры, как было запрошено.

## Установка

```bash
cd apps/emb
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Первый запуск скачает модель с HuggingFace в `data/models`.

## Запуск API

```bash
cd /path/to/rag
uvicorn apps.emb.api:app --reload
```

или:

```bash
python -m apps.emb.main
```

Документация: `http://localhost:8000/docs`.

## Модель эмбеддингов

По умолчанию используется `intfloat/multilingual-e5-small`: 384 размерности,
контекст 512 токенов. Для E5 задаются префиксы:

```text
EMBEDDING_QUERY_PREFIX=query:
EMBEDDING_DOCUMENT_PREFIX=passage:
```

Для BGE-M3 или MiniLM оба префикса нужно оставить пустыми. Максимальная
длина последовательности задаётся `EMBEDDING_MAX_SEQ_LENGTH=512`; адаптер
не позволяет превысить архитектурный лимит модели.

## Индексация

### Минимальный запрос

```bash
curl -X POST http://localhost:8000/api/v1/index \
  -H 'Content-Type: application/json' \
  -d '{
    "paths": ["knowledge_base/Вальдо Меро.md"]
  }'
```

Ответ `202 Accepted`:

```json
{
  "job_id": "job_...",
  "status": "queued",
  "status_url": "/api/v1/jobs/job_..."
}
```

### Параметры

| Параметр | По умолчанию |
|---|---|
| `paths` | обязателен |
| `model_name` | `DEFAULT_EMBEDDING_MODEL` |
| `chunk_size` | `min(model.max_seq_length - reserve, 512)` токенов |
| `chunk_overlap` | `int(0.15 * chunk_size)` |
| `embedding_dim` | родная размерность модели |
| `collection` | `knowledge_base` |
| `distance` | `cosine` |
| `write_mode` | `upsert` |
| `normalize_embeddings` | `true` |

Если `embedding_dim` меньше родной размерности модели, вектор усекается.
При `normalize_embeddings=true` после усечения выполняется повторная
L2-нормализация. Если `embedding_dim` больше родной размерности — ошибка.

### Статус задачи

```bash
curl http://localhost:8000/api/v1/jobs/job_...
```

```json
{
  "job_id": "job_...",
  "status": "succeeded",
  "file_count": 1,
  "queue_wait_ms": 12,
  "processing_ms": 8420,
  "total_ms": 8432,
  "progress": {
    "stage": "done",
    "files_total": 1,
    "files_done": 1,
    "chunks_done": 42,
    "current_file": "knowledge_base/Вальдо Меро.md"
  },
  "resolved_params": {
    "model_name": "intfloat/multilingual-e5-small",
    "chunk_size": 510,
    "chunk_overlap": 76,
    "chunk_unit": "tokens",
    "embedding_dim": 384,
    "collection": "knowledge_base",
    "distance": "cosine",
    "write_mode": "upsert",
    "normalize_embeddings": true
  },
  "result": {
    "total_chunks": 42,
    "upserted": 42,
    "deleted_stale": 0,
    "records_path": ".../data/jobs/job_....jsonl",
    "files": []
  },
  "error": null
}
```

### Промежуточные записи

```bash
curl -O http://localhost:8000/api/v1/jobs/job_.../records
```

Формат JSONL:

```json
{"id": "...", "text": "...", "embedding": [0.1, ...], "metadata": {...}}
```

### Чанк и коллекция

```bash
curl 'http://localhost:8000/api/v1/chunks/<chunk_id>?collection=knowledge_base'
curl http://localhost:8000/api/v1/collections/knowledge_base
```

## CLI

CLI использует тот же пайплайн, что и API:

```bash
cd /path/to/rag
python -m apps.emb.build_index \
  --paths knowledge_base/Вальдо Меро.md \
  --collection knowledge_base
```

Можно передать несколько файлов или директорию:

```bash
python -m apps.emb.build_index \
  --paths knowledge_base \
  --chunk-size 510 \
  --chunk-overlap 76 \
  --model-name intfloat/multilingual-e5-small
```

Отключить запись промежуточного JSONL:

```bash
python -m apps.emb.build_index --paths knowledge_base --no-records
```

## Хранилище

### Qdrant

По умолчанию индекс пишется в Qdrant-сервер:

```text
VECTOR_STORE=qdrant
QDRANT_URL=http://localhost:6333
# QDRANT_API_KEY=
QDRANT_TIMEOUT=30
```

Сервер поднимается из корня репозитория:

```bash
docker compose up -d qdrant
```

Для тестов и offline-демо можно включить встроенный Qdrant:

```text
QDRANT_LOCAL_PATH=data/qdrant
```

В коллекции хранятся:

- `id` — UUID чанка;
- vector — эмбеддинг;
- `payload.text` — текст чанка;
- остальной payload — путь к исходнику, offsets, хэши, секция, модель и т.д.

Метаданные коллекции (`embedding_model`, `embedding_dim`, `distance`,
`normalize_embeddings`, `chunk_size`) записываются в `collection.metadata`.
При несовпадении модели, размерности, distance или `normalize_embeddings`
с уже существующей коллекцией возвращается ошибка `collection_mismatch`.
Payload-индексы создаются для `source_path`, `source_name` и `document_id`.

`write_mode=upsert` обновляет чанки документа и удаляет устаревшие.
`write_mode=replace` удаляет коллекцию перед индексацией — используйте
осторожно.

Снапшот коллекции:

```bash
curl -X POST http://localhost:6333/collections/knowledge_base/snapshots
```

## Восстановление текста из исходника

В текущей версии текст чанка уже лежит в БД, но есть вспомогательная функция:

```python
from apps.emb.build_index import restore_chunk_text

text = restore_chunk_text(
    metadata,
    settings.input_roots,
    project_root=settings.project_root,
)
```

Она проверяет `source_sha256`, читает файл с диска, вырезает
`[char_start:char_end]` и сверяет `chunk_sha256`. Используется для проверки
целостности и аварийного восстановления.

## Метрики Prometheus

Эндпоинт:

```text
GET /metrics
```

### Очередь и job-ы

```text
emb_index_jobs_queued
emb_index_jobs_running
emb_index_files_queued
```

`emb_index_files_queued` — только файлы в job-ах, которые ещё не начали
выполняться.

```text
emb_index_queue_wait_seconds          # histogram: submit → start
emb_index_job_duration_seconds        # histogram: start → finish
emb_index_job_duration_seconds_last
emb_index_last_job_finished_timestamp_seconds
emb_index_last_job_files
emb_index_last_job_chunks
```

`processing_ms` в статусе job считается от старта выполнения до завершения
и включает загрузку модели.

### Батчи эмбеддингов

Батч — это один вызов `embed_documents` на группу чанков размером
`EMBEDDING_BATCH_SIZE`.

```text
emb_embedding_duration_seconds
emb_embedding_duration_seconds_min
emb_embedding_duration_seconds_avg
emb_embedding_duration_seconds_max
emb_embedding_duration_seconds_last
emb_embedding_last_processed_timestamp_seconds
emb_model_load_duration_seconds
```

### Счётчики

```text
emb_index_jobs_total{status="succeeded|failed"}
emb_index_errors_total{code="..."}
emb_index_files_total
emb_index_chunks_total
```

### Примеры PromQL

```promql
emb_index_files_queued

histogram_quantile(
  0.95,
  rate(emb_embedding_duration_seconds_bucket[5m])
)

emb_embedding_duration_seconds_last

histogram_quantile(
  0.95,
  rate(emb_index_job_duration_seconds_bucket[5m])
)

time() - emb_index_last_job_finished_timestamp_seconds
```

Метрики process-local. При `uvicorn --workers N` у каждого процесса будет
свой JobManager и свои значения; для корректной общей картины нужен один
процесс или multiprocess-режим `prometheus-client`.

## Тесты

```bash
cd /path/to/rag
pytest apps/emb/tests
```

Тесты используют fake-embedder и fake-vector-store, поэтому не скачивают
модели и не требуют запущенного Qdrant. Интеграционный тест Qdrant работает
на встроенной базе (`QDRANT_LOCAL_PATH`). Для проверки реального стека можно
отдельно запустить CLI на одном файле.
