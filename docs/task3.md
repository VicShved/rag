# Задание 3. Создание векторного индекса

## Итог

Индекс собран в **Qdrant**, коллекция `knowledge_base`:

| Параметр | Значение |
|---|---|
| Документов | 59 |
| Слов в документах | 477 512 |
| Чанков в индексе | 2 738 |
| Средний чанк | 176 слов / 1 190 символов |
| Модель | `intfloat/multilingual-e5-small` |
| Размерность | 384 |
| Distance | cosine |
| Chunk size | 510 токенов |
| Chunk overlap | 76 токенов |
| Время индексации | 330 с (5,5 мин) на CPU |
| Артефакт | [`index/knowledge_base.json.gz`](../index/knowledge_base.json.gz) |

Индекс также доступен как коллекция Qdrant по адресу `http://localhost:6333`
после `docker compose up -d qdrant` и восстановления из артефакта.

> В задании 5 в коллекцию тем же пайплайном добавлен 1 злонамеренный чанк
> `security/malicious_document.md` для демонстрации защиты от
> промпт-инъекций. Итоговый артефакт содержит 2 739 точек; базовые 2 738
> чанков из 59 документов не изменились. Подробнее — в
> [`docs/task5.md`](task5.md).

## Модель эмбеддингов

Выбрана **`intfloat/multilingual-e5-small`**:

- репозиторий: <https://huggingface.co/intfloat/multilingual-e5-small>;
- размерность: **384**;
- контекст: **512 токенов**;
- размер: около 471 МБ, 118 млн параметров;
- multilingual: русский, английский и другие языки компании;
- хорошо работает на CPU, не требует GPU для пилота.

Почему не MiniLM: у `paraphrase-multilingual-MiniLM-L12-v2` в
`sentence_bert_config.json` стоит `max_seq_length: 128`. При таком лимите
чанки получаются около 45 слов, что меньше рекомендованных 100–300 слов.
У E5-small контекст 512 токенов, поэтому чанк 510 токенов даёт в среднем
176 слов. BGE-M3 остаётся production-вариантом из Задания 1: у неё 1024
размерности и контекст 8192, но на CPU она заметно тяжелее.

E5 требует префиксы задач. В `apps/emb` они задаются настройками:

```text
EMBEDDING_QUERY_PREFIX=query:
EMBEDDING_DOCUMENT_PREFIX=passage:
```

При индексации к тексту добавляется `passage: `, при запросе — `query: `.
Префиксы сохраняются в метаданных коллекции, поэтому RAG-сервис использует
те же значения, что и индексатор.

## Чанкинг

Используется `RecursiveCharacterTextSplitter` из LangChain с
`Language.MARKDOWN` и токеновым `length_function`:

```text
chunk_size     = 510 токенов
chunk_overlap  = 76 токенов (15%)
```

Размер чанка вычисляется от `max_seq_length` модели с запасом 2 токена;
значение ограничено сверху `CHUNK_SIZE_CAP_TOKENS=512`.

Для каждого чанка сохраняются:

- `source_path`, `source_name`, `source_sha256`;
- `document_id`, `chunk_id`, `chunk_index`, `chunk_total`;
- `char_start`, `char_end`, `chunk_sha256`;
- `section` — путь заголовков Markdown;
- `title`, `embedding_model`, `embedding_dim`, `chunk_size`, `chunk_overlap`.

Текст чанка лежит в `payload["text"]`. Это позволяет RAG-сервису возвращать
цитаты и ссылки на исходный документ без повторного чтения файлов.

Служебный `knowledge_base/README.md` в индекс не попадает: при обходе
директории файлы из `EXCLUDED_FILE_NAMES` пропускаются. В индексе остаются
ровно 59 содержательных документов (плюс 1 злонамеренный документ,
добавленный отдельно в задании 5).

## Qdrant

Коллекция создаётся с `VectorParams(size=384, distance=Cosine)`.
В `collection.metadata` записываются:

```json
{
  "embedding_model": "intfloat/multilingual-e5-small",
  "embedding_dim": 384,
  "chunk_size": 510,
  "chunk_overlap": 76,
  "chunk_unit": "tokens",
  "normalize_embeddings": true,
  "embedding_query_prefix": "query:",
  "embedding_document_prefix": "passage:",
  "distance": "cosine",
  "index_version": "1"
}
```

При повторной индексации адаптер сверяет модель, размерность, distance,
нормализацию и префиксы. При несовпадении возвращается
`collection_mismatch`, а не смешиваются несовместимые векторы.

Для `source_path`, `source_name` и `document_id` создаются payload-индексы
типа `keyword` (в серверном Qdrant; во встроенном они не нужны).

`write_mode=upsert` обновляет чанки документа и удаляет устаревшие,
`write_mode=replace` пересоздаёт коллекцию. Для чистого пересбора
использовался `replace`.

### Где запускается

В репозитории есть [`docker-compose.yml`](../docker-compose.yml) с сервисом
Qdrant `v1.20.3` и volume `qdrant_storage`.

В среде, где собирался отчёт, Docker Hub был недоступен, поэтому индекс
построен во **встроенном Qdrant** (`QDRANT_LOCAL_PATH`) — это тот же движок
Qdrant, но без сетевого сервера. Для проверки и сдачи индекс экспортирован
в переносимый JSON-артефакт. На сервере достаточно указать `QDRANT_URL` и
восстановить коллекцию тем же скриптом.

## Пример запроса к индексу

```bash
QDRANT_LOCAL_PATH="$PWD/apps/emb/data/qdrant" \
  python scripts/query_index.py "Кто такой Вальдо Меро?" --top-k 3
```

Фрагмент ответа:

```json
{
  "question": "Кто такой Вальдо Меро?",
  "collection": "knowledge_base",
  "embedding_model": "intfloat/multilingual-e5-small",
  "embedding_dim": 384,
  "indexed_chunks": 2738,
  "results": [
    {
      "rank": 1,
      "score": 0.861,
      "source_path": "knowledge_base/Вальдо Меро.md",
      "title": "Вальдо Меро",
      "section": "Вальдо Меро",
      "chunk_index": 0,
      "text": "# Вальдо Меро ... Вальдо Меро — мастер-адепт и гранд-мастер Нового Клана адептов ..."
    },
    {
      "rank": 2,
      "score": 0.855,
      "source_path": "knowledge_base/Вальдо Меро.md",
      "section": "Вальдо Меро > Биография"
    }
  ]
}
```

Другие проверочные запросы:

| Запрос | Top-1 | Score |
|---|---|---|
| Кто такой Вальдо Меро? | `knowledge_base/Вальдо Меро.md` | 0,861 |
| Кто такой Тёмный Цезо? | `knowledge_base/Тёмный Цезо.md` | 0,876 |
| Где находится резиденция Элло Дери Паро? | `knowledge_base/Элло Дери Паро.md` | 0,830 |

Во всех трёх случаях первый результат — нужный документ и релевантный
фрагмент. Для запроса «Что такое Учение двух?» релевантный фрагмент
находится на 6-м месте: dense-поиск E5 размывает редкий термин в длинном
чанке. Это ограничение стоит закрыть гибридным поиском (dense + sparse)
или реранкером в Задании 4; Qdrant для этого уже выбран в Задании 1.

## Восстановление индекса

Серверный Qdrant:

```bash
docker compose up -d qdrant
python scripts/restore_qdrant.py index/knowledge_base.json.gz --replace
```

Встроенный Qdrant:

```bash
QDRANT_LOCAL_PATH="$PWD/apps/emb/data/qdrant" \
  python scripts/restore_qdrant.py index/knowledge_base.json.gz --replace
```

Проверка:

```bash
QDRANT_LOCAL_PATH="$PWD/apps/emb/data/qdrant" \
  python scripts/query_index.py "Кто такой Тёмный Цезо?" --top-k 3
```

## Пересборка

```bash
QDRANT_LOCAL_PATH="$PWD/apps/emb/data/qdrant" \
  python -m apps.emb.build_index \
    --paths knowledge_base \
    --collection knowledge_base \
    --write-mode replace

QDRANT_LOCAL_PATH="$PWD/apps/emb/data/qdrant" \
  python scripts/export_qdrant.py \
    --collection knowledge_base \
    --output index/knowledge_base.json.gz
```

## Что изменено в коде

- `apps/emb/build_index.py`: `QdrantVectorStore` вместо Chroma;
- `apps/rag/infrastructure/qdrant.py`: `QdrantRetriever` вместо Chroma;
- `apps/emb/config.py`, `apps/rag/config.py`: настройки Qdrant, модели,
  префиксов и лимита контекста;
- `apps/rag/container.py`: регистрация Qdrant-адаптера;
- `docker-compose.yml`: сервис Qdrant;
- `scripts/query_index.py`: поиск по индексу без LLM;
- `scripts/export_qdrant.py`, `scripts/restore_qdrant.py`: переносимый
  артефакт и его восстановление;
- тесты: `test_qdrant_store.py`, `test_qdrant_retriever.py`.

Chroma из проекта удалена: и индексатор, и RAG-сервис по умолчанию работают
с Qdrant. Порты `VectorStorePort` и `RetrieverPort` остались, поэтому
application-код и API не менялись.

## Ограничения

- Индекс собран на CPU; на GPU время можно сократить в несколько раз.
- Dense-поиск иногда проигрывает точному совпадению редкого термина —
  нужен гибридный поиск или реранкер.
- Артефакт `index/knowledge_base.json.gz` — это экспорт коллекции, а не
  нативный snapshot сервера. Для серверного Qdrant нативный snapshot
  снимается через `POST /collections/knowledge_base/snapshots`.
