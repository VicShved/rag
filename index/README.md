# index — векторный индекс базы знаний

`knowledge_base.json.gz` — экспорт коллекции Qdrant `knowledge_base`,
построенной по 59 документам из [`knowledge_base`](../knowledge_base) и
одному злонамеренному тестовому документу из задания 5
([`security/malicious_document.md`](../security/malicious_document.md)).

| Параметр | Значение |
|---|---|
| Коллекция | `knowledge_base` |
| Точек (чанков) | 2 739 (2 738 базы + 1 злонамеренный) |
| Модель | `intfloat/multilingual-e5-small` |
| Размерность | 384 |
| Distance | cosine |
| Чанк | 510 токенов, overlap 76 |
| Префиксы | `query:` / `passage:` |
| Размер файла | ≈ 8 МБ |

Экспорт содержит `id`, vector и payload каждого чанка (текст, `source_path`,
`title`, `section`, offsets, хэши), а также метаданные коллекции. Он работает
и с серверным, и со встроенным Qdrant.

## Восстановление

В серверный Qdrant:

```bash
docker compose up -d qdrant
python scripts/restore_qdrant.py index/knowledge_base.json.gz --replace
```

Во встроенный Qdrant (без Docker):

```bash
QDRANT_LOCAL_PATH="$PWD/apps/emb/data/qdrant" \
  python scripts/restore_qdrant.py index/knowledge_base.json.gz --replace
```

## Проверка

```bash
QDRANT_LOCAL_PATH="$PWD/apps/emb/data/qdrant" \
  python scripts/query_index.py "Кто такой Вальдо Меро?" --top-k 3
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

## Qdrant snapshot

Для серверного Qdrant можно дополнительно снять нативный снапшот:

```bash
curl -X POST http://localhost:6333/collections/knowledge_base/snapshots
```

Снапшот создаётся на стороне сервера и скачивается через
`GET /collections/knowledge_base/snapshots/{snapshot_name}`. JSON-экспорт
удобнее для проверки и переноса между embedded и server-режимами.
