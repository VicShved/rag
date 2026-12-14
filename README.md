# rag

RAG-бот для корпоративной базы знаний QuantumForge Software.

## Сервисы

- [`apps/emb`](apps/emb/README.md) — построение эмбеддинг-индекса из Markdown
  в Qdrant.
- [`apps/rag`](apps/rag/README.md) — FastAPI RAG-сервис: поиск по индексу,
  few-shot prompting, Chain-of-Thought и ответ через OpenAI / YandexGPT /
  локальную модель.

## Документация по заданиям

### Задание 1. Исследование моделей и инфраструктуры

Сравнены локальные и облачные LLM, модели эмбеддингов, ChromaDB, FAISS,
Qdrant и pgvector. Для production выбраны Qdrant и локальная BGE-M3, для
пилота — компактная модель эмбеддингов на CPU. Подробный отчёт:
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

RAG-сервис находится в [`apps/rag`](apps/rag/README.md): поиск по Qdrant,
few-shot prompting, Chain-of-Thought и ответ через OpenAI / YandexGPT /
локальную модель. Отчёт по заданию будет добавлен после проверки сценариев.

### Задание 5. Запуск и демонстрация работы бота

Будут добавлены Docker-образ, сценарии запуска, проверка промпт-инъекций и
логи 10 запросов. Пока сервисы запускаются по инструкции из быстрого старта.

Все ответы по заданиям также собраны в
[`Project_template.md`](Project_template.md).

## Быстрый старт

Поднять Qdrant:

```bash
docker compose up -d qdrant
```

Создать окружение и установить зависимости:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r apps/emb/requirements.txt -r apps/rag/requirements.txt
cp apps/emb/.env.example apps/emb/.env
cp apps/rag/.env.example apps/rag/.env
```

Построить индекс в Qdrant:

```bash
python -m apps.emb.build_index --paths knowledge_base --collection knowledge_base
```

Проверить поиск без LLM:

```bash
python scripts/query_index.py "Кто такой Вальдо Меро?" --top-k 3
```

Запустить RAG-сервис:

```bash
uvicorn apps.rag.api:app --port 8001
```

Подробности, архитектура и примеры запросов — в
[`apps/rag/README.md`](apps/rag/README.md).
