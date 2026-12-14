# rag

RAG-бот для корпоративной базы знаний QuantumForge Software.

## Сервисы

- [`apps/emb`](apps/emb/README.md) — построение эмбеддинг-индекса из Markdown
  в Qdrant.
- [`apps/rag`](apps/rag/README.md) — FastAPI RAG-сервис: поиск по индексу,
  few-shot prompting, Chain-of-Thought и ответ через OpenAI / YandexGPT /
  локальную модель.

## Документация

- [`docs/task1.md`](docs/task1.md) — исследование моделей, эмбеддингов и
  векторных БД; выбор Qdrant.
- [`docs/task2.md`](docs/task2.md) — подготовка обезличенной базы знаний.
- [`docs/task3.md`](docs/task3.md) — эмбеддинг-модель, чанкинг и векторный
  индекс в Qdrant.
- [`knowledge_base/README.md`](knowledge_base/README.md) — описание
  вымышленной вселенной и логики замены терминов.
- [`Project_template.md`](Project_template.md) — ответы по заданиям
  проектной работы.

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
