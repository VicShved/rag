# rag
rag - result sprint 7

## Сервисы

- [`apps/emb`](apps/emb/README.md) — построение эмбеддинг-индекса из markdown
  в Chroma.
- [`apps/rag`](apps/rag/README.md) — FastAPI RAG-сервис: поиск по индексу,
  few-shot prompting, Chain-of-Thought и ответ через OpenAI / YandexGPT /
  локальную модель.

## Документация

- [`docs/task1.md`](docs/task1.md) — исследование моделей, эмбеддингов и
  векторных БД; выбор Qdrant.
- [`docs/task2.md`](docs/task2.md) — подготовка обезличенной базы знаний.
- [`knowledge_base/README.md`](knowledge_base/README.md) — описание
  вымышленной вселенной и логики замены терминов.
- [`Project_template.md`](Project_template.md) — ответы по заданиям
  проектной работы.

Быстрый старт RAG-сервиса:

```bash
cd apps/rag
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

cd ../..
uvicorn apps.rag.api:app --port 8001
```

Перед первым запросом постройте индекс:

```bash
python -m apps.emb.build_index --paths knowledge_base --collection knowledge_base
```

Подробности, архитектура и примеры запросов — в
[`apps/rag/README.md`](apps/rag/README.md).
