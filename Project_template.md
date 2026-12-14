# Проектная работа. RAG-бот QuantumForge Software

## Задание 1. Исследование моделей и инфраструктуры

Выбрана **Qdrant**. Причины: production-функции из коробки (payload-фильтры,
гибридный поиск dense+sparse, снапшоты, репликация, мультитенантность),
Apache 2.0, данные можно держать в VPC, предсказуемая стоимость. FAISS —
библиотека без метаданных и HA; ChromaDB удобна для MVP, но слабее в
production; PostgreSQL + pgvector — сильная альтернатива при уже существующем
PostgreSQL, но Qdrant выбран из-за нативного гибридного поиска, filterable
HNSW и как новый для меня инструмент.

Стек: Qdrant + локальная BGE-M3 + гибрид LLM (OpenAI GPT-4.1 mini для общих
запросов, локальная Qwen3-14B/32B для конфиденциальных). Сервер: Qdrant
8 vCPU/32 ГБ/500 ГБ NVMe, app+emb 8 vCPU/32 ГБ, L4 24 ГБ опционально.

Подробный отчёт: [docs/task1.md](docs/task1.md).

## Задание 2. Подготовка базы знаний

Собрана обезличенная база по вымышленной вселенной «Орбитальные хроники».
Исходные 59 статей русской Вукипедии очищены от HTML, английских пояснений
и служебных разделов, а ключевые термины заменены:

- персонажи, планеты, расы и оружие — на вымышленные несклоняемые имена;
- понятия — на русские слова с сохранением склонения (`джедай → адепт`,
  `ситх → отступник`, `Сила → Энергия`, `Империя → Держава`,
  `Республика → Федерация`, `дроид → автоматон`, `клон → репликант`);
- устойчивые фразы — `Звезда Смерти → Сфера Морна`,
  `Тысячелетний сокол → Странствующий морн`,
  `световой меч → плазменный клинок`, `Правило двух → Учение двух`.

Итог: 59 документов, 49 из них длиннее 100 слов, словарь замен
`knowledge_base/terms_map.json` на 16 000+ соответствий. Проверка
`scripts/validate_kb.py` проходит: дублей нет, H1 есть, английских вставок
и явных терминов Star Wars не найдено.

Подробнее: [knowledge_base/README.md](knowledge_base/README.md) и
[docs/task2.md](docs/task2.md).

## Задание 3. Создание векторного индекса

Индекс собран в **Qdrant**, коллекция `knowledge_base`. Chroma удалена:
и индексатор `apps/emb`, и RAG-сервис работают через `QdrantVectorStore`
и `QdrantRetriever`.

- Модель: **`intfloat/multilingual-e5-small`**,
  <https://huggingface.co/intfloat/multilingual-e5-small>, 384 размерности,
  контекст 512 токенов.
- База: 59 документов, 477 512 слов.
- Чанки: 510 токенов, overlap 76; всего **2 738** чанков, в среднем
  176 слов. Для каждого сохранены `source_path`, `title`, `section`,
  `chunk_index`, character offsets и хэши.
- Индексация: **330 с** на CPU (включая загрузку модели).
- Qdrant: cosine, payload-индексы по `source_path`, `source_name`,
  `document_id`, метаданные модели и префиксов в `collection.metadata`.
- Артефакт: [`index/knowledge_base.json.gz`](index/knowledge_base.json.gz)
  (2 738 точек, 384d, ≈13 МБ), восстанавливается
  `scripts/restore_qdrant.py`.

Проверка поиска:

```bash
QDRANT_LOCAL_PATH="$PWD/apps/emb/data/qdrant" \
  python scripts/query_index.py "Кто такой Вальдо Меро?" --top-k 3
```

Top-1 для контрольных запросов: «Кто такой Вальдо Меро?» →
`knowledge_base/Вальдо Меро.md` (0,861), «Кто такой Тёмный Цезо?» →
`knowledge_base/Тёмный Цезо.md` (0,876), «Где находится резиденция
Элло Дери Паро?» → `knowledge_base/Элло Дери Паро.md` (0,830).

Подробнее: [docs/task3.md](docs/task3.md) и
[index/README.md](index/README.md).

## Задание 4. Реализация RAG-бота

Бот реализован отдельным Telegram-сервисом
[`apps/bot`](apps/bot/README.md) на **aiogram 3**. Он ходит в RAG-ядро
[`apps/rag`](apps/rag/README.md) по HTTP, поэтому retrieval и промптинг
не зависят от Telegram.

- Команды: `/start`, `/help`, `/ask`, `/id`; обычный текст тоже вопрос.
- Показ `typing…`, источники под ответом, разбиение длинных сообщений,
  rate limit и whitelist чатов.
- RAG: E5-small + Qdrant, гибридный поиск dense + BM25, few-shot и
  Chain-of-Thought.
- Для мусорных вопросов лексический фильтр не находит совпадений, LLM не
  вызывается и бот отвечает **«Я не знаю»**.
- LLM: по умолчанию внутренний HTTP-сервер OpenCode и модель
  `deepseek-v4.1-flash` (`LLM_PROVIDER=opencode`); также поддержаны
  `stub`, OpenAI, локальный OpenAI-совместимый сервер и YandexGPT.

Результаты прогона (5 успешных диалогов, 2 отказа «Я не знаю», сырой лог и
проверка Telegram) — в [docs/task4_results.md](docs/task4_results.md).
Описание реализации — в [docs/task4.md](docs/task4.md). Запуск:

```bash
cp .env.example .env
# TELEGRAM_BOT_TOKEN=...
docker compose up -d --build
```

Подробнее: [apps/bot/README.md](apps/bot/README.md),
[docs/task4.md](docs/task4.md) и
[docs/task4_results.md](docs/task4_results.md).

## Задание 5. Запуск и демонстрация работы бота

_Заполняется после выполнения задания._
