#!/usr/bin/env python3
"""Загрузка и очистка статей русской «Вукипедии» (starwars.fandom.com/ru).

Скрипт последовательно обходит заданные категории, берёт статьи в порядке
выдачи API, пропускает заготовки и дубли «/Канон», очищает HTML до Markdown
и складывает результат в contents/source.

Запуск:
    python3 scripts/fetch_articles.py [--out contents/source]

Требования: requests, beautifulsoup4, lxml и бинарник pandoc в PATH
(либо рядом с интерпретатором).
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

try:
    import requests
    from bs4 import BeautifulSoup
except ImportError as exc:  # pragma: no cover - подсказка при запуске не тем Python
    sys.exit(
        "Не найдены зависимости ({}).\n"
        "Установите их: pip install -r scripts/requirements.txt\n"
        "или запустите скрипт интерпретатором, где они уже есть.".format(exc)
    )

API = "https://starwars.fandom.com/ru/api.php"
SITE = "https://starwars.fandom.com/ru/wiki/"
USER_AGENT = "rag-dataset-bot/1.0 (educational RAG corpus; contact: local)"
REQUEST_DELAY = 0.7  # секунд между запросами к API
MAX_RETRIES = 3

# (название для отчёта, категория вики, сколько статей взять)
CATEGORIES: list[tuple[str, str, int]] = [
    ("Персонажи", "Персонажи по алфавиту", 31),
    ("Конфликты", "Конфликты", 5),
    ("Планеты", "Планеты по алфавиту", 5),
    ("Транспорт", "Транспортные средства", 5),
    ("Государства", "Государства", 5),
    ("Расы", "Расы (А)", 4),
    ("Дроиды", "Дроиды", 4),
]

# Статьи, которые берутся раньше остальных в своей категории.
# «Дарт Вейдер» на этой вики — редирект на «Энакин Скайуокер».
PRIORITY_TITLES: dict[str, list[str]] = {
    "Персонажи": [
        "Энакин Скайуокер",
        "Люк Скайуокер",
        "Лея Органа-Соло",
        "Хан Соло",
        "Йода",
        "Оби-Ван Кеноби",
        "Палпатин",
        "Дарт Мол",
        "Квай-Гон Джинн",
        "Мейс Винду",
        "Падме Амидала",
        "Чубакка",
        "Боба Фетт",
        "Джабба Десилиджик Тиуре",
        "Лэндо Калриссиан",
        "C-3PO",
        "R2-D2",
        "Асока Тано",
        "Дуку",
        "Реван",
        "Дарт Бэйн",
        "Дарт Нихилус",
        "Мон Мотма",
        "По Дэмерон",
        "Рей Скайуокер",
        "Финн",
        "Маз Каната",
        "Бен Соло",
        "Уилхафф Таркин",
        "Джиал Акбар",
        "Гривус",
    ],
}

# Понятные имена файлов для статей с другим названием.
FILENAME_ALIASES = {
    "Энакин Скайуокер": "Энакин Скайуокер (Дарт Вейдер)",
    "Палпатин": "Палпатин (Дарт Сидиус)",
    "Бен Соло": "Бен Соло (Кайло Рен)",
    "Джабба Десилиджик Тиуре": "Джабба Хатт",
    "Дуку": "Дуку (граф Дуку)",
}

# Классы/идентификаторы служебных элементов, которые не нужны в статье.
REMOVE_SELECTORS = [
    ".portable-infobox",
    ".navbox",
    ".BlockSpoiler2",
    ".messagebox",
    "#tabs_canon-legends",
    ".tabs",
    "sup",
    "ol.references",
    ".mw-references-wrap",
    ".references",
    ".reflist",
    ".mw-editsection",
    ".noprint",
    ".mw-empty-elt",
    "figure",
    ".thumb",
    ".gallery",
    ".toc",
    "#toc",
    "#p-lang",
    ".portlet",
    "style",
    "script",
]

# Разделы, которые целиком выбрасываются (служебные, без содержания статьи).
DROP_SECTIONS = {
    "примечания",
    "примечания и сноски",
    "сноски",
    "источники",
    "ссылки",
    "внешние ссылки",
    "навигация",
    "галерея",
    "на других языках",
    "см. также",
}

STUB_RE = re.compile(r"\{\{\s*(Expand|Stub|Заготовка|Расширить|Дополнить)", re.IGNORECASE)
REDIRECT_RE = re.compile(r"^\s*#\s*REDIRECT", re.IGNORECASE)
CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
LATIN_RE = re.compile(r"[A-Za-z]")
HAS_CYRILLIC_TITLE_RE = re.compile(r"^[А-ЯЁа-яё]")

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})


@dataclass
class Article:
    category: str
    title: str
    markdown: str

    @property
    def words(self) -> int:
        return len(re.findall(r"\w+", self.markdown))


def api_get(params: dict) -> dict:
    """GET к MediaWiki API с ретраями и вежливой паузой."""
    params = {**params, "format": "json", "formatversion": 2}
    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = session.get(API, params=params, timeout=40)
            response.raise_for_status()
            time.sleep(REQUEST_DELAY)
            return response.json()
        except Exception as exc:  # noqa: BLE001 - нужен общий ретрай на сеть/JSON
            last_error = exc
            if attempt < MAX_RETRIES:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"API недоступен после {MAX_RETRIES} попыток: {last_error}")


def category_titles(category: str) -> list[str]:
    """Все страницы (ns=0) категории в порядке сортировки вики."""
    titles: list[str] = []
    cont: str | None = None
    while True:
        params = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": f"Категория:{category}",
            "cmlimit": 500,
            "cmnamespace": 0,
        }
        if cont:
            params["cmcontinue"] = cont
        data = api_get(params)
        titles.extend(item["title"] for item in data.get("query", {}).get("categorymembers", []))
        cont = data.get("continue", {}).get("cmcontinue")
        if not cont:
            return titles


def fetch_page(title: str) -> tuple[str, str]:
    """Возвращает (html, wikitext) страницы."""
    data = api_get(
        {
            "action": "parse",
            "page": title,
            "prop": "text|wikitext",
            "disableeditsection": 1,
            "disabletoc": 1,
        }
    )
    if "error" in data:
        raise RuntimeError(data["error"].get("info", "неизвестная ошибка API"))
    parsed = data["parse"]
    return parsed.get("text", ""), parsed.get("wikitext", "")


def normalize_heading(text: str) -> str:
    text = text.replace("\u00a0", " ").strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text.rstrip(":")


def drop_service_sections(soup: BeautifulSoup) -> None:
    """Удаляет служебные разделы вместе с их содержимым."""
    for wrapper in soup.select("div.mw-heading"):
        wrapper.unwrap()

    headings = soup.find_all(["h2", "h3", "h4"])
    for heading in headings:
        if heading.parent is None:
            continue
        heading_name = normalize_heading(heading.get_text(" ", strip=True))
        # Разделы «Появления», «Неканонические появления» и т. п. — только шум.
        if heading_name not in DROP_SECTIONS and "появлен" not in heading_name:
            continue

        level = int(heading.name[1])
        to_remove = []
        node = heading
        while node is not None:
            to_remove.append(node)
            sibling = node.find_next_sibling()
            if (
                sibling is not None
                and re.fullmatch(r"h[1-6]", sibling.name or "")
                and int(sibling.name[1]) <= level
            ):
                break
            node = sibling
        for item in to_remove:
            item.decompose()


def clean_html(html: str) -> str:
    """Убирает вики-хром и возвращает простой HTML для pandoc."""
    html = re.sub(r"<!--.*?-->", "", html, flags=re.DOTALL)
    soup = BeautifulSoup(html, "lxml")

    for selector in REMOVE_SELECTORS:
        for element in soup.select(selector):
            element.decompose()

    drop_service_sections(soup)

    # Ссылки оставляем текстом, картинки не нужны.
    for link in soup.find_all("a"):
        link.unwrap()
    for image in soup.find_all("img"):
        image.decompose()

    # Таблицы-вёрстки (колонки со списками, colspan) pandoc не умеет
    # переводить в GFM — разворачиваем их в обычный текст.
    for cell in soup.find_all(["td", "th"]):
        cell.insert_after("\n")
    for cell in soup.find_all(["td", "th"]):
        cell.unwrap()
    for tag in soup.find_all(["tr", "thead", "tbody", "tfoot", "colgroup", "caption"]):
        tag.unwrap()
    for col in soup.find_all("col"):
        col.decompose()
    for table in soup.find_all("table"):
        table.unwrap()

    # div/span и теги без аналога в GFM ломают конвертацию — разворачиваем.
    for tag in soup.find_all(["div", "span", "small", "big", "center", "abbr", "tt", "font"]):
        tag.unwrap()

    # Пустые блоки после чистки.
    for tag in soup.find_all(["p", "ul", "ol", "table", "section"]):
        if not tag.get_text(strip=True) and not tag.find(["img", "hr"]):
            tag.decompose()

    # Снимаем все атрибуты, чтобы pandoc не оставлял сырой HTML.
    for tag in soup.find_all(True):
        tag.attrs = {}

    body = soup.body or soup
    return body.decode_contents()


def html_to_markdown(html: str) -> str:
    pandoc = shutil.which("pandoc")
    if pandoc is None:
        candidate = Path(sys.executable).with_name("pandoc")
        if candidate.exists():
            pandoc = str(candidate)
    if pandoc is None:
        raise RuntimeError("pandoc не найден в PATH")

    result = subprocess.run(
        [pandoc, "-f", "html", "-t", "gfm", "--wrap=none"],
        input=html,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"pandoc завершился с ошибкой: {result.stderr.strip()}")

    markdown = html_lib.unescape(result.stdout).replace("\xa0", " ")
    # Pandoc разделяет соседние списки пустыми HTML-комментариями.
    markdown = re.sub(r"\n*<!--\s*-->\n*", "\n\n", markdown)
    markdown = re.sub(r"[ \t]+\n", "\n", markdown)
    markdown = re.sub(r"^([-*+])\s{4,}", r"\1   ", markdown, flags=re.MULTILINE)
    markdown = re.sub(r"\n{3,}", "\n\n", markdown)
    # Одиночные маркеры списков и пустые пункты.
    markdown = re.sub(r"^\s*[-*+]\s*$\n?", "", markdown, flags=re.MULTILINE)
    return markdown.strip()


def is_russian(text: str) -> bool:
    cyrillic = len(CYRILLIC_RE.findall(text))
    latin = len(LATIN_RE.findall(text))
    if cyrillic < 30:
        return False
    return cyrillic / max(1, cyrillic + latin) >= 0.5


def is_stub(wikitext: str) -> bool:
    return bool(STUB_RE.search(wikitext)) or "Категория:Заготовки" in wikitext


def should_skip_title(title: str) -> bool:
    if "/Канон" in title or title.endswith("/Легенды"):
        return True
    if title.startswith("Список "):
        return True
    return False


def slugify(title: str) -> str:
    slug = title.replace("/", "-")
    slug = re.sub(r'[<>:"\\|?*]', "-", slug)
    slug = re.sub(r"\s+", " ", slug).strip().strip(".")
    return slug


def build_article(category: str, title: str) -> Article | None:
    html, wikitext = fetch_page(title)
    if REDIRECT_RE.match(wikitext):
        return None

    body = html_to_markdown(clean_html(html))
    if not is_russian(body):
        return None

    words = len(re.findall(r"\w+", body))
    # Метаданные вики иногда помечают «заготовкой» и большие неполные статьи,
    # поэтому отбрасываем только действительно короткие.
    if words < 20:
        return None
    if is_stub(wikitext) and words < 120:
        return None

    markdown = f"# {title}\n\n{body}\n"
    return Article(category=category, title=title, markdown=markdown)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default="contents/source",
        help="каталог для готовых .md (по умолчанию contents/source)",
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    articles: list[Article] = []
    skipped: list[tuple[str, str, str]] = []

    for label, category, quota in CATEGORIES:
        print(f"[{label}] категория «{category}», нужно {quota}")
        taken = 0
        candidates = list(dict.fromkeys(PRIORITY_TITLES.get(label, []) + category_titles(category)))
        for title in candidates:
            if taken >= quota:
                break
            if title not in PRIORITY_TITLES.get(label, []) and should_skip_title(title):
                continue
            try:
                article = build_article(label, title)
            except Exception as exc:  # noqa: BLE001 - одна битая статья не должна ронять всё
                skipped.append((label, title, f"ошибка: {exc}"))
                continue
            if article is None:
                skipped.append((label, title, "заготовка/редирект/не русский текст"))
                continue
            articles.append(article)
            taken += 1
            print(f"  + {title}")
        if taken < quota:
            print(f"  ! удалось взять только {taken} из {quota}")

    for article in articles:
        filename = FILENAME_ALIASES.get(article.title, article.title)
        path = out_dir / f"{slugify(filename)}.md"
        path.write_text(article.markdown, encoding="utf-8")

    print("\nИтог:")
    print(f"  статей: {len(articles)}")
    print(f"  каталог: {out_dir.resolve()}")
    if skipped:
        print(f"  пропущено: {len(skipped)}")
        for label, title, reason in skipped[:20]:
            print(f"    - [{label}] {title}: {reason}")

    for article in articles:
        print(f"  {article.category:12} | {article.words:5} слов | {article.title}")

    expected = sum(quota for _, _, quota in CATEGORIES)
    return 0 if len(articles) == expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
