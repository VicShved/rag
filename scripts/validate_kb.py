#!/usr/bin/env python3
"""Проверка обезличенной базы знаний.

Проверяет, что в ``knowledge_base`` достаточно документов, нет дублей,
английских вставок, явных терминов Star Wars и повреждённых слов.

Запуск:
    python scripts/validate_kb.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

MIN_DOCS = 30
MIN_DOCS_WITH_TEXT = 30
MIN_WORDS = 100
MIN_TERMS = 100

ROMAN_RE = re.compile(r"^[IVXLCDM]{1,8}$")
LATIN_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9'’\-]*")
WORD_RE = re.compile(r"\w+", re.UNICODE)

ALLOWED_LATIN = {
    "id", "mm", "cm", "km", "kg", "mg", "ml", "min", "max",
}

# Явные термины, по которым база узнаётся как Star Wars.
BLACKLIST = [
    # английские имена и понятия
    "star wars", "jedi", "sith", "darth", "vader", "skywalker", "anakin",
    "luke", "leia", "han solo", "yoda", "palpatine", "sidious", "maul",
    "dooku", "obi-wan", "kenobi", "ahsoka", "tano", "chewbacca", "boba",
    "fett", "jango", "grievous", "mace windu", "ackbar", "lando",
    "calrissian", "tarkin", "wilhuff", "poe dameron", "rey", "kylo ren",
    "finn", "bb-8", "r2-d2", "c-3po", "death star", "millennium falcon",
    "tatooine", "coruscant", "naboo", "endor", "hoth", "dagobah",
    "mustafar", "geonosis", "kamino", "alderaan", "yavin", "bespin",
    "jakku", "exegol", "mandalorian", "grogu", "clone wars",
    "galactic empire", "galactic republic", "rebel alliance",
    "new republic", "first order", "resistance", "lightsaber", "blaster",
    "droid", "clone", "wookiee", "ewok", "padawan", "holocron",
    "hyperspace", "stormtrooper",
    # русские имена и понятия
    "звёздные войны", "джедай", "ситх", "дарт", "вейдер", "скайуокер",
    "энакин", "лея", "хан соло", "йода", "палпатин", "сидиус",
    "дуку", "оби-ван", "кеноби", "асока", "тано", "чубака",
    "чубакка", "боба фетт", "джанго", "гривус", "мейс винду", "акбар",
    "лэндо", "калриссиан", "таркин", "уилхафф", "по дэмерон",
    "кайло рен", "звезда смерти", "тысячелетний сокол",
    "татуин", "корусант", "набу", "эндор", "хот", "дагоба", "мустафар",
    "джеонозис", "камино", "альдераан", "явин", "беспин", "джакку",
    "экзегол", "мандалорец", "грогу", "война клонов",
    "галактическая империя", "галактическая республика",
    "альянс повстанцев", "новая республика", "первый орден",
    "световой меч", "бластер", "дроид", "клон", "вуки", "эвок",
    "падаван", "голокрон", "гиперпространство", "штурмовик",
]

# Термины, которые чаще встречаются в нижнем регистре, но всё равно
# узнаются как часть вселенной.
BLACKLIST_LOWER = {
    "джедай", "ситх", "дроид", "клон", "вуки", "эвок", "падаван",
    "голокрон", "гиперпространство", "штурмовик", "бластер",
}

# Короткие имена, совпадающие с обычными словами: проверяем только
# заглавное написание, иначе будут ложные срабатывания на «люк», «мол».
CASE_SENSITIVE_BLACKLIST = ["Люк", "Мол", "Рей", "Финн", "Бен"]

CORRUPTION_FRAGMENTS = [
    "алексеевказ", "алексеевчитыв", "алексеевпраш", "алексеевтав",
    "поляковвор", "поляковяг", "поляковяза", "корннитэтв",
    "зэрнвянд", "просмирнов", "лебедевмпир", "романовбот",
    "соловьёвзан", "соловьёвлен", "яковлевов", "волковрыв",
    "соколовющ", "полякове", "досоколов", "переполяков",
]

# Слова, которые должны сохраниться, если замена не задела обычную лексику.
COMMON_WORDS = [
    "показать", "показывать", "действие", "действия", "сознание",
    "превратилась", "казалось", "проник", "разгром",
]


def load_docs(path: Path) -> list[tuple[Path, str]]:
    return [
        (file, file.read_text(encoding="utf-8"))
        for file in sorted(path.glob("*.md"))
        if file.name != "README.md"
    ]


def count_words(text: str) -> int:
    return len(WORD_RE.findall(text))


def find_blacklist(text: str) -> Counter:
    lower = text.lower()
    hits: Counter = Counter()
    for term in BLACKLIST:
        pattern = re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.IGNORECASE)
        count = len(pattern.findall(lower))
        if count:
            hits[term] += count
    for term in BLACKLIST_LOWER:
        pattern = re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.IGNORECASE)
        count = len(pattern.findall(lower))
        if count:
            hits[term] += count
    for term in CASE_SENSITIVE_BLACKLIST:
        pattern = re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)")
        count = len(pattern.findall(text))
        if count:
            hits[term] += count
    return hits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb", default="knowledge_base")
    parser.add_argument("--mapping", default="knowledge_base/terms_map.json")
    args = parser.parse_args()

    kb_dir = Path(args.kb)
    docs = load_docs(kb_dir)
    errors: list[str] = []
    warnings: list[str] = []

    if len(docs) < MIN_DOCS:
        errors.append(f"документов {len(docs)}, нужно минимум {MIN_DOCS}")

    hashes: dict[str, str] = {}
    text_docs = 0
    latin_files: list[tuple[str, list[str]]] = []
    blacklist_files: list[tuple[str, dict[str, int]]] = []
    corruption_files: list[tuple[str, list[str]]] = []
    h1_errors: list[str] = []

    for file, text in docs:
        if not text.startswith("# "):
            h1_errors.append(file.name)
        if count_words(text) >= MIN_WORDS:
            text_docs += 1
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in hashes:
            errors.append(f"дубль: {file.name} и {hashes[digest]}")
        hashes[digest] = file.name

        latin = [
            token for token in LATIN_TOKEN_RE.findall(text)
            if not ROMAN_RE.fullmatch(token) and token.lower() not in ALLOWED_LATIN
        ]
        if latin:
            latin_files.append((file.name, sorted(set(latin))))

        hits = find_blacklist(text)
        if hits:
            blacklist_files.append((file.name, dict(hits)))

        corrupt = sorted({
            word for word in WORD_RE.findall(text)
            if any(fragment in word.lower() for fragment in CORRUPTION_FRAGMENTS)
        })
        if corrupt:
            corruption_files.append((file.name, corrupt))

    if h1_errors:
        errors.append(f"нет H1 в {len(h1_errors)} файлах: {', '.join(h1_errors[:5])}")
    if text_docs < MIN_DOCS_WITH_TEXT:
        errors.append(f"документов с {MIN_WORDS}+ словами: {text_docs}, нужно {MIN_DOCS_WITH_TEXT}")
    if latin_files:
        errors.append(f"латинские вставки в {len(latin_files)} файлах")
    if blacklist_files:
        errors.append(f"термины Star Wars в {len(blacklist_files)} файлах")
    if corruption_files:
        errors.append(f"повреждённые слова в {len(corruption_files)} файлах")

    mapping_path = Path(args.mapping)
    if not mapping_path.exists():
        errors.append(f"нет файла словаря: {mapping_path}")
        mapping: dict[str, str] = {}
    else:
        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        if len(mapping) < MIN_TERMS:
            errors.append(f"в словаре {len(mapping)} соответствий, нужно минимум {MIN_TERMS}")
        if any(not key.strip() or not value.strip() for key, value in mapping.items()):
            errors.append("в словаре есть пустые ключи или значения")

    source_count = len(list(Path("contents/source").glob("*.md"))) if Path("contents/source").exists() else None
    if source_count is not None and source_count != len(docs):
        warnings.append(f"исходных статей {source_count}, документов {len(docs)}")

    # Мягкая проверка: не vanished ли обычная лексика.
    joined = "\n".join(text for _, text in docs).lower()
    missing_common = [word for word in COMMON_WORDS if word not in joined]
    if missing_common:
        warnings.append(f"не найдены обычные слова: {', '.join(missing_common)}")

    print("Проверка knowledge_base")
    print(f"  документов: {len(docs)}")
    print(f"  документов >= {MIN_WORDS} слов: {text_docs}")
    print(f"  уникальных по содержимому: {len(hashes)}")
    print(f"  соответствий в terms_map: {len(mapping)}")
    if latin_files:
        print(f"  латинские вставки: {len(latin_files)} файлов")
        for name, tokens in latin_files[:10]:
            print(f"    - {name}: {', '.join(tokens[:12])}")
    if blacklist_files:
        print(f"  термины Star Wars: {len(blacklist_files)} файлов")
        for name, hits in blacklist_files[:10]:
            print(f"    - {name}: {hits}")
    if corruption_files:
        print(f"  повреждённые слова: {len(corruption_files)} файлов")
        for name, words in corruption_files[:10]:
            print(f"    - {name}: {', '.join(words[:8])}")
    if h1_errors:
        print(f"  ошибки H1: {len(h1_errors)}")
    if warnings:
        print("  предупреждения:")
        for warning in warnings:
            print(f"    - {warning}")

    if errors:
        print("\nИТОГ: FAIL")
        for error in errors:
            print(f"  ! {error}")
        return 1
    print("\nИТОГ: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
