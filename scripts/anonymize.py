#!/usr/bin/env python3
"""Обезличивание корпуса: замена ключевых терминов на вымышленные.

Скрипт читает ``contents/source``, убирает английские вставки и служебные
разделы, заменяет имена персонажей, планеты, расы, оружие и ключевые
понятия на вымышленные аналоги и складывает результат в ``knowledge_base``.

Принципы:
- заменяются только целые слова и фразы, а не подстроки внутри слов;
- имена персонажей и миров — несклоняемые вымышленные имена, поэтому
  падежи и род не ломаются;
- понятия заменяются обычными русскими существительными/прилагательными
  с сохранением грамматической формы;
- английские названия удаляются, чтобы модель не могла узнать вселенную
  по оригинальным именам.

Запуск:
    python scripts/anonymize.py

Требования: pymorphy3, pymorphy3-dicts-ru.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pymorphy3

MORPH = pymorphy3.MorphAnalyzer()

CYR_TOKEN_RE = re.compile(r"[А-ЯЁа-яё]+(?:['’\-][А-ЯЁа-яё]+)*")
LAT_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9'’\-]*")
ROMAN_RE = re.compile(r"^[IVXLCDM]{1,8}$")

PROPER_TAGS = {"Name", "Surn", "Geox", "Orgn", "Trad"}
CASE_GRAMMEMES = {
    "sing", "plur", "nomn", "gent", "datv", "accs", "ablt", "loct", "voct",
    "masc", "femn", "neut", "anim", "inan",
}


def normalize_grammemes(grammemes: set[str]) -> set[str]:
    """Убирает признаки, которые pymorphy не принимает для данной формы."""
    result = set(grammemes)
    result.discard("anim")
    result.discard("inan")
    if "plur" in result:
        result.discard("masc")
        result.discard("femn")
        result.discard("neut")
    return result

# Латинские обозначения, которые не несут информации о вселенной.
ALLOWED_LATIN = {
    "id", "mm", "cm", "km", "kg", "mg", "ml", "min", "max",
}

# Служебные разделы, которые не нужны в базе знаний.
SKIP_SECTIONS = {
    "за кулисами", "за кадром", "реальный мир", "создание", "появления",
    "озвучивание", "озвучивание и дубляж", "дубляж", "в ролях",
    "список актёров", "список актеров", "актёры озвучивания",
    "актеры озвучивания", "смотри также", "смотрите также",
    "интересные факты", "ссылки на внешние источники", "внешние ссылки",
    "примечания", "сноски", "источники", "галерея", "навигация",
    "на других языках", "пародии", "удалённые сцены", "удаленные сцены",
    "альтернативные истории", "прочее",
}

SECTION_PREFIXES = (
    "озвучиван", "дубляж", "дублирован", "список актёр", "список актер",
    "актёры озвучивания", "актеры озвучивания", "в ролях",
    "смотри также", "смотрите также", "интересные факты", "ссылки на внешние",
    "внешние ссылки", "примечания", "сноски", "источники", "галерея",
    "навигация", "на других языках", "пародии", "удалённые сцены",
    "удаленные сцены", "альтернативные истории", "прочее", "за кадром",
    "реальный мир",
)

STOPWORDS = {
    "он", "она", "оно", "они", "это", "этот", "эта", "эти", "тот", "та", "те",
    "но", "и", "а", "или", "либо", "как", "что", "чем", "тем", "чтобы", "если",
    "когда", "пока", "после", "до", "во", "по", "на", "за", "из", "от", "для",
    "при", "про", "над", "под", "без", "через", "между", "вместе", "кроме",
    "благодаря", "несмотря", "хотя", "однако", "вскоре", "затем", "позже",
    "тогда", "там", "тут", "здесь", "так", "также", "только", "уже", "ещё",
    "даже", "именно", "почти", "более", "менее", "очень", "сейчас", "сегодня",
    "ранее", "позднее", "впервые", "наконец", "впрочем", "итак", "поэтому",
    "потому", "все", "весь", "вся", "всё", "свой", "свои", "своя", "сам",
    "сама", "сами", "один", "одна", "одно", "два", "две", "три", "многие",
    "некоторые", "другой", "другие", "новый", "новая", "новое", "новые",
    "первый", "первая", "первое", "второй", "третья", "его", "её", "их",
    "кто", "где", "куда", "откуда", "почему", "зачем", "сколько", "какой",
    "такой", "такая", "такие", "этого", "этому", "этим", "этом",
}

# Персонажи, которых нужно узнать даже в составных именах и в нижнем регистре.
CURATED_FIRST = {
    "энакин": "m", "люк": "m", "лея": "f", "хан": "m", "оби-ван": "m",
    "дарт": "m", "квай-гон": "m", "мейс": "m", "падме": "f", "боба": "m",
    "джабба": "m", "лэндо": "m", "асока": "f", "мон": "f", "рей": "f",
    "маз": "f", "бен": "m", "уилхафф": "m", "джиал": "m", "кайло": "m",
    "шми": "f", "пло": "m", "финн": "m", "по": "m", "грогу": "m",
    "дин": "m", "снитс": "f", "шпилька": "f", "скайгай": "m",
    "мара": "f", "тарен": "f",
}
CURATED_LAST = {
    "скайуокер": "m", "соло": "m", "органа": "f", "органа-соло": "f", "кеноби": "m",
    "винду": "m", "амидала": "m", "джинн": "m", "тиуре": "m",
    "калриссиан": "m", "тано": "m", "бэйн": "m", "нихилус": "m",
    "мотма": "f", "дэмерон": "m", "каната": "m", "таркин": "m", "акбар": "m",
    "фетт": "m", "сидиус": "m", "рен": "m", "мол": "m", "гривус": "m",
    "дуку": "m", "реван": "m", "йода": "m", "палпатин": "m",
    "чубакка": "m", "чубака": "m", "вейдер": "m", "сурик": "m",
    "кота": "m", "кун": "m", "дон-ван": "m", "тарен": "f",
}

# Понятия: (исходная лемма, замена, часть речи).
# Замены — обычные русские слова, чтобы сохранить склонение и читаемость.
CONCEPTS: list[tuple[str, str, str]] = [
    ("сила", "энергия", "NOUN"),
    ("джедай", "адепт", "NOUN"),
    ("ситх", "отступник", "NOUN"),
    ("дроид", "автоматон", "NOUN"),
    ("клон", "репликант", "NOUN"),
    ("эвок", "лесняк", "NOUN"),
    ("мандалорец", "наёмник", "NOUN"),
    ("падаван", "ученик", "NOUN"),
    ("голокрон", "архив", "NOUN"),
    ("гиперпространство", "надпространство", "NOUN"),
    ("бластер", "излучатель", "NOUN"),
    ("спидер", "глайдер", "NOUN"),
    ("меч", "клинок", "NOUN"),
    ("республика", "федерация", "NOUN"),
    ("империя", "держава", "NOUN"),
    ("альянс", "союз", "NOUN"),
    ("сопротивление", "движение", "NOUN"),
    ("орден", "клан", "NOUN"),
    ("сенат", "совет", "NOUN"),
    ("сенатор", "представитель", "NOUN"),
    ("штурмовик", "легионер", "NOUN"),
    ("император", "владыка", "NOUN"),
    ("канцлер", "премьер", "NOUN"),
    ("джеонозиец", "карстанец", "NOUN"),
    ("таскен", "кочевник", "NOUN"),
    ("повстанец", "мятежник", "NOUN"),
    ("крестокрыл", "истребитель", "NOUN"),
    ("звездолёт", "корабль", "NOUN"),
    ("разрушитель", "линкор", "NOUN"),
    ("андроид", "киборг", "NOUN"),
    ("республиканец", "федерал", "NOUN"),
    ("республиканка", "федералка", "NOUN"),
    ("республиканский", "федеральный", "ADJF"),
    ("имперский", "державный", "ADJF"),
    ("джедайский", "адептский", "ADJF"),
    ("ситхский", "отступнический", "ADJF"),
    ("мандалорский", "наёмнический", "ADJF"),
    ("корусантский", "столичный", "ADJF"),
    ("повстанческий", "мятежный", "ADJF"),
    ("джеонозийский", "карстанский", "ADJF"),
    ("таскенский", "кочевнический", "ADJF"),
    ("имперец", "державник", "NOUN"),
    ("сепаратист", "раскольник", "NOUN"),
    ("сепаратистка", "раскольница", "NOUN"),
    ("сепаратистский", "раскольнический", "ADJF"),
    ("колония", "провинция", "NOUN"),
    ("правило", "учение", "NOUN"),
    ("хатт", "слизень", "NOUN"),
    ("мандалорка", "наёмница", "NOUN"),
    ("реваншист", "мститель", "NOUN"),
    ("реваншистка", "мстительница", "NOUN"),
    ("реваншистский", "мстительный", "ADJF"),
    ("реваншизм", "мстительство", "NOUN"),
    ("амаксинский", "межзвёздный", "ADJF"),
    ("дагский", "пустынный", "ADJF"),
    ("галактический", "межзвёздный", "ADJF"),
    ("хаттский", "слизневый", "ADJF"),
    ("андоанский", "колониальный", "ADJF"),
    ("империал", "державный", "NOUN"),
    ("сокол", "морн", "NOUN"),
    ("конфедерация", "коалиция", "NOUN"),
    ("внешний", "дальний", "ADJF"),
    ("неизведанный", "неизученный", "ADJF"),
    ("облачный", "туманный", "ADJF"),
    ("центральный", "срединный", "ADJF"),
    ("средний", "срединный", "ADJF"),
    ("внутренний", "ближний", "ADJF"),
    ("вуки", "лорно", "INDECL"),
]

# Титул «дарт» заменяется прилагательным «тёмный».
TITLE_CONCEPTS = [("дарт", "тёмный")]

# Явные формы для рас и народов, которые часто стоят в косвенных падежах.
EXTRA_FORMS = {
    # юужань-вонги
    "юужань-вонг": "пришелец",
    "юужань-вонга": "пришельца",
    "юужань-вонгу": "пришельцу",
    "юужань-вонгом": "пришельцем",
    "юужань-вонге": "пришельце",
    "юужань-вонги": "пришельцы",
    "юужань-вонгов": "пришельцев",
    "юужань-вонгам": "пришельцам",
    "юужань-вонгами": "пришельцами",
    "юужань-вонгах": "пришельцах",
    "юужань-вонгский": "пришлый",
    "юужань-вонгская": "пришлая",
    "юужань-вонгской": "пришлой",
    "юужань-вонгскую": "пришлую",
    "юужань-вонгские": "пришлые",
    "юужань-вонгских": "пришлых",
    "юужань-вонгским": "пришлым",
    "юужань-вонгскими": "пришлыми",
    "юужань-вонгскому": "пришлому",
    "юужань-вонгского": "пришлого",
    "юужань’тар": "Пришлый Тар",
    "юужань'тар": "Пришлый Тар",
    "юужань’тару": "Пришлому Тару",
    "юужань'тару": "Пришлому Тару",
    # ситх'ари
    "ситх'ари": "избранник",
    "ситх’ари": "избранник",
    "ситх'ари.": "избранник.",
    "ситх’ари.": "избранник.",
    "ситхо": "отступнически",
    # иктотчи
    "иктотчи": "тикто",
    "иктотчей": "тикто",
    # мон-каламари (собирательно)
    "мон-каламари": "мореходы",
    "мон-каламари.": "мореходы.",
    # трандошане
    "трандошанин": "охотник",
    "трандошанина": "охотника",
    "трандошанину": "охотнику",
    "трандошанином": "охотником",
    "трандошанине": "охотнике",
    "трандошане": "охотники",
    "трандошан": "охотников",
    "трандошана": "охотника",
    "трандошаном": "охотником",
    "трандошану": "охотнику",
    "трандошанам": "охотникам",
    "трандошанами": "охотниками",
    "трандошанах": "охотниках",
    "трандошанский": "охотничий",
    "трандошанская": "охотничья",
    "трандошанской": "охотничьей",
    "трандошанскому": "охотничьему",
    "трандошанским": "охотничьим",
    "трандошанском": "охотничьем",
    "трандошанские": "охотничьи",
    "трандошанских": "охотничьих",
    "трандошанскими": "охотничьими",
    # тви'леки
    "тви'лек": "хвостач",
    "тви'лека": "хвостача",
    "тви'леку": "хвостачу",
    "тви'леком": "хвостачом",
    "тви'леке": "хвостаче",
    "тви'леки": "хвостачи",
    "тви'леков": "хвостачей",
    "тви’лек": "хвостач",
    "тви’лека": "хвостача",
    "тви’леку": "хвостачу",
    "тви’леком": "хвостачом",
    "тви’леке": "хвостаче",
    "тви’леки": "хвостачи",
    "тви’леков": "хвостачей",
    "тви'лекам": "хвостачам",
    "тви'леками": "хвостачами",
    "тви'леках": "хвостачах",
    "тви'лекка": "хвостачка",
    "тви'лекки": "хвостачки",
    "тви'лекку": "хвостачку",
    "тви'леккой": "хвостачкой",
    "тви'лекке": "хвостачке",
    "тви'лекк": "хвостачек",
    "тви'лекой": "хвостачкой",
    "тви'лекский": "хвостачий",
    "тви'лекская": "хвостачья",
    "тви'лекской": "хвостачьей",
    "тви'лекского": "хвостачьего",
    "тви'лекскому": "хвостачьему",
    "тви'лекским": "хвостачьим",
    "тви'лекском": "хвостачьем",
    "тви'лекские": "хвостачьи",
    "тви'лекских": "хвостачьих",
    "тви'лекскими": "хвостачьими",
    "тви’лекой": "хвостачкой",
    "тви’лекский": "хвостачий",
    "тви’лекская": "хвостачья",
    "тви’лекской": "хвостачьей",
    "тви’лекские": "хвостачьи",
    "тви’лекских": "хвостачьих",
    "тви’лекскими": "хвостачьими",
    # джавы
    "джава": "пустынник",
    "джавы": "пустынники",
    "джаве": "пустыннику",
    "джаву": "пустынника",
    "джавой": "пустынником",
    "джав": "пустынников",
    "джавам": "пустынникам",
    "джавами": "пустынниками",
    "джавах": "пустынниках",
    "джавский": "пустынный",
    "джавская": "пустынная",
    "джавской": "пустынной",
    "джавские": "пустынные",
    "джавских": "пустынных",
    "джавскими": "пустынными",
    # забраки
    "забрак": "клыкач",
    "забрака": "клыкача",
    "забраку": "клыкачу",
    "забраком": "клыкачом",
    "забраке": "клыкаче",
    "забраки": "клыкачи",
    "забраков": "клыкачей",
    "забракам": "клыкачам",
    "забраками": "клыкачами",
    "забраках": "клыкачах",
    "забракский": "клыкачий",
    "забракская": "клыкачья",
    "забракской": "клыкачьей",
    "забракское": "клыкачье",
    "забракского": "клыкачьего",
    "забракскому": "клыкачьему",
    "забракским": "клыкачьим",
    "забракском": "клыкачьем",
    "забракские": "клыкачьи",
    "забракских": "клыкачьих",
    "забракскими": "клыкачьими",
    # тогруты
    "тогрута": "рогачка",
    "тогруты": "рогачки",
    "тогруте": "рогачке",
    "тогруту": "рогачку",
    "тогрутой": "рогачкой",
    "тогрут": "рогачек",
    "тогрутам": "рогачкам",
    "тогрутами": "рогачками",
    "тогрутах": "рогачках",
    # амаксины
    "амаксин": "межзвёздник",
    "амаксина": "межзвёздника",
    "амаксины": "межзвёздники",
    "амаксинов": "межзвёздников",
    "амаксинам": "межзвёздникам",
    "амаксинами": "межзвёздниками",
    "амаксинах": "межзвёздниках",
    "амаксинцев": "межзвёздников",
    "амаксинцы": "межзвёздники",
    "амаксинцем": "межзвёздником",
    "амаксинцах": "межзвёздниках",
    # уменьшительное и женская форма от «хатт»
    "хаттша": "слизниха",
    "хаттши": "слизнихи",
    "хаттше": "слизнихе",
    "хаттшу": "слизниху",
    "хаттшей": "слизнихой",
    "хаттёнок": "слизнёнок",
    "хаттёнка": "слизнёнка",
    "хаттёнку": "слизнёнку",
    "хаттёнком": "слизнёнком",
    "хаттёнке": "слизнёнке",
    "хаттята": "слизнята",
    "хаттят": "слизнят",
    # Нар-Шаддаа
    "нар-шаддаа": "Нар-Тиро",
    "шаддаа": "Тиро",
    # производные от «джедай»
    "антиджедайски": "антиидептски",
    "антиджедайский": "антиидептский",
    "антиджедайская": "антиидептская",
    "антиджедайской": "антиидептской",
    "антиджедайские": "антиидептские",
    "антиджедайских": "антиидептских",
    "антиджедайским": "антиидептским",
    # производные от «республики»
    "дореспубликанский": "дофедеральный",
    "дореспубликанская": "дофедеральная",
    "дореспубликанской": "дофедеральной",
    "дореспубликанским": "дофедеральным",
    "дореспубликанском": "дофедеральном",
    "прореспубликанский": "профедеральный",
    "прореспубликанская": "профедеральная",
    "прореспубликанской": "профедеральной",
    "прореспубликанского": "профедерального",
    "прореспубликанским": "профедеральным",
    "прореспубликанском": "профедеральном",
    "старореспубликанский": "старофедеральный",
    "старореспубликанская": "старофедеральная",
    "старореспубликанской": "старофедеральной",
    "старореспубликанским": "старофедеральным",
    "старореспубликанском": "старофедеральном",
    "новореспубликанский": "новофедеральный",
    "новореспубликанская": "новофедеральная",
    "новореспубликанской": "новофедеральной",
    "новореспубликанским": "новофедеральным",
    "новореспубликанском": "новофедеральном",
}

# Фразы: (исходное прилагательное, исходное существительное, исходный хвост,
# замена прилагательного, замена существительного, замена хвоста).
PHRASE_SPECS = [
    (None, "звезда", "Смерти", None, "сфера", "Морна"),
    ("тысячелетний", "сокол", "", "странствующий", "морн", ""),
    ("торговый", "федерация", "", "корванский", "лига", ""),
    ("звёздный", "война", "", "орбитальный", "хроника", ""),
    ("световой", "меч", "", "плазменный", "клинок", ""),
    ("тёмный", "сторона", "", "теневой", "сторона", ""),
    ("чёрный", "солнце", "", "тёмный", "солнце", ""),
]

# Известные кодовые имена. Остальные латинские коды заменяются детерминированно.
CODE_NAMES = {
    "C-3PO": "А-1",
    "R2-D2": "Б-2",
    "BB-8": "В-8",
    "F-40": "Г-40",
    "GG1": "Д-1",
    "1MSE-KUP24": "Е-24",
    "4D-M1N": "Ж-1",
    "GUHL-JO387O": "З-38",
    "RTK111": "И-11",
    "5251977": "К-77",
    "2U-E6H": "Л-6",
    "4WZX-VZF43": "М-43",
    "A-wing": "Истребитель",
    "X-wing": "Истребитель",
    "Y-wing": "Бомбардировщик",
    "B-wing": "Бомбардировщик",
    "TIE": "Перехватчик",
    "AT-AT": "Шагоход",
    "AT-ST": "Шагоход",
    "AT-TE": "Шагоход",
    "LAAT": "Шаттл",
    "ARC-170": "Истребитель",
}

# Русские фразы, которые узнаются как часть исходной вселенной.
RUSSIAN_PHRASES = {
    "приказ 66": "указ 13",
    "приказа 66": "указа 13",
    "приказу 66": "указу 13",
    "приказом 66": "указом 13",
    "приказе 66": "указе 13",
    "братство тьмы": "братство мрака",
    "братства тьмы": "братства мрака",
    "братству тьмы": "братству мрака",
    "братством тьмы": "братством мрака",
    "братстве тьмы": "братстве мрака",
}

# Частые английские фразы, которые стоит перевести, а не просто удалить.
ENGLISH_PHRASES = {
    "star wars": "Орбитальные хроники",
    "great war": "Великая война",
    "new order": "Новый порядок",
    "free planets": "Свободные планеты",
    "colonies": "Провинции",
    "galactic empire": "Галактическая Держава",
    "galactic republic": "Галактическая Федерация",
    "rebel alliance": "Союз мятежников",
    "death star": "Сфера Морна",
    "millennium falcon": "Странствующий морн",
    "bounty hunter": "Охотник за головами",
    "clone wars": "Войны репликантов",
    "jedi": "адепт",
    "sith": "отступник",
    "force": "энергия",
    "darth": "Тёмный",
}

# Дополнительные миры, которых может не быть в world_terms.json.
EXTRA_WORLDS = {
    "мере", "тет", "шили", "явин", "хот", "дагоба", "беспин", "джакку",
    "экзегол", "кашиик", "рилот", "мон-кала", "утопау", "батчэв",
    "цырнастдорэ", "жортсырня", "гысдасюсти", "зексюс", "хюмщуст",
    "фусфан", "немзав", "жюрзистхи", "жанветбик", "кристофсис",
    "кадаво", "мортис", "эндо", "эндора", "шаддаа",
}

MALE_FIRST = [
    "Аро", "Брано", "Вело", "Даро", "Ксаро", "Миро", "Неро", "Рико",
    "Саро", "Тиро", "Фаро", "Эйро", "Юро", "Альдо", "Бено", "Вальдо",
    "Гаро", "Дори", "Ирмо", "Кальдо", "Ларо", "Маро", "Орто", "Пальдо",
]
FEMALE_FIRST = [
    "Айли", "Бери", "Вири", "Дари", "Кири", "Лари", "Мири", "Нэри",
    "Рири", "Сэри", "Тири", "Эйли", "Юни", "Амэ", "Бэли", "Вэни",
    "Гэли", "Дэни", "Ирми", "Кэли", "Лэни", "Мэри", "Ори", "Пэли",
]
SURNAMES = [
    "Амро", "Беро", "Вало", "Гаро", "Дери", "Касо", "Леро", "Меро",
    "Нори", "Парро", "Рено", "Сори", "Таро", "Фери", "Шаро", "Элло",
    "Брано", "Вери", "Дало", "Киро", "Ларо", "Мори", "Неро", "Паро",
]
WORLD_NAMES = [
    "Фаро", "Мери", "Тарэ", "Луно", "Сэйро", "Нальдо", "Виро", "Кэйла",
    "Рондо", "Тильдо", "Эйра", "Марро", "Нэйло", "Сандо", "Тэро", "Фэйло",
    "Харро", "Цэйло", "Шандо", "Эльдо", "Юрро", "Ярро", "Амэ", "Бэло",
]


@dataclass
class Term:
    source: str
    replacement: str
    kind: str
    forms: dict[str, str] = field(default_factory=dict)


class NameGenerator:
    """Детерминированный генератор несклоняемых вымышленных имён."""

    def __init__(self, seed: int, forbidden: set[str]) -> None:
        self.rng = random.Random(seed)
        self.forbidden = {word.lower() for word in forbidden}
        self.used: set[str] = set()
        self.male = self._shuffled(MALE_FIRST)
        self.female = self._shuffled(FEMALE_FIRST)
        self.surnames = self._shuffled(SURNAMES)
        self.worlds = self._shuffled(WORLD_NAMES)

    def _shuffled(self, values: list[str]) -> list[str]:
        result = list(dict.fromkeys(values))
        self.rng.shuffle(result)
        return result

    def _pick(self, pool: list[str], style: str) -> str:
        for value in pool:
            if value.lower() not in self.forbidden and value.lower() not in self.used:
                self.used.add(value.lower())
                return value
        return self._generate(style)

    def _generate(self, style: str) -> str:
        consonants = "бвгджзклмнпрстфхцчшщ"
        vowels = "аеиоуыэюя"
        endings = {
            "male": ["о", "и"],
            "female": ["и", "э"],
            "surname": ["о", "и"],
            "world": ["о", "и", "э"],
        }[style]
        for _ in range(4000):
            length = self.rng.choice([2, 2, 3])
            parts = []
            for _ in range(length):
                parts.append(self.rng.choice(consonants) + self.rng.choice(vowels))
            stem = "".join(parts).rstrip("аеиоуыэюя")
            candidate = stem + self.rng.choice(endings)
            candidate = candidate[:1].upper() + candidate[1:]
            low = candidate.lower()
            if len(candidate) < 4 or low in self.forbidden or low in self.used:
                continue
            if MORPH.parse(candidate)[0].is_known:
                continue
            self.used.add(low)
            return candidate
        # Совсем запасной вариант, если генератор не справился.
        index = len(self.used) + 1
        while True:
            candidate = f"Тар{index:04d}"
            if candidate.lower() not in self.used:
                self.used.add(candidate.lower())
                return candidate
            index += 1

    def male_first(self) -> str:
        return self._pick(self.male, "male")

    def female_first(self) -> str:
        return self._pick(self.female, "female")

    def surname(self) -> str:
        return self._pick(self.surnames, "surname")

    def world(self) -> str:
        return self._pick(self.worlds, "world")


def normalize_heading(text: str) -> str:
    text = text.replace("\u00a0", " ").strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text.rstrip(":")


def remove_meta_sections(text: str) -> str:
    """Удаляет служебные разделы вместе с содержимым."""
    lines = text.splitlines()
    result: list[str] = []
    skip = False
    skip_level = 0
    for line in lines:
        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading:
            level = len(heading.group(1))
            title = normalize_heading(heading.group(2))
            if title in SKIP_SECTIONS or title.startswith(SECTION_PREFIXES):
                skip, skip_level = True, level
                continue
            if skip and level <= skip_level:
                skip = False
        if not skip:
            result.append(line)
    return "\n".join(result)


def code_name(token: str, cache: dict[str, str]) -> str:
    key = token.upper()
    if key in cache:
        return cache[key]
    letters = "АБВГДЕЖЗИКЛМНОПРСТУФХЦЧШЭЮЯ"
    index = len(cache)
    value = f"{letters[index % len(letters)]}-{index + 1:02d}"
    cache[key] = value
    return value


def strip_english(text: str, code_cache: dict[str, str]) -> str:
    """Убирает английские вставки, ссылки и служебную разметку."""
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"\{\{.*?\}\}", "", text, flags=re.DOTALL)
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"Слушать\s*\([^)]*\)", "", text, flags=re.IGNORECASE)

    # Английские пояснения в скобках.
    text = re.sub(r"\([^()]*[A-Za-z][^()]*\)", "", text)

    # Частые английские фразы — переводим, чтобы не оставлять пустые места.
    for source, replacement in sorted(
        ENGLISH_PHRASES.items(), key=lambda item: len(item[0]), reverse=True
    ):
        text = re.sub(
            r"(?<![A-Za-z])" + re.escape(source) + r"(?![A-Za-z])",
            replacement,
            text,
            flags=re.IGNORECASE,
        )

    # Известные коды и дроиды.
    for source, replacement in sorted(
        CODE_NAMES.items(), key=lambda item: len(item[0]), reverse=True
    ):
        text = re.sub(
            r"(?<![A-Za-z0-9])" + re.escape(source) + r"(?![A-Za-z0-9])",
            replacement,
            text,
            flags=re.IGNORECASE,
        )

    def replace_latin(match: re.Match[str]) -> str:
        token = match.group(0)
        if ROMAN_RE.fullmatch(token):
            return token
        if token.lower() in ALLOWED_LATIN:
            return token
        if re.search(r"\d", token):
            return code_name(token, code_cache)
        return ""

    text = LAT_TOKEN_RE.sub(replace_latin, text)

    # Чистим последствия удаления.
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([(\[{])\s+", r"\1", text)
    text = re.sub(r"\s+([)\]}])", r"\1", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\*\s*\*", "", text)
    text = re.sub(r"__+", "", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"^\s*[-*+]\s*$", "", text, flags=re.MULTILINE)
    return text


def match_case(source: str, replacement: str) -> str:
    if not source:
        return replacement
    if source.isupper() and len(source) > 1:
        return replacement.upper()
    if source[0].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement[:1].lower() + replacement[1:]


def inflect_like(source_word: str, replacement_lemma: str, pos: str | None = None) -> dict[str, str]:
    """Строит формы замены по грамматическим формам исходного слова."""
    if pos == "INDECL":
        forms = {form.word.lower(): replacement_lemma for form in MORPH.parse(source_word)[0].lexeme}
        forms.setdefault(source_word.lower(), replacement_lemma)
        return forms
    source_parses = MORPH.parse(source_word)
    if not source_parses:
        return {source_word.lower(): replacement_lemma}
    source_parse = (
        next((p for p in source_parses if p.tag.POS == pos), source_parses[0])
        if pos
        else source_parses[0]
    )
    replacement_parses = MORPH.parse(replacement_lemma)
    replacement_parse = next(
        (p for p in replacement_parses if p.tag.POS == source_parse.tag.POS),
        replacement_parses[0],
    )
    forms: dict[str, str] = {}
    for form in source_parse.lexeme:
        grammemes = normalize_grammemes({g for g in form.tag.grammemes if g in CASE_GRAMMEMES})
        inflected = replacement_parse.inflect(grammemes)
        forms.setdefault(
            form.word.lower(),
            inflected.word if inflected else replacement_lemma,
        )
    # Одна и та же исходная словоформа может быть и именительным, и
    # винительным падежом. Для словарной формы всегда берём лемму.
    forms[source_word.lower()] = replacement_lemma
    return forms


def title_forms(source_word: str, replacement_lemma: str) -> dict[str, str]:
    """Формы титула «дарт» → «тёмный» (существительное → прилагательное)."""
    source_parse = MORPH.parse(source_word)[0]
    replacement_parse = next(
        (p for p in MORPH.parse(replacement_lemma) if p.tag.POS == "ADJF"),
        MORPH.parse(replacement_lemma)[0],
    )
    forms: dict[str, str] = {}
    for form in source_parse.lexeme:
        grammemes = normalize_grammemes({g for g in form.tag.grammemes if g in CASE_GRAMMEMES})
        if "plur" not in grammemes:
            grammemes.add("masc")
        inflected = replacement_parse.inflect(grammemes)
        forms.setdefault(
            form.word.lower(),
            inflected.word if inflected else replacement_lemma,
        )
    forms[source_word.lower()] = replacement_lemma
    return forms


def phrase_forms(
    source_adj: str | None,
    source_noun: str,
    source_tail: str,
    replacement_adj: str | None,
    replacement_noun: str,
    replacement_tail: str,
) -> dict[str, str]:
    """Формы словосочетания с сохранением падежа, числа и рода."""
    source_noun_parse = MORPH.parse(source_noun)[0]
    replacement_noun_parse = MORPH.parse(replacement_noun)[0]
    source_adj_parse = MORPH.parse(source_adj)[0] if source_adj else None
    replacement_adj_parse = MORPH.parse(replacement_adj)[0] if replacement_adj else None

    forms: dict[str, str] = {}
    for noun_form in source_noun_parse.lexeme:
        grammemes = normalize_grammemes(
            {g for g in noun_form.tag.grammemes if g in CASE_GRAMMEMES}
        )
        new_noun = replacement_noun_parse.inflect(grammemes)
        if new_noun is None:
            continue
        if source_adj_parse and replacement_adj_parse:
            new_adj = replacement_adj_parse.inflect(grammemes)
            source_adj_form = source_adj_parse.inflect(grammemes)
            if new_adj is None or source_adj_form is None:
                continue
            source_phrase = f"{source_adj_form.word} {noun_form.word}"
            new_phrase = f"{new_adj.word} {new_noun.word}"
        else:
            source_phrase = noun_form.word
            new_phrase = new_noun.word
        if source_tail:
            source_phrase += f" {source_tail}"
        if replacement_tail:
            new_phrase += f" {replacement_tail}"
        forms[source_phrase.lower()] = new_phrase
    return forms


def build_person_maps() -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Имена, отчества и фамилии из локального списка категорий вики."""
    data_path = Path("contents/person_names.json")
    first: dict[str, str] = {}
    middle: dict[str, str] = {}
    last: dict[str, str] = {}

    if data_path.exists():
        data = json.loads(data_path.read_text(encoding="utf-8"))
        first.update(data.get("first", {}))
        for token, votes in data.get("middle", {}).items():
            gender = "f" if votes.get("f", 0) > votes.get("m", 0) else "m"
            middle[token] = gender
        for token, votes in data.get("last", {}).items():
            gender = "f" if votes.get("f", 0) > votes.get("m", 0) else "m"
            last[token] = gender

    # Фамилия и отчество важнее имени при совпадении токенов.
    for token in middle:
        first.pop(token, None)
    for token in last:
        first.pop(token, None)
        middle.pop(token, None)
    for token, gender in CURATED_FIRST.items():
        first.setdefault(token, gender)
    for token, gender in CURATED_LAST.items():
        last.setdefault(token, gender)
        first.pop(token, None)
    return first, middle, last


def build_world_set() -> set[str]:
    worlds: set[str] = set()
    path = Path("contents/world_terms.json")
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        for group in ("planets", "races"):
            worlds.update(token.lower() for token in data.get(group, []))
    worlds.update(EXTRA_WORLDS)
    return worlds


ENDINGS = [
    "ами", "ями", "ов", "ев", "ей", "ой", "ам", "ям", "ах", "ях",
    "ом", "ем", "ью", "а", "я", "у", "ю", "е", "ы", "и", "ь", "й",
]


def stem_word(word: str) -> str:
    """Грубая основа для кластеризации падежных форм имён."""
    low = word.lower()
    for ending in ENDINGS:
        if low.endswith(ending) and len(low) - len(ending) >= 3:
            return low[: -len(ending)]
    return low


def stem_phrase(word: str) -> str:
    return "-".join(stem_word(part) for part in word.split("-"))


def is_proper_name(token: str, world_set: set[str], first: dict[str, str],
                   middle: dict[str, str], last: dict[str, str]) -> bool:
    low = token.lower()
    if low in first or low in middle or low in last or low in world_set:
        return True
    parses = MORPH.parse(token)
    if any(PROPER_TAGS & set(parse.tag.grammemes) for parse in parses):
        return True
    return not parses[0].is_known


def collect_clusters(
    texts: dict[str, str],
    first: dict[str, str],
    middle: dict[str, str],
    last: dict[str, str],
    world_set: set[str],
    concept_keys: set[str],
) -> dict[str, Counter]:
    clusters: dict[str, Counter] = defaultdict(Counter)
    mid: Counter = Counter()

    for text in texts.values():
        for match in CYR_TOKEN_RE.finditer(text):
            token = match.group(0)
            if not token[0].isupper():
                continue
            low = token.lower()
            if low in STOPWORDS or low in concept_keys:
                continue
            # Считаем, что имя встречается в середине предложения, если перед
            # ним нет точки/заголовка. Это отсекает обычные слова в начале фразы.
            i = match.start() - 1
            while i >= 0 and text[i] in " \t":
                i -= 1
            sentence_start = i < 0 or text[i] in ".!?…:;\n#>"
            lemma = stem_phrase(token)
            clusters[lemma][low] += 1
            if not sentence_start:
                mid[lemma] += 1

    result: dict[str, Counter] = {}
    for lemma, forms in clusters.items():
        canonical = forms.most_common(1)[0][0]
        observed = set(forms)
        known = bool(observed & (set(first) | set(middle) | set(last) | world_set))
        if not known and mid[lemma] < 1:
            continue
        if not known and not is_proper_name(canonical, world_set, first, middle, last):
            continue
        result[lemma] = forms
    return result


def replacement_for_cluster(
    lemma: str,
    forms: Counter,
    first: dict[str, str],
    middle: dict[str, str],
    last: dict[str, str],
    world_set: set[str],
    gen: NameGenerator,
) -> Term:
    canonical = forms.most_common(1)[0][0]
    observed = set(forms)
    last_hit = observed & set(last)
    middle_hit = observed & set(middle)
    first_hit = observed & set(first)
    world_hit = observed & world_set

    if last_hit:
        replacement = gen.surname()
        kind = "person_last"
    elif middle_hit:
        replacement = gen.surname()
        kind = "person_middle"
    elif first_hit:
        token = sorted(first_hit)[0]
        replacement = gen.female_first() if first[token] == "f" else gen.male_first()
        kind = "person_first"
    elif world_hit:
        replacement = gen.world()
        kind = "world"
    else:
        replacement = gen.world()
        kind = "proper"

    mapping: dict[str, str] = {form: replacement for form in forms}
    mapping.setdefault(canonical, replacement)
    return Term(source=canonical, replacement=replacement, kind=kind, forms=mapping)


TOKEN_SPLIT_RE = re.compile(
    r"([А-ЯЁа-яёA-Za-z0-9]+(?:['’\-][А-ЯЁа-яёA-Za-z0-9]+)*)"
)


def apply_phrase_map(text: str, mapping: dict[str, str]) -> str:
    """Заменяет словосочетания. Ключей немного, поэтому regex здесь уместен."""
    if not mapping:
        return text
    keys = sorted(mapping, key=len, reverse=True)
    pattern = re.compile(
        r"(?<![А-ЯЁа-яёA-Za-z0-9])("
        + "|".join(re.escape(key) for key in keys)
        + r")(?![А-ЯЁа-яёA-Za-z0-9])",
        re.IGNORECASE,
    )

    def repl(match: re.Match[str]) -> str:
        token = match.group(0)
        value = mapping.get(token.lower())
        if value is None:
            return token
        return match_case(token, value)

    return pattern.sub(repl, text)


def apply_token_map(
    text: str,
    mapping: dict[str, str],
    *,
    case_sensitive_names: bool = False,
) -> str:
    """Заменяет отдельные слова за один проход по токенам.

    Это на порядки быстрее, чем regex-альтернация на 10+ тысяч ключей,
    и не допускает замены подстрок внутри обычных слов.
    """
    if not mapping:
        return text
    parts = TOKEN_SPLIT_RE.split(text)
    for index in range(1, len(parts), 2):
        token = parts[index]
        key = token.lower()
        replacement = mapping.get(key)
        if replacement is not None:
            if case_sensitive_names and not token[0].isupper():
                continue
            parts[index] = match_case(token, replacement)
            continue

        # Составные слова: «рыцарь-джедай», «Оби-Ван» и т.п.
        if "-" in token and token not in mapping:
            pieces = re.split(r"(-)", token)
            changed = False
            for piece_index in range(0, len(pieces), 2):
                piece = pieces[piece_index]
                if not piece:
                    continue
                piece_replacement = mapping.get(piece.lower())
                if piece_replacement is None:
                    continue
                if case_sensitive_names and not piece[0].isupper():
                    continue
                pieces[piece_index] = match_case(piece, piece_replacement)
                changed = True
            if changed:
                parts[index] = "".join(pieces)
    return "".join(parts)


def filename_from_text(text: str, fallback: str) -> str:
    first_line = text.splitlines()[0] if text else ""
    if first_line.startswith("# "):
        title = first_line[2:].strip()
        title = re.sub(r'[<>:"/\\|?*]', "-", title).strip().strip(".")
        if title:
            return title[:180].rstrip() + ".md"
    return fallback


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="contents/source")
    parser.add_argument("--out", default="knowledge_base")
    parser.add_argument("--mapping", default="knowledge_base/terms_map.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source_dir = Path(args.source)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.md"):
        if stale.name == "README.md":
            continue
        stale.unlink()

    raw_texts = {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(source_dir.glob("*.md"))
    }

    code_cache: dict[str, str] = {}
    texts: dict[str, str] = {}
    for name, text in raw_texts.items():
        text = remove_meta_sections(text)
        text = strip_english(text, code_cache)
        texts[name] = text

    joined = "\n".join(texts.values())
    vocab = {token.lower() for token in CYR_TOKEN_RE.findall(joined)}
    gen = NameGenerator(args.seed, vocab)

    first, middle, last = build_person_maps()
    world_set = build_world_set()

    concept_map: dict[str, str] = {}
    concept_keys: set[str] = set()
    for source, replacement, pos in CONCEPTS:
        forms = inflect_like(source, replacement, pos)
        concept_map.update(forms)
        concept_keys.add(source.lower())
    for source, replacement in TITLE_CONCEPTS:
        forms = title_forms(source, replacement)
        concept_map.update(forms)
        concept_keys.add(source.lower())
    concept_map.update(EXTRA_FORMS)
    concept_keys.update(key.lower() for key in EXTRA_FORMS)

    phrase_map: dict[str, str] = {}
    for source_adj, source_noun, source_tail, replacement_adj, replacement_noun, replacement_tail in PHRASE_SPECS:
        phrase_map.update(
            phrase_forms(
                source_adj,
                source_noun,
                source_tail,
                replacement_adj,
                replacement_noun,
                replacement_tail,
            )
        )

    clusters = collect_clusters(texts, first, middle, last, world_set, concept_keys)
    name_map: dict[str, str] = {}
    terms: dict[str, Term] = {}
    for lemma, forms in clusters.items():
        term = replacement_for_cluster(lemma, forms, first, middle, last, world_set, gen)
        terms[term.source] = term
        for form, replacement in term.forms.items():
            name_map[form] = replacement

    # Для редких имён, которые встречаются в цитатах со строчной буквы
    # (например, «слово таркин»), добавляем регистронезависимую замену.
    ambiguous_lower = {
        "мол", "люк", "по", "хан", "рей", "финн", "бен", "мон", "соло",
        "смит", "рай", "ви", "ро", "та", "ча",
    }
    lower_name_map: dict[str, str] = {}
    for key, replacement in name_map.items():
        if key in ambiguous_lower:
            continue
        base = stem_phrase(key)
        if not (base in first or base in middle or base in last or base in world_set):
            continue
        parses = MORPH.parse(key)
        if parses and parses[0].is_known and base not in world_set:
            continue
        lower_name_map.setdefault(key, replacement)

    # Применяем замены по фазам: коды/английское уже убраны, затем фразы,
    # затем имена (только с заглавной буквы), затем понятия в любом регистре.
    result_texts: dict[str, str] = {}
    for name, text in texts.items():
        text = apply_phrase_map(text, RUSSIAN_PHRASES)
        text = apply_phrase_map(text, phrase_map)
        text = apply_token_map(text, name_map, case_sensitive_names=True)
        text = apply_token_map(text, lower_name_map)
        text = apply_token_map(text, concept_map)
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r"\s+([,.;:!?])", r"\1", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
        result_texts[name] = text

    used_names: set[str] = set()
    for name, text in result_texts.items():
        fallback = filename_from_text(text, "Документ.md")
        new_name = fallback
        base_name, counter = new_name, 2
        while new_name in used_names:
            new_name = f"{base_name[:-3]} ({counter}).md"
            counter += 1
        if new_name != base_name:
            lines = text.splitlines()
            if lines and lines[0].startswith("# "):
                lines[0] = "# " + new_name[:-3]
                text = "\n".join(lines) + "\n"
        used_names.add(new_name)
        (out_dir / new_name).write_text(text, encoding="utf-8")

    # Словарь замен: исходная форма → вымышленная форма.
    convert: dict[str, str] = {}
    for mapping in (RUSSIAN_PHRASES, phrase_map, name_map, concept_map):
        for source, replacement in mapping.items():
            if not source or not replacement:
                continue
            convert[source.capitalize()] = replacement
            convert[source.title()] = replacement
            convert[source] = replacement
    for source, replacement in CODE_NAMES.items():
        convert[source] = replacement
    convert.update(code_cache)

    Path(args.mapping).write_text(
        json.dumps(dict(sorted(convert.items())), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"файлов: {len(raw_texts)} -> {len(list(out_dir.glob('*.md')))}")
    print(f"имён/миров: {len(terms)}")
    print(f"понятий: {len(concept_map)} форм")
    print(f"фраз: {len(phrase_map)} форм")
    print(f"соответствий в terms_map: {len(convert)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
