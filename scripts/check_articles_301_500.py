import json
import re
from collections import Counter
from pathlib import Path


path = Path("data/processed/articles_301_500.jsonl")
records = [
    json.loads(line)
    for line in path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
active_records = [
    record for record in records
    if record["status"] == "active"
]

numbers = [record["article_number"] for record in records]
counts = Counter(numbers)
duplicates = [number for number, count in counts.items() if count > 1]
missing = [
    number for number in range(301, 501)
    if number not in counts
]
repealed = [
    record["article_number"]
    for record in records
    if record["status"] == "repealed"
]


def find_articles(pattern, field="text_ar"):
    return [
        record["article_number"]
        for record in active_records
        if re.search(pattern, record[field])
    ]


checks = [
    ("Arabic heading leaked", r"(الكتاب|الباب|الفصل|القسم)", "text_ar"),
    ("English heading leaked", r"\b(BOOK|CHAPTER|SECTION|Chapter|Section)\b", "text_en"),
    ("Apostrophe inside Arabic", r"'", "text_ar"),
    ("Double tanween", r"اً\s*ً|ً\s*ً", "text_ar"),
    ("الترول possible النزول", r"الترول", "text_ar"),
    ("فيها علي possible فيما عدا", r"فيها علي", "text_ar"),
    ("الشخص التي possible الشخص الذي", r"الشخص التي", "text_ar"),
    ("Latin letters inside Arabic", r"[A-Za-z]", "text_ar"),
    ("Arabic letters inside English", r"[\u0600-\u06ff]", "text_en"),
    ("Replacement character", r"\ufffd", "text_ar"),
]

print("Records:", len(records))
print("Active:", len(active_records))
print("Repealed:", repealed[0], "-", repealed[-1], "| count:", len(repealed))
print("Numbers OK:", numbers == list(range(301, 501)))
print("Duplicates:", duplicates)
print("Missing:", missing)
print()

for name, pattern, field in checks:
    articles = find_articles(pattern, field)
    print(name, "| count:", len(articles), "| articles:", articles)

print()

ratio_outliers = []
for record in active_records:
    arabic_words = len(record["text_ar"].split())
    english_words = len(record["text_en"].split())
    ratio = english_words / max(1, arabic_words)

    if ratio < 0.8 or ratio > 2.2:
        ratio_outliers.append((
            record["article_number"],
            arabic_words,
            english_words,
            round(ratio, 2),
        ))

print("Arabic/English length outliers:")
print(ratio_outliers)
print()

arabic_no_final_punctuation = [
    record["article_number"]
    for record in active_records
    if not record["text_ar"].endswith((".", "؛", ")"))
]
english_no_final_punctuation = [
    record["article_number"]
    for record in active_records
    if not record["text_en"].endswith((".", ";", ")"))
]

print("Arabic without final punctuation:", arabic_no_final_punctuation)
print("English without final punctuation:", english_no_final_punctuation)
print()

page_problems = []
previous_page = 0
for record in records:
    start = record["pdf_page_start"]
    end = record["pdf_page_end"]

    if start is None or end is None or end < start or start < previous_page:
        page_problems.append(record["article_number"])

    if start is not None:
        previous_page = start

print("Page order problems:", page_problems)