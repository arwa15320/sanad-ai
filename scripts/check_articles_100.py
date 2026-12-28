import json
import re
from collections import Counter
from pathlib import Path


path = Path("data/processed/articles_100.jsonl")
records = [
    json.loads(line)
    for line in path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

active_records = [r for r in records if r["status"] == "active"]

patterns = {
    "فيها علي (possible فيما عدا)": r"فيها علي",
    "الشخص التي (possible الشخص الذي)": r"الشخص التي",
    "الترول (possible النزول)": r"الترول",
    "apostrophe inside Arabic": r"[\u0600-\u06ff]'",
    "replacement character": "�",
    "double tanween": r"اً\s+ً",
    "section heading leaked": r"الفصل (الأول|الثاني|الثالث)|تنازع القوانين من حيث",
    "English heading leaked": r"\bArticle\s+\d+\b",
}

print("Records:", len(records))
print("Active:", len(active_records))
print("Repealed:", len(records) - len(active_records))
print()

for label, pattern in patterns.items():
    found = []

    for record in active_records:
        text = record["text_ar"] + " " + record["text_en"]
        if re.search(pattern, text):
            found.append(record["article_number"])

    print(label, "| count:", len(found), "| articles:", found)

lengths = Counter()
for record in active_records:
    words = len(record["text_ar"].split())
    if words < 10:
        lengths["under 10 words"] += 1
    elif words > 250:
        lengths["over 250 words"] += 1
    else:
        lengths["normal length"] += 1

print()
print("Arabic length groups:", dict(lengths))

short_articles = [
    r["article_number"]
    for r in active_records
    if len(r["text_ar"].split()) < 10
]
long_articles = [
    r["article_number"]
    for r in active_records
    if len(r["text_ar"].split()) > 250
]

print("Short articles:", short_articles)
print("Long articles:", long_articles)