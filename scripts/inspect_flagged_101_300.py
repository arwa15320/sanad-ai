import json
from pathlib import Path


path = Path("data/processed/articles_101_300.jsonl")
records = {
    record["article_number"]: record
    for record in (
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
}

print("=== Flagged articles ===")
for number in [163, 238, 261, 283]:
    record = records[number]
    print()
    print("Article", number, "| page", record["pdf_page_start"])
    print("AR:", record["text_ar"])
    print("EN:", record["text_en"])

print()
print("=== Arabic endings without final punctuation ===")
for number in [130, 135, 137, 206, 210, 223, 234, 238, 248, 260, 264, 287, 299]:
    print(number, "|", records[number]["text_ar"][-100:])

print()
print("=== English endings without final punctuation ===")
for number in [130, 135, 137, 245]:
    print(number, "|", records[number]["text_en"][-100:])