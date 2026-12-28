import json
import re
from pathlib import Path


input_path = Path("data/processed/articles_100.jsonl")
corrections_path = Path("data/corrections.json")
output_path = Path("data/processed/articles_100_clean.jsonl")

records = [
    json.loads(line)
    for line in input_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

corrections = json.loads(
    corrections_path.read_text(encoding="utf-8")
)

changed_articles = []

for record in records:
    text = record["text_ar"]
    applied = []

    for correction in corrections:
        if correction["find"] in text:
            text = text.replace(
                correction["find"],
                correction["replace"],
            )
            applied.append(correction["find"])

    # Remove apostrophes that were extracted inside Arabic words.
    if re.search(r"[\u0600-\u06ff]'", text):
        text = re.sub(r"([\u0600-\u06ff])'", r"\1", text)
        applied.append("removed Arabic apostrophe")

    # Fix duplicated tanween, for example: صريح اً ً
    if re.search(r"اً\s+ً", text):
        text = re.sub(r"اً\s+ً", "اً", text)
        applied.append("fixed double tanween")

    # Normalize paragraph markers, for example: (١( -> (١)
    if re.search(r"\(([٠-٩]+)\(", text):
        text = re.sub(r"\(([٠-٩]+)\(", r"(\1)", text)
        applied.append("fixed paragraph marker")

    record["text_ar_clean"] = text
    record["corrections_applied"] = applied

    if applied:
        changed_articles.append(record["article_number"])

with output_path.open("w", encoding="utf-8") as file:
    for record in records:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

print("Saved", len(records), "records to", output_path)
print("Changed articles:", changed_articles)
print()

for number in [7, 14, 16, 48, 49, 90]:
    record = records[number - 1]
    print(number, "|", record["corrections_applied"])
    print(record["text_ar_clean"])
    print()