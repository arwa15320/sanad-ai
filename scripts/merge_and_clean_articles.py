import json
import re
from collections import Counter
from pathlib import Path


input_files = [
    Path("data/processed/articles_100.jsonl"),
    Path("data/processed/articles_101_300.jsonl"),
    Path("data/processed/articles_301_500.jsonl"),
    Path("data/processed/articles_501_700.jsonl"),
    Path("data/processed/articles_701_900.jsonl"),
    Path("data/processed/articles_901_1100.jsonl"),
    Path("data/processed/articles_1101_1149.jsonl"),
]
output_path = Path("data/processed/articles_all_clean.jsonl")

needs_review = {
    13, 14, 16,
    238, 261,
    499, 519,
    970, 1021, 1022, 1060,
}

corrections = [
    ("فيها علي شرط الأهلية للزواج", "فيما عدا شرط الأهلية للزواج"),
    ("قانون الشخص التي تجب حمايته", "قانون الشخص الذي تجب حمايته"),
    ("الترول", "النزول"),
    ("يترل", "ينزل"),
    ("تمسك ا من له مصلحة", "تمسك بها من له مصلحة"),
    ("يلتزم بع البائع", "يلتزم به البائع"),
    ("كنص القانون", "بنص القانون"),
    ("انتقلت الملكة إلى المشتري", "انتقلت الملكية إلى المشتري"),
    ("كان العقد باطلا. بيع التركة", "كان العقد باطلا."),
    ("شيئاً أ وأن", "شيئًا أو أن"),
    ("شيئا أ وأ", "شيئًا أو"),
    ("يسرع غليه التلف", "يسرع إليه التلف"),
    ("العاقر", "العقار"),
    ("استعمال حق الاتفاق", "استعمال حق الارتفاق"),
    ("الدائن المر ن", "الدائن المرتهن"),
]


def clean_arabic(text):
    applied = []
    cleaned = text

    for find, replace in corrections:
        if find in cleaned:
            cleaned = cleaned.replace(find, replace)
            applied.append(f"{find} -> {replace}")

    new_text = cleaned.replace("'", "")
    if new_text != cleaned:
        applied.append("removed apostrophe inside Arabic")
        cleaned = new_text

    new_text = re.sub(r"اً\s*ً", "اً", cleaned)
    new_text = re.sub(r"ً\s*ً", "ً", new_text)
    if new_text != cleaned:
        applied.append("fixed double tanween")
        cleaned = new_text

    new_text = re.sub(r"\(([٠-٩]+)\(", r"(\1)", cleaned)
    new_text = re.sub(r"\)\s*([٠-٩]+)\s*\(", r"(\1)", new_text)
    new_text = re.sub(r"(^|\s)([٠-٩]+)\(\s*\(", r"\1(\2)", new_text)
    if new_text != cleaned:
        applied.append("normalized paragraph markers")
        cleaned = new_text

    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, applied


records = []
for input_file in input_files:
    for line in input_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))

records = sorted(records, key=lambda record: record["article_number"])

clean_records = []
for record in records:
    number = record["article_number"]
    text_ar_clean, applied = clean_arabic(record["text_ar"])

    if record["status"] == "repealed":
        status = "repealed"
    elif number in needs_review:
        status = "needs_review"
    else:
        status = "active"

    clean_records.append({
        "article_number": number,
        "text_ar": record["text_ar"],
        "text_ar_clean": text_ar_clean,
        "text_en": record["text_en"],
        "pdf_page_start": record["pdf_page_start"],
        "pdf_page_end": record["pdf_page_end"],
        "status": status,
        "corrections_applied": applied,
        "corpus_version": "v1-all-1149-clean",
    })

output_path.parent.mkdir(parents=True, exist_ok=True)
with output_path.open("w", encoding="utf-8") as file:
    for record in clean_records:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

numbers = [record["article_number"] for record in clean_records]
counts = Counter(numbers)
duplicates = [number for number, count in counts.items() if count > 1]
missing = [number for number in range(1, 1150) if number not in counts]
status_counts = Counter(record["status"] for record in clean_records)
changed = [
    record["article_number"]
    for record in clean_records
    if record["corrections_applied"]
]
active_missing_arabic = [
    record["article_number"]
    for record in clean_records
    if record["status"] == "active" and not record["text_ar_clean"]
]
active_missing_english = [
    record["article_number"]
    for record in clean_records
    if record["status"] == "active" and not record["text_en"]
]

print("Saved", len(clean_records), "records to", output_path)
print("Numbers OK:", numbers == list(range(1, 1150)))
print("Duplicates:", duplicates)
print("Missing:", missing)
print("Status counts:", dict(status_counts))
print("Needs review:", sorted(needs_review))
print("Changed articles count:", len(changed))
print("Active missing Arabic:", active_missing_arabic)
print("Active missing English:", active_missing_english)
print()

for number in [388, 646, 1023]:
    record = clean_records[number - 1]
    print(number, "|", record["status"], "|", record["corrections_applied"])
    print(record["text_ar_clean"][:220])
    print()