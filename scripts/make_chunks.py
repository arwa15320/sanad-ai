import json
from pathlib import Path


input_path = Path("data/processed/articles_100_clean.jsonl")
output_path = Path("data/processed/chunks_100.jsonl")

records = [
    json.loads(line)
    for line in input_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

chunks = []

for record in records:
    if record["status"] != "active":
        continue

    number = record["article_number"]

    chunk = {
        "chunk_id": f"article-{number:03d}",
        "article_number": number,
        "text_ar": record["text_ar_clean"],
        "text_en": record["text_en"],
        "pdf_page_start": record["pdf_page_start"],
        "pdf_page_end": record["pdf_page_end"],
        "status": record["status"],
        "corpus_version": "v0-sample-100-clean",
    }
    chunks.append(chunk)

with output_path.open("w", encoding="utf-8") as file:
    for chunk in chunks:
        file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

chunk_ids = [chunk["chunk_id"] for chunk in chunks]
article_numbers = [chunk["article_number"] for chunk in chunks]

print("Saved", len(chunks), "chunks to", output_path)
print("Unique chunk IDs:", len(set(chunk_ids)) == len(chunk_ids))
print("Repealed articles included:", any(54 <= n <= 80 for n in article_numbers))
print("Empty Arabic chunks:", [c["article_number"] for c in chunks if not c["text_ar"]])
print()

for number in [2, 14, 16, 81, 100]:
    chunk = next(c for c in chunks if c["article_number"] == number)
    print(chunk["chunk_id"], "| pages", chunk["pdf_page_start"], "-", chunk["pdf_page_end"])
    print(chunk["text_ar"][:160])
    print()