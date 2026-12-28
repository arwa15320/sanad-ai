import json
from pathlib import Path


input_path = Path("data/processed/articles_all_clean.jsonl")
output_path = Path("data/processed/chunks_all.jsonl")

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
    chunks.append({
        "chunk_id": f"article-{number:03d}",
        "article_number": number,
        "text_ar": record["text_ar_clean"],
        "text_en": record["text_en"],
        "pdf_page_start": record["pdf_page_start"],
        "pdf_page_end": record["pdf_page_end"],
        "status": record["status"],
        "corpus_version": "v1-all-1149-clean",
    })

with output_path.open("w", encoding="utf-8") as file:
    for chunk in chunks:
        file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

chunk_ids = [chunk["chunk_id"] for chunk in chunks]
article_numbers = [chunk["article_number"] for chunk in chunks]

print("Saved", len(chunks), "chunks to", output_path)
print("Unique chunk IDs:", len(chunk_ids) == len(set(chunk_ids)))
print("First article:", min(article_numbers))
print("Last article:", max(article_numbers))
print("Repealed included:", any(54 <= n <= 80 or 389 <= n <= 417 for n in article_numbers))
print("Needs review included:", any(
    n in {13, 14, 16, 238, 261, 499, 519, 970, 1021, 1022, 1060}
    for n in article_numbers
))
print("Empty Arabic chunks:", [
    chunk["article_number"] for chunk in chunks if not chunk["text_ar"]
])
print("Empty English chunks:", [
    chunk["article_number"] for chunk in chunks if not chunk["text_en"]
])