import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


chunks_path = Path("data/processed/chunks_100.jsonl")

chunks = [
    json.loads(line)
    for line in chunks_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]


def tokenize(text):
    text = text.lower()
    text = re.sub(r"[\u064b-\u0652]", "", text)
    text = text.replace("إ", "ا").replace("أ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


documents = [tokenize(chunk["text_ar"]) for chunk in chunks]
bm25 = BM25Okapi(documents)

questions = [
    ("متى يكون استعمال الحق غير مشروع؟", 5),
    ("هل يجوز إلغاء نص تشريعي؟", 2),
    ("ما هو الموطن؟", 40),
    ("متى يتم العقد؟", 89),
    ("ما المقصود بعقود الإذعان؟", 100),
]

for question, expected_article in questions:
    scores = bm25.get_scores(tokenize(question))

    ranked = sorted(
        zip(chunks, scores),
        key=lambda item: item[1],
        reverse=True,
    )[:5]

    print("Question:", question)
    print("Expected article:", expected_article)

    for rank, (chunk, score) in enumerate(ranked, start=1):
        print(
            rank,
            "| article", chunk["article_number"],
            "| page", chunk["pdf_page_start"],
            "| score", round(float(score), 3),
        )

    print()