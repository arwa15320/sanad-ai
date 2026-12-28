import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


chunks_path = Path("data/processed/chunks_100.jsonl")
model_name = "intfloat/multilingual-e5-small"

chunks = [
    json.loads(line)
    for line in chunks_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

print("Loading model:", model_name)
model = SentenceTransformer(model_name)

passages = [f"passage: {chunk['text_ar']}" for chunk in chunks]
chunk_embeddings = model.encode(
    passages,
    normalize_embeddings=True,
    show_progress_bar=True,
)

questions = [
    ("متى يكون استعمال الحق غير مشروع؟", 5),
    ("هل يجوز إلغاء نص تشريعي؟", 2),
    ("ما هو الموطن؟", 40),
    ("متى يتم العقد؟", 89),
    ("ما المقصود بعقود الإذعان؟", 100),
]

for question, expected_article in questions:
    question_embedding = model.encode(
        [f"query: {question}"],
        normalize_embeddings=True,
    )[0]

    scores = chunk_embeddings @ question_embedding

    ranked_indexes = np.argsort(scores)[::-1][:5]

    print("Question:", question)
    print("Expected article:", expected_article)

    for rank, index in enumerate(ranked_indexes, start=1):
        chunk = chunks[index]
        print(
            rank,
            "| article", chunk["article_number"],
            "| page", chunk["pdf_page_start"],
            "| score", round(float(scores[index]), 3),
        )

    print()