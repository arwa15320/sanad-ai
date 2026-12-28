import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


chunks = [
    json.loads(line)
    for line in Path("data/processed/chunks_100.jsonl")
    .read_text(encoding="utf-8")
    .splitlines()
    if line.strip()
]


def tokenize(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


def find_rank(ranking, expected_article):
    for rank, index in enumerate(ranking, start=1):
        if chunks[index]["article_number"] == expected_article:
            return rank
    return None


bm25 = BM25Okapi([tokenize(chunk["text_en"]) for chunk in chunks])

model = SentenceTransformer("intfloat/multilingual-e5-small")
chunk_embeddings = model.encode(
    [f"passage: {chunk['text_en']}" for chunk in chunks],
    normalize_embeddings=True,
    show_progress_bar=False,
)

questions = [
    ("When is exercising a right unlawful?", 5),
    ("What is a person's domicile?", 40),
    ("When is a contract formed?", 89),
    ("What is an adhesion contract?", 100),
    ("Can a person renounce personal liberty?", 49),
]

for question, expected_article in questions:
    bm25_ranking = np.argsort(
        bm25.get_scores(tokenize(question))
    )[::-1]

    question_embedding = model.encode(
        [f"query: {question}"],
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]
    embedding_ranking = np.argsort(
        chunk_embeddings @ question_embedding
    )[::-1]

    scores = np.zeros(len(chunks))

    for rank, index in enumerate(bm25_ranking[:20], start=1):
        scores[index] += 1 / (5 + rank)

    for rank, index in enumerate(embedding_ranking[:20], start=1):
        scores[index] += 2 / (5 + rank)

    hybrid_ranking = np.argsort(scores)[::-1]

    print("Question:", question)
    print("Expected:", expected_article)
    print("BM25 rank:", find_rank(bm25_ranking, expected_article))
    print("Embeddings rank:", find_rank(embedding_ranking, expected_article))
    print("Hybrid rank:", find_rank(hybrid_ranking, expected_article))
    print(
        "Hybrid top 5:",
        [chunks[index]["article_number"] for index in hybrid_ranking[:5]],
    )
    print()