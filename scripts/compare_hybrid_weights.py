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
    text = re.sub(r"[\u064b-\u0652]", "", text)
    text = text.replace("إ", "ا").replace("أ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


def find_rank(ranking, expected_article):
    for rank, index in enumerate(ranking, start=1):
        if chunks[index]["article_number"] == expected_article:
            return rank
    return None


bm25 = BM25Okapi([tokenize(chunk["text_ar"]) for chunk in chunks])

model = SentenceTransformer("intfloat/multilingual-e5-small")
chunk_embeddings = model.encode(
    [f"passage: {chunk['text_ar']}" for chunk in chunks],
    normalize_embeddings=True,
    show_progress_bar=False,
)

questions = [
    ("لو استخدمت حقي بس عشان أضر حد تاني، ده يبقى إيه؟", 5),
    ("المكان اللي الشخص عايش فيه عادة اسمه إيه في القانون؟", 40),
    ("إمتى الاتفاق بين طرفين يبقى عقد كامل؟", 89),
    ("لو العقد شروطه جاهزة ومفيش نقاش فيها، ده اسمه إيه؟", 100),
    ("هل ينفع أتنازل عن حريتي الشخصية؟", 49),
]

weights = [1, 2, 3]
results = {weight: [] for weight in weights}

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

    print("Question:", question)
    print("Expected:", expected_article)
    print("BM25 rank:", find_rank(bm25_ranking, expected_article))
    print("Embeddings rank:", find_rank(embedding_ranking, expected_article))

    for weight in weights:
        scores = np.zeros(len(chunks))

        for rank, index in enumerate(bm25_ranking[:20], start=1):
            scores[index] += 1 / (60 + rank)

        for rank, index in enumerate(embedding_ranking[:20], start=1):
            scores[index] += weight / (60 + rank)

        hybrid_ranking = np.argsort(scores)[::-1]
        hybrid_rank = find_rank(hybrid_ranking, expected_article)
        results[weight].append(hybrid_rank)

        print(f"Hybrid weight {weight} rank:", hybrid_rank)

    print()

for weight, ranks in results.items():
    recall_at_1 = sum(rank == 1 for rank in ranks)
    recall_at_5 = sum(rank <= 5 for rank in ranks)
    print(
        f"Weight {weight}: ranks={ranks}, "
        f"Recall@1={recall_at_1}/5, Recall@5={recall_at_5}/5"
    )