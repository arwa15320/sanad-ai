import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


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


def find_rank(ranking, expected_article):
    if expected_article is None:
        return None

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
    ("ما عقوبة السرقة؟", None),
]

candidate_count = 20

for question, expected_article in questions:
    bm25_scores = bm25.get_scores(tokenize(question))
    bm25_ranking = np.argsort(bm25_scores)[::-1]

    question_embedding = model.encode(
        [f"query: {question}"],
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]
    embedding_scores = chunk_embeddings @ question_embedding
    embedding_ranking = np.argsort(embedding_scores)[::-1]

    rrf_scores = np.zeros(len(chunks))

    for ranking in [bm25_ranking, embedding_ranking]:
        for rank, index in enumerate(ranking[:candidate_count], start=1):
            rrf_scores[index] += 1 / (60 + rank)

    hybrid_ranking = np.argsort(rrf_scores)[::-1]

    print("Question:", question)
    print("Expected article:", expected_article)
    print("BM25 expected rank:", find_rank(bm25_ranking, expected_article))
    print("Embeddings expected rank:", find_rank(embedding_ranking, expected_article))
    print("Hybrid expected rank:", find_rank(hybrid_ranking, expected_article))
    print("Hybrid top 5:")

    for rank, index in enumerate(hybrid_ranking[:5], start=1):
        chunk = chunks[index]
        print(
            rank,
            "| article", chunk["article_number"],
            "| page", chunk["pdf_page_start"],
            "| embedding score", round(float(embedding_scores[index]), 3),
        )

    print()