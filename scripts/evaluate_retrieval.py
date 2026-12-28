import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


chunks_path = Path("data/processed/chunks_all.jsonl")
embeddings_path = Path("data/processed/embeddings_all.npz")
questions_path = Path("data/evaluation/questions.jsonl")
results_path = Path("reports/evaluation_results.json")

chunks = [
    json.loads(line)
    for line in chunks_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
questions = [
    json.loads(line)
    for line in questions_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

embedding_data = np.load(embeddings_path)
arabic_embeddings = embedding_data["arabic_embeddings"]
english_embeddings = embedding_data["english_embeddings"]
embedding_model = SentenceTransformer("intfloat/multilingual-e5-small")


def tokenize_arabic(text):
    text = re.sub(r"[\u064b-\u0652]", "", text)
    text = text.replace("إ", "ا").replace("أ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


def tokenize_english(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


arabic_bm25 = BM25Okapi([
    tokenize_arabic(chunk["text_ar"]) for chunk in chunks
])
english_bm25 = BM25Okapi([
    tokenize_english(chunk["text_en"]) for chunk in chunks
])


def retrieve(question, language, top_k=5):
    if language == "ar":
        bm25_scores = arabic_bm25.get_scores(tokenize_arabic(question))
        chunk_embeddings = arabic_embeddings
    else:
        bm25_scores = english_bm25.get_scores(tokenize_english(question))
        chunk_embeddings = english_embeddings

    question_embedding = embedding_model.encode(
        [f"query: {question}"],
        normalize_embeddings=True,
    )[0]
    embedding_scores = chunk_embeddings @ question_embedding

    bm25_ranking = np.argsort(bm25_scores)[::-1][:20]
    embedding_ranking = np.argsort(embedding_scores)[::-1][:20]

    fused_scores = {}
    rrf_k = 5
    embedding_weight = 2

    for rank, index in enumerate(bm25_ranking, start=1):
        fused_scores[index] = fused_scores.get(index, 0) + 1 / (rrf_k + rank)

    for rank, index in enumerate(embedding_ranking, start=1):
        fused_scores[index] = (
            fused_scores.get(index, 0)
            + embedding_weight / (rrf_k + rank)
        )

    best_indexes = sorted(
        fused_scores,
        key=lambda index: fused_scores[index],
        reverse=True,
    )[:top_k]

    return [chunks[index]["article_number"] for index in best_indexes]


results = []
for item in questions:
    retrieved = retrieve(item["question"], item["language"])
    expected = item["expected_article"]

    if expected is None:
        rank = None
    elif expected in retrieved:
        rank = retrieved.index(expected) + 1
    else:
        rank = None

    results.append({
        **item,
        "retrieved_articles": retrieved,
        "expected_rank": rank,
    })

    print(
        item["id"],
        "| expected:",
        expected,
        "| retrieved:",
        retrieved,
        "| rank:",
        rank,
    )

in_scope = [result for result in results if result["expected_article"] is not None]
recall_at_1 = sum(
    1 for result in in_scope if result["expected_rank"] == 1
) / len(in_scope)
recall_at_5 = sum(
    1 for result in in_scope if result["expected_rank"] is not None
) / len(in_scope)
mrr = sum(
    1 / result["expected_rank"]
    for result in in_scope
    if result["expected_rank"] is not None
) / len(in_scope)

print()
print("In-scope questions:", len(in_scope))
print("Recall@1:", round(recall_at_1, 3))
print("Recall@5:", round(recall_at_5, 3))
print("MRR:", round(mrr, 3))
print()

by_type = defaultdict(list)
for result in in_scope:
    by_type[result["type"]].append(result)

for question_type, items in by_type.items():
    type_recall_1 = sum(
        1 for item in items if item["expected_rank"] == 1
    ) / len(items)
    type_recall_5 = sum(
        1 for item in items if item["expected_rank"] is not None
    ) / len(items)
    print(
        question_type,
        "| Recall@1:",
        round(type_recall_1, 3),
        "| Recall@5:",
        round(type_recall_5, 3),
    )

print()
print("Misses or not rank 1:")
for result in in_scope:
    if result["expected_rank"] != 1:
        print(
            result["id"],
            "| expected:",
            result["expected_article"],
            "| retrieved:",
            result["retrieved_articles"],
            "| question:",
            result["question"],
        )

results_path.parent.mkdir(parents=True, exist_ok=True)
results_path.write_text(
    json.dumps(
        {
            "recall_at_1": recall_at_1,
            "recall_at_5": recall_at_5,
            "mrr": mrr,
            "results": results,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)
print()
print("Saved detailed results to", results_path)
