import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


chunks = [
    json.loads(line)
    for line in Path("data/processed/chunks_all.jsonl")
    .read_text(encoding="utf-8").splitlines()
    if line.strip()
]
questions = [
    json.loads(line)
    for line in Path("data/evaluation/questions.jsonl")
    .read_text(encoding="utf-8").splitlines()
    if line.strip()
    and json.loads(line)["expected_article"] is not None
]

embedding_data = np.load("data/processed/embeddings_all.npz")
arabic_embeddings = embedding_data["arabic_embeddings"]
english_embeddings = embedding_data["english_embeddings"]
model = SentenceTransformer("intfloat/multilingual-e5-small")


def tokenize_arabic(text):
    text = re.sub(r"[\u064b-\u0652]", "", text)
    text = text.replace("إ", "ا").replace("أ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


def tokenize_english(text):
    return re.sub(r"[^\w\s]", " ", text.lower()).split()


arabic_bm25 = BM25Okapi([
    tokenize_arabic(chunk["text_ar"]) for chunk in chunks
])
english_bm25 = BM25Okapi([
    tokenize_english(chunk["text_en"]) for chunk in chunks
])


def rankings(question, language):
    if language == "ar":
        bm25_scores = arabic_bm25.get_scores(tokenize_arabic(question))
        chunk_embeddings = arabic_embeddings
    else:
        bm25_scores = english_bm25.get_scores(tokenize_english(question))
        chunk_embeddings = english_embeddings

    question_embedding = model.encode(
        [f"query: {question}"],
        normalize_embeddings=True,
    )[0]
    embedding_scores = chunk_embeddings @ question_embedding

    bm25_ranking = list(np.argsort(bm25_scores)[::-1])
    embedding_ranking = list(np.argsort(embedding_scores)[::-1])
    return bm25_ranking, embedding_ranking


def hybrid_ranking(bm25_ranking, embedding_ranking, embedding_weight, rrf_k=5):
    fused = {}
    for rank, index in enumerate(bm25_ranking[:20], start=1):
        fused[index] = fused.get(index, 0) + 1 / (rrf_k + rank)
    for rank, index in enumerate(embedding_ranking[:20], start=1):
        fused[index] = (
            fused.get(index, 0)
            + embedding_weight / (rrf_k + rank)
        )
    return sorted(fused, key=lambda index: fused[index], reverse=True)


methods = {
    "BM25 only": lambda bm25, emb: bm25,
    "Embeddings only": lambda bm25, emb: emb,
    "Hybrid weight 2": lambda bm25, emb: hybrid_ranking(bm25, emb, 2),
    "Hybrid weight 4": lambda bm25, emb: hybrid_ranking(bm25, emb, 4),
    "Hybrid weight 8": lambda bm25, emb: hybrid_ranking(bm25, emb, 8),
}

method_ranks = {name: [] for name in methods}
method_ranks_by_type = {
    name: defaultdict(list) for name in methods
}
question_rankings = {}

for item in questions:
    bm25_ranking, embedding_ranking = rankings(
        item["question"], item["language"]
    )
    question_rankings[item["id"]] = (bm25_ranking, embedding_ranking)

    for name, method in methods.items():
        ranking = method(bm25_ranking, embedding_ranking)
        articles = [chunks[index]["article_number"] for index in ranking]
        rank = (
            articles.index(item["expected_article"]) + 1
            if item["expected_article"] in articles[:5]
            else None
        )
        method_ranks[name].append(rank)
        method_ranks_by_type[name][item["type"]].append(rank)


def metrics(ranks):
    recall_1 = sum(1 for rank in ranks if rank == 1) / len(ranks)
    recall_5 = sum(1 for rank in ranks if rank is not None) / len(ranks)
    mrr = sum(1 / rank for rank in ranks if rank is not None) / len(ranks)
    return round(recall_1, 3), round(recall_5, 3), round(mrr, 3)


for name, ranks in method_ranks.items():
    print(name, "| Recall@1, Recall@5, MRR:", metrics(ranks))
    for question_type in ["formal", "dialect", "english"]:
        print(
            "  ",
            question_type,
            metrics(method_ranks_by_type[name][question_type]),
        )

print()
print("Dialect misses by method:")
for item in questions:
    if item["type"] != "dialect":
        continue
    bm25_ranking, embedding_ranking = question_rankings[item["id"]]
    print(item["id"], "| expected:", item["expected_article"])
    for name, method in methods.items():
        ranking = method(bm25_ranking, embedding_ranking)
        articles = [chunks[index]["article_number"] for index in ranking[:5]]
        print("  ", name, articles)