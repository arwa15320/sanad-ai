import json
import os
import re
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


load_dotenv()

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
    and json.loads(line)["type"] == "dialect"
]

embedding_data = np.load("data/processed/embeddings_all.npz")
arabic_embeddings = embedding_data["arabic_embeddings"]
model = SentenceTransformer("intfloat/multilingual-e5-small")
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def tokenize_arabic(text):
    text = re.sub(r"[\u064b-\u0652]", "", text)
    text = text.replace("إ", "ا").replace("أ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


arabic_bm25 = BM25Okapi([
    tokenize_arabic(chunk["text_ar"]) for chunk in chunks
])


def hybrid_ranking(question):
    bm25_scores = arabic_bm25.get_scores(tokenize_arabic(question))
    question_embedding = model.encode(
        [f"query: {question}"],
        normalize_embeddings=True,
    )[0]
    embedding_scores = arabic_embeddings @ question_embedding

    bm25_ranking = list(np.argsort(bm25_scores)[::-1][:20])
    embedding_ranking = list(np.argsort(embedding_scores)[::-1][:20])

    fused = {}
    for rank, index in enumerate(bm25_ranking, start=1):
        fused[index] = fused.get(index, 0) + 1 / (5 + rank)
    for rank, index in enumerate(embedding_ranking, start=1):
        fused[index] = fused.get(index, 0) + 2 / (5 + rank)

    return sorted(fused, key=lambda index: fused[index], reverse=True)


def combine_rankings(first, second):
    fused = {}
    for ranking in [first, second]:
        for rank, index in enumerate(ranking[:20], start=1):
            fused[index] = fused.get(index, 0) + 1 / (5 + rank)
    return sorted(fused, key=lambda index: fused[index], reverse=True)


def rewrite_question(question):
    prompt = f"""
حوّل السؤال التالي من العامية المصرية إلى سؤال واحد بالفصحى القانونية.
حافظ على المعنى نفسه.
استخدم المصطلحات القانونية المناسبة إن أمكن.
اكتب السؤال المحوّل فقط، بدون شرح وبدون إجابة.

السؤال:
{question}
"""
    response = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text.strip()


def expected_rank(ranking, expected_article):
    articles = [chunks[index]["article_number"] for index in ranking[:5]]
    if expected_article in articles:
        return articles.index(expected_article) + 1, articles
    return None, articles


original_ranks = []
rewritten_ranks = []
combined_ranks = []

for item in questions:
    rewritten = rewrite_question(item["question"])

    original_ranking = hybrid_ranking(item["question"])
    rewritten_ranking = hybrid_ranking(rewritten)
    combined_ranking = combine_rankings(original_ranking, rewritten_ranking)

    original_rank, original_articles = expected_rank(
        original_ranking, item["expected_article"]
    )
    rewritten_rank, rewritten_articles = expected_rank(
        rewritten_ranking, item["expected_article"]
    )
    combined_rank, combined_articles = expected_rank(
        combined_ranking, item["expected_article"]
    )

    original_ranks.append(original_rank)
    rewritten_ranks.append(rewritten_rank)
    combined_ranks.append(combined_rank)

    print(item["id"], "| expected:", item["expected_article"])
    print("Original:", item["question"])
    print("Rewritten:", rewritten)
    print("Original top 5:", original_articles, "| rank:", original_rank)
    print("Rewritten top 5:", rewritten_articles, "| rank:", rewritten_rank)
    print("Combined top 5:", combined_articles, "| rank:", combined_rank)
    print()


def metrics(ranks):
    recall_1 = sum(1 for rank in ranks if rank == 1) / len(ranks)
    recall_5 = sum(1 for rank in ranks if rank is not None) / len(ranks)
    mrr = sum(1 / rank for rank in ranks if rank is not None) / len(ranks)
    return round(recall_1, 3), round(recall_5, 3), round(mrr, 3)


print("Original  Recall@1, Recall@5, MRR:", metrics(original_ranks))
print("Rewritten Recall@1, Recall@5, MRR:", metrics(rewritten_ranks))
print("Combined  Recall@1, Recall@5, MRR:", metrics(combined_ranks))