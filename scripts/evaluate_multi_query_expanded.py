import json
import os
import re
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from evaluate_expanded import (
    CANDIDATES_PER_METHOD,
    CHUNKS_PATH,
    EMBEDDING_MODEL,
    EMBEDDINGS_PATH,
    QUESTION_FILES,
    expected_articles,
    load_jsonl,
    metrics,
    normalize_type,
    reciprocal_rank_fusion,
    tokenize,
)


OUTPUT_PATH = Path("reports/evaluation_multi_query_expanded_results.json")
CACHE_PATH = Path("reports/multi_query_variants_cache.json")
GENERATION_MODEL = "gemini-3.5-flash-lite"


def generate_variants(client, question: str) -> list[str]:
    prompt = f"""
حوّل السؤال التالي إلى 3 أسئلة قانونية مختلفة بالعربية الفصحى.
حافظ على نفس المعنى، واستخدم مصطلحات قانونية مختلفة إن أمكن.
اكتب كل سؤال في سطر مستقل.
لا تكتب ترقيمًا ولا شرحًا ولا إجابة.

السؤال:
{question}
""".strip()

    for attempt in range(5):
        try:
            response = client.models.generate_content(
                model=GENERATION_MODEL,
                contents=prompt,
            )
            break
        except Exception as error:
            if "429" not in str(error) or attempt == 4:
                raise
            wait_seconds = 15 * (attempt + 1)
            print(f"Gemini rate limit. Waiting {wait_seconds} seconds...")
            time.sleep(wait_seconds)

    variants = []
    for line in (response.text or "").splitlines():
        cleaned = re.sub(r"^\s*[-*\d.)]+\s*", "", line).strip()
        if cleaned and cleaned != question and cleaned not in variants:
            variants.append(cleaned)

    return variants[:3]


def rank_one_query(query, bm25, chunk_embeddings, model):
    bm25_scores = bm25.get_scores(tokenize(query))
    bm25_ranking = np.argsort(-bm25_scores)[:CANDIDATES_PER_METHOD].tolist()

    query_embedding = model.encode(
        f"query: {query}",
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    embedding_scores = chunk_embeddings @ query_embedding
    embedding_ranking = np.argsort(-embedding_scores)[
        :CANDIDATES_PER_METHOD
    ].tolist()

    return reciprocal_rank_fusion(
        [(bm25_ranking, 1), (embedding_ranking, 2)]
    )


def find_rank(ranked_articles, expected):
    for position, article in enumerate(ranked_articles, start=1):
        if article in expected:
            return position
    return None


def main() -> None:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing from .env")

    questions = []
    for path in QUESTION_FILES:
        questions.extend(load_jsonl(path))

    dialect_questions = [
        row
        for row in questions
        if normalize_type(row) == "dialect" and expected_articles(row)
    ]

    chunks = load_jsonl(CHUNKS_PATH)
    article_numbers = [chunk["article_number"] for chunk in chunks]

    embedding_data = np.load(EMBEDDINGS_PATH)
    keys = list(embedding_data.files)
    ar_key = next((key for key in keys if "ar" in key.lower()), keys[0])
    chunk_embeddings = embedding_data[ar_key]

    bm25 = BM25Okapi([tokenize(chunk["text_ar"]) for chunk in chunks])
    model = SentenceTransformer(EMBEDDING_MODEL)
    client = genai.Client(api_key=api_key)

    baseline_results = []
    multi_results = []
    details = []

    if CACHE_PATH.exists():
        variants_cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    else:
        variants_cache = {}

    for row in dialect_questions:
        question = row["question"]
        expected = expected_articles(row)

        baseline_indices = rank_one_query(
            question, bm25, chunk_embeddings, model
        )
        baseline_articles = [
            article_numbers[index] for index in baseline_indices
        ]
        baseline_rank = find_rank(baseline_articles, expected)

        start = time.perf_counter()
        cache_key = f"{row.get('id')}::{question}"
        if cache_key in variants_cache:
            variants = variants_cache[cache_key]
        else:
            variants = generate_variants(client, question)
            variants_cache[cache_key] = variants
            CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            CACHE_PATH.write_text(
                json.dumps(variants_cache, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            # Free tier allows 15 requests/minute for this model.
            time.sleep(5)
        search_queries = [question, *variants]
        rankings = [
            (
                rank_one_query(query, bm25, chunk_embeddings, model),
                1.0,
            )
            for query in search_queries
        ]
        multi_indices = reciprocal_rank_fusion(rankings)
        multi_articles = [article_numbers[index] for index in multi_indices]
        multi_rank = find_rank(multi_articles, expected)
        seconds = round(time.perf_counter() - start, 2)

        baseline_results.append({"rank": baseline_rank})
        multi_results.append({"rank": multi_rank})
        details.append(
            {
                "id": row.get("id"),
                "question": question,
                "expected_articles": expected,
                "search_queries": search_queries,
                "baseline_rank": baseline_rank,
                "baseline_top_5": baseline_articles[:5],
                "multi_query_rank": multi_rank,
                "multi_query_top_5": multi_articles[:5],
                "seconds": seconds,
            }
        )

        print(
            row.get("id"),
            "| expected:",
            expected,
            "| baseline rank:",
            baseline_rank,
            "| multi-query rank:",
            multi_rank,
            "| seconds:",
            seconds,
        )

    report = {
        "method": "dialect original + 3 Gemini formal variants",
        "dialect_questions": len(dialect_questions),
        "baseline": metrics(baseline_results),
        "multi_query": metrics(multi_results),
        "details": details,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print()
    print("Baseline:", report["baseline"])
    print("Multi-query:", report["multi_query"])
    print()
    print("Multi-query misses outside top 5:")
    misses = [
        row
        for row in details
        if row["multi_query_rank"] is None or row["multi_query_rank"] > 5
    ]
    if not misses:
        print("None")
    for row in misses:
        print(
            row["id"],
            "| expected:",
            row["expected_articles"],
            "| rank:",
            row["multi_query_rank"],
            "| top5:",
            row["multi_query_top_5"],
        )
    print()
    print(f"Saved detailed results to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
