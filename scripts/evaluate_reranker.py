import json
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from evaluate_expanded import (
    CHUNKS_PATH,
    EMBEDDING_MODEL,
    EMBEDDINGS_PATH,
    load_jsonl,
    metrics,
    reciprocal_rank_fusion,
    tokenize,
)
from evaluate_multi_query_expanded import find_rank, rank_one_query


MULTI_QUERY_REPORT = Path(
    "reports/evaluation_multi_query_expanded_results.json"
)
OUTPUT_PATH = Path("reports/evaluation_reranker_results.json")
RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
CANDIDATE_COUNT = 20


def main() -> None:
    if not MULTI_QUERY_REPORT.exists():
        raise FileNotFoundError(
            f"Missing multi-query report: {MULTI_QUERY_REPORT}"
        )

    multi_report = json.loads(
        MULTI_QUERY_REPORT.read_text(encoding="utf-8")
    )
    details = multi_report["details"]

    chunks = load_jsonl(CHUNKS_PATH)
    article_numbers = [chunk["article_number"] for chunk in chunks]

    embedding_data = np.load(EMBEDDINGS_PATH)
    keys = list(embedding_data.files)
    ar_key = next((key for key in keys if "ar" in key.lower()), keys[0])
    chunk_embeddings = embedding_data[ar_key]

    bm25 = BM25Okapi([tokenize(chunk["text_ar"]) for chunk in chunks])
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    reranker = CrossEncoder(RERANKER_MODEL)

    before_results = []
    after_results = []
    reranked_details = []

    for row in details:
        rankings = [
            (
                rank_one_query(
                    query, bm25, chunk_embeddings, embedding_model
                ),
                1.0,
            )
            for query in row["search_queries"]
        ]
        candidate_indices = reciprocal_rank_fusion(rankings)[
            :CANDIDATE_COUNT
        ]
        candidate_articles = [
            article_numbers[index] for index in candidate_indices
        ]
        before_rank = find_rank(
            candidate_articles, row["expected_articles"]
        )

        pairs = [
            (row["question"], chunks[index]["text_ar"])
            for index in candidate_indices
        ]

        start = time.perf_counter()
        scores = reranker.predict(pairs)
        rerank_seconds = round(time.perf_counter() - start, 3)

        reranked_order = np.argsort(-np.asarray(scores)).tolist()
        reranked_indices = [
            candidate_indices[position] for position in reranked_order
        ]
        reranked_articles = [
            article_numbers[index] for index in reranked_indices
        ]
        after_rank = find_rank(
            reranked_articles, row["expected_articles"]
        )

        before_results.append({"rank": before_rank})
        after_results.append({"rank": after_rank})
        reranked_details.append(
            {
                "id": row["id"],
                "question": row["question"],
                "expected_articles": row["expected_articles"],
                "before_rank_in_top_20": before_rank,
                "before_top_5": candidate_articles[:5],
                "after_rank": after_rank,
                "after_top_5": reranked_articles[:5],
                "rerank_seconds": rerank_seconds,
            }
        )

        print(
            row["id"],
            "| expected:",
            row["expected_articles"],
            "| before:",
            before_rank,
            "| after reranker:",
            after_rank,
            "| seconds:",
            rerank_seconds,
        )

    report = {
        "reranker_model": RERANKER_MODEL,
        "candidate_count": CANDIDATE_COUNT,
        "dialect_questions": len(details),
        "before_reranker_top_20": metrics(before_results),
        "after_reranker": metrics(after_results),
        "average_rerank_seconds": round(
            sum(row["rerank_seconds"] for row in reranked_details)
            / len(reranked_details),
            3,
        ),
        "details": reranked_details,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print()
    print("Before reranker:", report["before_reranker_top_20"])
    print("After reranker:", report["after_reranker"])
    print("Average rerank seconds:", report["average_rerank_seconds"])
    print()
    print("Misses outside top 5 after reranker:")
    misses = [
        row
        for row in reranked_details
        if row["after_rank"] is None or row["after_rank"] > 5
    ]
    if not misses:
        print("None")
    for row in misses:
        print(
            row["id"],
            "| expected:",
            row["expected_articles"],
            "| rank:",
            row["after_rank"],
            "| top5:",
            row["after_top_5"],
        )
    print()
    print(f"Saved detailed results to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
