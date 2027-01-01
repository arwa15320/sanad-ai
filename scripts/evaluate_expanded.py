import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


QUESTION_FILES = [
    Path("data/evaluation/questions.jsonl"),
    Path("data/evaluation/questions_expansion_1.jsonl"),
]
CHUNKS_PATH = Path("data/processed/chunks_all.jsonl")
EMBEDDINGS_PATH = Path("data/processed/embeddings_all.npz")
OUTPUT_PATH = Path("reports/evaluation_expanded_results.json")

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
RRF_K = 5
EMBEDDING_WEIGHT = 2
BM25_WEIGHT = 1
CANDIDATES_PER_METHOD = 20


def contains_arabic(text: str) -> bool:
    return any("\u0600" <= char <= "\u06ff" for char in text)


def tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[\u064b-\u0652]", "", text)
    text = text.replace("إ", "ا").replace("أ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return text.split()


def reciprocal_rank_fusion(rankings):
    scores = {}
    for ranking, weight in rankings:
        for rank, index in enumerate(ranking, start=1):
            scores[index] = scores.get(index, 0.0) + weight / (RRF_K + rank)
    return sorted(scores, key=scores.get, reverse=True)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def expected_articles(row: dict) -> list[int]:
    if row.get("expected_articles"):
        return [int(article) for article in row["expected_articles"]]
    if row.get("expected_article") is not None:
        return [int(row["expected_article"])]
    return []


def normalize_type(row: dict) -> str:
    question_type = str(row.get("type", "unknown")).lower()
    aliases = {
        "formal": "formal_ar",
        "formal_arabic": "formal_ar",
        "arabic": "formal_ar",
        "egyptian": "dialect",
        "egyptian_dialect": "dialect",
        "en": "english",
        "out": "out_of_scope",
        "out-of-scope": "out_of_scope",
    }
    return aliases.get(question_type, question_type)


def metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"count": 0, "recall_at_1": 0, "recall_at_5": 0, "mrr": 0}

    return {
        "count": len(rows),
        "recall_at_1": round(
            sum(row["rank"] == 1 for row in rows) / len(rows), 3
        ),
        "recall_at_5": round(
            sum(row["rank"] is not None and row["rank"] <= 5 for row in rows)
            / len(rows),
            3,
        ),
        "mrr": round(
            sum(1 / row["rank"] if row["rank"] else 0 for row in rows)
            / len(rows),
            3,
        ),
    }


def main() -> None:
    questions = []
    for path in QUESTION_FILES:
        if not path.exists():
            raise FileNotFoundError(f"Missing question file: {path}")
        questions.extend(load_jsonl(path))

    chunks = load_jsonl(CHUNKS_PATH)
    article_numbers = [chunk["article_number"] for chunk in chunks]

    embedding_data = np.load(EMBEDDINGS_PATH)
    keys = list(embedding_data.files)
    ar_key = next((key for key in keys if "ar" in key.lower()), keys[0])
    en_key = next(
        (key for key in keys if "en" in key.lower() and key != ar_key),
        keys[1],
    )
    embeddings = {
        "ar": embedding_data[ar_key],
        "en": embedding_data[en_key],
    }

    bm25 = {
        "ar": BM25Okapi([tokenize(chunk["text_ar"]) for chunk in chunks]),
        "en": BM25Okapi([tokenize(chunk["text_en"]) for chunk in chunks]),
    }

    model = SentenceTransformer(EMBEDDING_MODEL)
    results = []

    for row in questions:
        question = row["question"]
        language = row.get("language") or (
            "ar" if contains_arabic(question) else "en"
        )
        expected = expected_articles(row)

        bm25_scores = bm25[language].get_scores(tokenize(question))
        bm25_ranking = np.argsort(-bm25_scores)[
            :CANDIDATES_PER_METHOD
        ].tolist()

        query_embedding = model.encode(
            f"query: {question}",
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        embedding_scores = embeddings[language] @ query_embedding
        embedding_ranking = np.argsort(-embedding_scores)[
            :CANDIDATES_PER_METHOD
        ].tolist()

        ranked_indices = reciprocal_rank_fusion(
            [
                (bm25_ranking, BM25_WEIGHT),
                (embedding_ranking, EMBEDDING_WEIGHT),
            ]
        )
        ranked_articles = [article_numbers[index] for index in ranked_indices]

        rank = None
        for position, article in enumerate(ranked_articles, start=1):
            if article in expected:
                rank = position
                break

        results.append(
            {
                "id": row.get("id"),
                "type": normalize_type(row),
                "language": language,
                "question": question,
                "expected_articles": expected,
                "rank": rank,
                "top_5": ranked_articles[:5],
                "answerable": bool(expected),
            }
        )

    in_scope = [row for row in results if row["answerable"]]
    by_type = defaultdict(list)
    for row in in_scope:
        by_type[row["type"]].append(row)

    report = {
        "method": "single-query hybrid BM25 + E5, RRF k=5, embedding weight=2",
        "total_questions": len(results),
        "in_scope_questions": len(in_scope),
        "out_of_scope_questions": len(results) - len(in_scope),
        "overall": metrics(in_scope),
        "by_type": {
            question_type: metrics(rows)
            for question_type, rows in sorted(by_type.items())
        },
        "misses_top_5": [
            row
            for row in in_scope
            if row["rank"] is None or row["rank"] > 5
        ],
        "results": results,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Total questions: {report['total_questions']}")
    print(f"In-scope questions: {report['in_scope_questions']}")
    print(f"Out-of-scope questions: {report['out_of_scope_questions']}")
    print()
    print("Overall:")
    print(report["overall"])
    print()
    print("By type:")
    for question_type, values in report["by_type"].items():
        print(question_type, values)
    print()
    print("Misses outside top 5:")
    if not report["misses_top_5"]:
        print("None")
    for row in report["misses_top_5"]:
        print(
            row["id"],
            "| type:",
            row["type"],
            "| expected:",
            row["expected_articles"],
            "| rank:",
            row["rank"],
            "| top5:",
            row["top_5"],
        )
    print()
    print(f"Saved detailed results to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
