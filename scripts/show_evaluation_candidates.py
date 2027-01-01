import json
from pathlib import Path


CANDIDATE_ARTICLES = [
    25,
    125,
    175,
    225,
    275,
    325,
    375,
    425,
    475,
    525,
    575,
    625,
    675,
    725,
    775,
    825,
    875,
    925,
    975,
    1025,
    1075,
    1125,
]

CHUNKS_PATH = Path("data/processed/chunks_all.jsonl")
OUTPUT_PATH = Path("reports/evaluation_candidates.txt")


def shorten(text: str, limit: int = 700) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def main() -> None:
    chunks = {}

    with CHUNKS_PATH.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            chunk = json.loads(line)
            chunks[chunk["article_number"]] = chunk

    lines = []

    for article_number in CANDIDATE_ARTICLES:
        chunk = chunks.get(article_number)

        lines.append("=" * 80)
        if chunk is None:
            lines.append(f"Article {article_number}: NOT FOUND IN SEARCH CHUNKS")
            lines.append("")
            continue

        lines.append(
            f"Article {article_number} | "
            f"PDF pages {chunk['pdf_page_start']}-{chunk['pdf_page_end']}"
        )
        lines.append("")
        lines.append("AR:")
        lines.append(shorten(chunk["text_ar"]))
        lines.append("")
        lines.append("EN:")
        lines.append(shorten(chunk["text_en"]))
        lines.append("")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n".join(lines), encoding="utf-8")

    print(f"Saved {len(CANDIDATE_ARTICLES)} candidate articles")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
