import json
import re
from pathlib import Path

import pdfplumber


pdf_path = Path("data/raw/egyptian-civil-code.pdf")
output_path = Path("data/processed/articles_301_500.jsonl")

start_article = 301
end_article = 500
first_page = 39
last_page = 65
needs_review = set()
repealed_start = 389
repealed_end = 417
repealed_page = 53

arabic_digits = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def rebuild_arabic_word(word, page_chars):
    if any(char.isdigit() for char in word["text"]):
        return word["text"]

    word_chars = [
        char for char in page_chars
        if abs(char["top"] - word["top"]) < 2
        and char["x0"] >= word["x0"] - 1
        and char["x1"] <= word["x1"] + 1
    ]
    word_chars = sorted(word_chars, key=lambda char: char["x0"], reverse=True)
    return "".join(char["text"] for char in word_chars)


def make_lines(words, page_chars, arabic=False):
    groups = []
    for word in sorted(words, key=lambda word: word["top"]):
        if groups and abs(word["top"] - groups[-1][0]) <= 3:
            groups[-1][1].append(word)
        else:
            groups.append([word["top"], [word]])

    lines = []
    for _, line_words in groups:
        line_words = sorted(
            line_words,
            key=lambda word: word["x0"],
            reverse=arabic,
        )
        if arabic:
            text = " ".join(
                rebuild_arabic_word(word, page_chars)
                for word in line_words
            )
        else:
            text = " ".join(word["text"] for word in line_words)
        lines.append(text)
    return lines


def clean_text(lines):
    text = " ".join(lines)
    text = re.sub(r"\s+", " ", text)
    text = text.replace(" .", ".").replace(" ،", "،")
    return text.strip()


arabic_pages = {}
english_pages = {}

with pdfplumber.open(pdf_path) as pdf:
    for page_index in range(first_page - 1, last_page):
        page = pdf.pages[page_index]
        words = page.extract_words(extra_attrs=["fontname"])
        middle_x = page.width / 2

        arabic_words = []
        english_words = []
        for word in words:
            # Section and chapter headings are bold in this PDF.
            if "Bold" in word.get("fontname", ""):
                continue

            has_arabic = re.search(r"[\u0600-\u06ff]", word["text"])
            if has_arabic or word["x0"] >= middle_x:
                arabic_words.append(word)
            elif word["x1"] <= middle_x:
                english_words.append(word)

        arabic_pages[page_index + 1] = make_lines(
            arabic_words, page.chars, arabic=True
        )
        english_pages[page_index + 1] = make_lines(
            english_words, page.chars, arabic=False
        )


def parse_arabic_articles():
    articles = {}
    current_number = None
    expected_number = start_article

    for page_number, lines in arabic_pages.items():
        for line in lines:
            match = re.match(r"^مادة[\s()]*([٠-٩]+)", line)
            if match:
                number = int(match.group(1).translate(arabic_digits))
                if number == end_article + 1 and current_number == end_article:
                    return articles
                if number == repealed_end + 1 and expected_number == repealed_start:
                    expected_number = number
                if number == expected_number:
                    current_number = number
                    expected_number += 1
                    articles[current_number] = {
                        "page_start": page_number,
                        "page_end": page_number,
                        "lines": [],
                    }
                    continue

            if line == "المواد من ٣٨٩ إلى ٤١٧ ملغاة":
                continue
            if current_number is not None:
                articles[current_number]["lines"].append(line)
                articles[current_number]["page_end"] = page_number

    return articles


def parse_english_articles():
    articles = {}
    current_number = None
    expected_number = start_article

    for page_number, lines in english_pages.items():
        for line in lines:
            match = re.match(r"^A?rticle\s+(\d+)\b\s*(.*)", line)
            if match:
                number = int(match.group(1))
                if number == end_article + 1 and current_number == end_article:
                    return articles
                if number == repealed_end + 1 and expected_number == repealed_start:
                    expected_number = number
                if number == expected_number:
                    current_number = number
                    expected_number += 1
                    first_line = match.group(2).strip()
                    articles[current_number] = {
                        "page_start": page_number,
                        "page_end": page_number,
                        "lines": [first_line] if first_line else [],
                    }
                    continue

            if current_number is not None:
                articles[current_number]["lines"].append(line)
                articles[current_number]["page_end"] = page_number

    return articles


arabic_articles = parse_arabic_articles()
english_articles = parse_english_articles()

records = []
for number in range(start_article, end_article + 1):
    arabic = arabic_articles.get(number, {})
    english = english_articles.get(number, {})
    repealed = repealed_start <= number <= repealed_end
    records.append({
        "article_number": number,
        "text_ar": (
            "المواد من ٣٨٩ إلى ٤١٧ ملغاة."
            if repealed else clean_text(arabic.get("lines", []))
        ),
        "text_en": (
            "Articles 389-417 repealed."
            if repealed else clean_text(english.get("lines", []))
        ),
        "pdf_page_start": repealed_page if repealed else arabic.get("page_start"),
        "pdf_page_end": repealed_page if repealed else arabic.get("page_end"),
        "status": (
            "repealed" if repealed
            else "needs_review" if number in needs_review
            else "active"
        ),
        "corpus_version": "v0-articles-301-500",
    })

output_path.parent.mkdir(parents=True, exist_ok=True)
with output_path.open("w", encoding="utf-8") as file:
    for record in records:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

missing_arabic = [r["article_number"] for r in records if not r["text_ar"]]
missing_english = [r["article_number"] for r in records if not r["text_en"]]
short_arabic = [
    r["article_number"] for r in records
    if 0 < len(r["text_ar"].split()) < 8
]
long_arabic = [
    r["article_number"] for r in records
    if len(r["text_ar"].split()) > 220
]

print("Saved", len(records), "articles to", output_path)
print("Arabic articles found:", len(arabic_articles))
print("English articles found:", len(english_articles))
print("Missing Arabic:", missing_arabic)
print("Missing English:", missing_english)
print("Short Arabic:", short_arabic)
print("Long Arabic:", long_arabic)
print("Needs review:", sorted(needs_review))
print("Repealed:", repealed_start, "-", repealed_end)
print()

for number in [301, 388, 389, 417, 418, 450, 500]:
    record = records[number - start_article]
    print(number, "| AR ends:", record["text_ar"][-90:])
    print(number, "| EN ends:", record["text_en"][-90:])