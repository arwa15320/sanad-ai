import json
import re
from pathlib import Path

import pdfplumber


pdf_path = Path("data/raw/egyptian-civil-code.pdf")
output_path = Path("data/processed/articles_sample.jsonl")
pages_to_extract = range(4)

arabic_digits = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

section_headings = {
    "-٢ تطبيق القانون",
    "تنازع القوانين من حيث الزمان",
    "تنازع القوانين من حيث المكان",
}


def rebuild_arabic_word(word, page_chars):
    if any(char.isdigit() for char in word["text"]):
        return word["text"]

    word_chars = [
        char for char in page_chars
        if abs(char["top"] - word["top"]) < 2
        and char["x0"] >= word["x0"] - 1
        and char["x1"] <= word["x1"] + 1
    ]

    word_chars = sorted(
        word_chars,
        key=lambda char: char["x0"],
        reverse=True,
    )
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
    for page_index in pages_to_extract:
        page = pdf.pages[page_index]
        words = page.extract_words()
        middle_x = page.width / 2

        arabic_words = []
        english_words = []

        for word in words:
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
    started = False

    for page_number, lines in arabic_pages.items():
        for line in lines:
            if "القانون والحق" in line:
                started = True
                continue

            if not started:
                continue

            match = re.match(r"^مادة[\s()]*([٠-٩]+)", line)
            if match:
                current_number = int(match.group(1).translate(arabic_digits))

                if current_number > 20:
                    return articles

                articles[current_number] = {
                    "page_start": page_number,
                    "page_end": page_number,
                    "lines": [],
                }
                continue

            if current_number and line not in section_headings:
                articles[current_number]["lines"].append(line)
                articles[current_number]["page_end"] = page_number

    return articles


def parse_english_articles():
    articles = {}
    current_number = None

    for page_number, lines in english_pages.items():
        for line in lines:
            match = re.match(r"^Article\s+(\d+)\b\s*(.*)", line)

            if match:
                current_number = int(match.group(1))

                if current_number > 20:
                    return articles

                first_line = match.group(2).strip()
                articles[current_number] = {
                    "page_start": page_number,
                    "page_end": page_number,
                    "lines": [first_line] if first_line else [],
                }
                continue

            if current_number:
                articles[current_number]["lines"].append(line)
                articles[current_number]["page_end"] = page_number

    return articles


arabic_articles = parse_arabic_articles()
english_articles = parse_english_articles()

records = []

for number in range(1, 21):
    arabic = arabic_articles[number]
    english = english_articles[number]

    record = {
        "article_number": number,
        "text_ar": clean_text(arabic["lines"]),
        "text_en": clean_text(english["lines"]),
        "pdf_page_start": arabic["page_start"],
        "pdf_page_end": arabic["page_end"],
        "status": "active",
        "corpus_version": "v0-sample-20",
    }
    records.append(record)

output_path.parent.mkdir(parents=True, exist_ok=True)

with output_path.open("w", encoding="utf-8") as file:
    for record in records:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

print("Saved", len(records), "articles to", output_path)
print()

for record in records:
    print(
        record["article_number"],
        "| pages",
        record["pdf_page_start"],
        "-",
        record["pdf_page_end"],
        "| starts:",
        record["text_ar"][:45],
        "| ends:",
        record["text_ar"][-45:],
    )