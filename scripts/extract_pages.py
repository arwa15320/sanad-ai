import re
from pathlib import Path

import pdfplumber


pdf_path = Path("data/raw/egyptian-civil-code.pdf")
pages_to_extract = range(4)  # first 4 pages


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


arabic_output = []
english_output = []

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

        arabic_lines = make_lines(arabic_words, page.chars, arabic=True)
        english_lines = make_lines(english_words, page.chars, arabic=False)

        arabic_output.append(f"\n--- PDF page {page_index + 1} ---")
        arabic_output.extend(arabic_lines)

        english_output.append(f"\n--- PDF page {page_index + 1} ---")
        english_output.extend(english_lines)

        print(
            f"Page {page_index + 1}:",
            "Arabic words =", len(arabic_words),
            "| English words =", len(english_words),
        )

Path("reports/pages1-4_ar.txt").write_text(
    "\n".join(arabic_output),
    encoding="utf-8",
)
Path("reports/pages1-4_en.txt").write_text(
    "\n".join(english_output),
    encoding="utf-8",
)

print("Saved reports/pages1-4_ar.txt")
print("Saved reports/pages1-4_en.txt")