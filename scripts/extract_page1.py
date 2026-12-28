from collections import defaultdict
from pathlib import Path

import pdfplumber


pdf_path = Path("data/raw/egyptian-civil-code.pdf")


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
    grouped = defaultdict(list)

    for word in words:
        line_key = round(word["top"])
        grouped[line_key].append(word)

    lines = []
    for line_key in sorted(grouped):
        line_words = sorted(
            grouped[line_key],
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


with pdfplumber.open(pdf_path) as pdf:
    page = pdf.pages[0]
    words = page.extract_words()
    middle_x = page.width / 2

    english_words = [word for word in words if word["x1"] <= middle_x]
    arabic_words = [word for word in words if word["x0"] >= middle_x]
    crossing_words = [
        word for word in words
        if word["x0"] < middle_x < word["x1"]
    ]

    english_lines = make_lines(english_words, page.chars, arabic=False)
    arabic_lines = make_lines(arabic_words, page.chars, arabic=True)

Path("reports/page1_en.txt").write_text(
    "\n".join(english_lines),
    encoding="utf-8",
)
Path("reports/page1_ar.txt").write_text(
    "\n".join(arabic_lines),
    encoding="utf-8",
)

print("English words:", len(english_words))
print("Arabic words:", len(arabic_words))
print("Crossing words:", len(crossing_words))
print("Saved reports/page1_en.txt")
print("Saved reports/page1_ar.txt")