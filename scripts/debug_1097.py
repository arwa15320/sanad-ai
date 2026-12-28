import re

import pdfplumber


pdf_path = "data/raw/egyptian-civil-code.pdf"

with pdfplumber.open(pdf_path) as pdf:
    for page_number in range(158, 162):
        page = pdf.pages[page_number - 1]
        words = page.extract_words(extra_attrs=["fontname"])
        arabic_words = [
            word for word in words
            if re.search(r"[\u0600-\u06ff]", word["text"])
            or word["x0"] >= page.width / 2
        ]

        print()
        print("=== PDF page", page_number, "===")

        for word in sorted(arabic_words, key=lambda word: (word["top"], -word["x0"])):
            if "١٠٩" in word["text"] or "ةدام" in word["text"]:
                print(
                    round(word["top"], 1),
                    round(word["x0"], 1),
                    word["fontname"],
                    word["text"],
                )