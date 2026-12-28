from pathlib import Path

import pdfplumber


pdf_path = Path("data/raw/egyptian-civil-code.pdf")

with pdfplumber.open(pdf_path) as pdf:
    page = pdf.pages[0]
    words = page.extract_words()

    print("Page width:", page.width)
    print("Page height:", page.height)
    print("Middle x:", page.width / 2)
    print("Number of words:", len(words))
    print()

    for word in words[:30]:
        print(
            word["text"],
            "| x0 =", round(word["x0"], 1),
            "| x1 =", round(word["x1"], 1),
            "| top =", round(word["top"], 1),
        )