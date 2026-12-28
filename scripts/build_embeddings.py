import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


chunks = [
    json.loads(line)
    for line in Path("data/processed/chunks_100.jsonl")
    .read_text(encoding="utf-8")
    .splitlines()
    if line.strip()
]

model = SentenceTransformer("intfloat/multilingual-e5-small")

embeddings_ar = model.encode(
    [f"passage: {chunk['text_ar']}" for chunk in chunks],
    normalize_embeddings=True,
    show_progress_bar=False,
)

embeddings_en = model.encode(
    [f"passage: {chunk['text_en']}" for chunk in chunks],
    normalize_embeddings=True,
    show_progress_bar=False,
)

output_path = Path("data/processed/embeddings_100.npz")
np.savez_compressed(
    output_path,
    embeddings_ar=embeddings_ar,
    embeddings_en=embeddings_en,
    article_numbers=np.array(
        [chunk["article_number"] for chunk in chunks]
    ),
)

print("Saved:", output_path)
print("Arabic embeddings:", embeddings_ar.shape)
print("English embeddings:", embeddings_en.shape)