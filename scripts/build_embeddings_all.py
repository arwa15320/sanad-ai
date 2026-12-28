import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


chunks_path = Path("data/processed/chunks_all.jsonl")
output_path = Path("data/processed/embeddings_all.npz")

chunks = [
    json.loads(line)
    for line in chunks_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

model = SentenceTransformer("intfloat/multilingual-e5-small")

arabic_texts = [f"passage: {chunk['text_ar']}" for chunk in chunks]
english_texts = [f"passage: {chunk['text_en']}" for chunk in chunks]

arabic_embeddings = model.encode(
    arabic_texts,
    normalize_embeddings=True,
    show_progress_bar=True,
)
english_embeddings = model.encode(
    english_texts,
    normalize_embeddings=True,
    show_progress_bar=True,
)

np.savez(
    output_path,
    arabic_embeddings=arabic_embeddings,
    english_embeddings=english_embeddings,
)

print("Saved embeddings to", output_path)
print("Chunks:", len(chunks))
print("Arabic embeddings shape:", arabic_embeddings.shape)
print("English embeddings shape:", english_embeddings.shape)