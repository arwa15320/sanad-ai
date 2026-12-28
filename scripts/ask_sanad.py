import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


start_total = time.time()
load_dotenv()

chunks = [
    json.loads(line)
    for line in Path("data/processed/chunks_100.jsonl")
    .read_text(encoding="utf-8")
    .splitlines()
    if line.strip()
]

question = " ".join(sys.argv[1:]).strip()
if not question:
    question = input("Question: ").strip()

is_arabic = bool(re.search(r"[\u0600-\u06ff]", question))
text_field = "text_ar" if is_arabic else "text_en"


def tokenize(text):
    text = text.lower()
    text = re.sub(r"[\u064b-\u0652]", "", text)
    text = text.replace("إ", "ا").replace("أ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


start_retrieval = time.time()

bm25 = BM25Okapi([tokenize(chunk[text_field]) for chunk in chunks])
bm25_ranking = np.argsort(bm25.get_scores(tokenize(question)))[::-1]

cache = np.load("data/processed/embeddings_100.npz")
chunk_embeddings = cache[
    "embeddings_ar" if is_arabic else "embeddings_en"
]

embedding_model = SentenceTransformer("intfloat/multilingual-e5-small")
question_embedding = embedding_model.encode(
    [f"query: {question}"],
    normalize_embeddings=True,
    show_progress_bar=False,
)[0]
embedding_ranking = np.argsort(chunk_embeddings @ question_embedding)[::-1]

scores = np.zeros(len(chunks))

for rank, index in enumerate(bm25_ranking[:20], start=1):
    scores[index] += 1 / (5 + rank)

for rank, index in enumerate(embedding_ranking[:20], start=1):
    scores[index] += 2 / (5 + rank)

top_indexes = np.argsort(scores)[::-1][:5]
evidence = [chunks[index] for index in top_indexes]
retrieval_seconds = time.time() - start_retrieval

evidence_text = "\n\n".join(
    f"[Article {chunk['article_number']}, PDF page {chunk['pdf_page_start']}]\n"
    f"{chunk[text_field]}"
    for chunk in evidence
)

if is_arabic:
    prompt = f"""
أنت مساعد بحث قانوني. أجب عن السؤال باستخدام الأدلة التالية فقط.
لا تستخدم أي معلومة من خارج الأدلة.
اذكر رقم المادة ورقم الصفحة بعد كل معلومة مهمة.
إذا كانت الأدلة غير كافية، قل فقط:
"لا توجد إجابة كافية في المواد المتاحة حاليًا."
لا تقدم استشارة قانونية شخصية.

السؤال:
{question}

الأدلة:
{evidence_text}
"""
else:
    prompt = f"""
You are a legal research assistant. Answer the question using only the evidence below.
Do not use outside knowledge.
Cite the article number and PDF page after every important claim.
If the evidence is insufficient, say only:
"There is not enough evidence in the currently available articles."
Do not provide personalized legal advice.

Question:
{question}

Evidence:
{evidence_text}
"""

start_generation = time.time()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt,
)
generation_seconds = time.time() - start_generation

print("\nRetrieved articles:")
for chunk in evidence:
    print(
        "- Article",
        chunk["article_number"],
        "| PDF page",
        chunk["pdf_page_start"],
    )

print("\nAnswer:\n")
print(response.text)
print(f"\nRetrieval time: {retrieval_seconds:.2f} seconds")
print(f"Generation time: {generation_seconds:.2f} seconds")
print(f"Total time: {time.time() - start_total:.2f} seconds")