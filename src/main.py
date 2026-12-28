import json
import os
import re
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI
from google import genai
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


load_dotenv()

chunks_path = Path("data/processed/chunks_all.jsonl")
embeddings_path = Path("data/processed/embeddings_all.npz")

chunks = [
    json.loads(line)
    for line in chunks_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

embedding_data = np.load(embeddings_path)
arabic_embeddings = embedding_data["arabic_embeddings"]
english_embeddings = embedding_data["english_embeddings"]

embedding_model = SentenceTransformer("intfloat/multilingual-e5-small")
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def tokenize_arabic(text):
    text = re.sub(r"[\u064b-\u0652]", "", text)
    text = text.replace("إ", "ا").replace("أ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


def tokenize_english(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


arabic_bm25 = BM25Okapi([
    tokenize_arabic(chunk["text_ar"]) for chunk in chunks
])
english_bm25 = BM25Okapi([
    tokenize_english(chunk["text_en"]) for chunk in chunks
])

app = FastAPI(title="Sanad AI")


class AskRequest(BaseModel):
    question: str = Field(min_length=3)


def hybrid_ranking(question, language):
    if language == "ar":
        bm25_scores = arabic_bm25.get_scores(tokenize_arabic(question))
        chunk_embeddings = arabic_embeddings
    else:
        bm25_scores = english_bm25.get_scores(tokenize_english(question))
        chunk_embeddings = english_embeddings

    question_embedding = embedding_model.encode(
        [f"query: {question}"],
        normalize_embeddings=True,
    )[0]
    embedding_scores = chunk_embeddings @ question_embedding

    bm25_ranking = list(np.argsort(bm25_scores)[::-1][:20])
    embedding_ranking = list(np.argsort(embedding_scores)[::-1][:20])

    fused_scores = {}
    for rank, index in enumerate(bm25_ranking, start=1):
        fused_scores[index] = fused_scores.get(index, 0) + 1 / (5 + rank)
    for rank, index in enumerate(embedding_ranking, start=1):
        fused_scores[index] = (
            fused_scores.get(index, 0) + 2 / (5 + rank)
        )

    return sorted(
        fused_scores,
        key=lambda index: fused_scores[index],
        reverse=True,
    )


def combine_rankings(rankings):
    fused_scores = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking[:20], start=1):
            fused_scores[index] = (
                fused_scores.get(index, 0) + 1 / (5 + rank)
            )
    return sorted(
        fused_scores,
        key=lambda index: fused_scores[index],
        reverse=True,
    )


def generate_arabic_variants(question):
    prompt = f"""
حوّل السؤال التالي إلى 3 أسئلة مختلفة بالفصحى القانونية.
كل سؤال في سطر مستقل.
حافظ على المعنى نفسه في الأسئلة الثلاثة.
استخدم مصطلحات قانونية مختلفة في كل صياغة إن أمكن.
لا تكتب شرحًا ولا إجابة ولا ترقيمًا.

السؤال:
{question}
"""
    response = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    lines = [
        line.strip(" -•\t")
        for line in response.text.splitlines()
        if line.strip()
    ]
    return lines[:3]


def retrieve(question, language, top_k=5):
    if language == "ar":
        variants = generate_arabic_variants(question)
        search_queries = [question] + variants
        rankings = [
            hybrid_ranking(search_query, language)
            for search_query in search_queries
        ]
        best_indexes = combine_rankings(rankings)[:top_k]
    else:
        search_queries = [question]
        best_indexes = hybrid_ranking(question, language)[:top_k]

    evidence = [chunks[index] for index in best_indexes]
    return evidence, search_queries


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks": len(chunks),
        "corpus_version": "v1-all-1149-clean",
    }


@app.post("/ask")
def ask(request: AskRequest):
    total_start = time.time()
    question = request.question.strip()
    language = "ar" if re.search(r"[\u0600-\u06ff]", question) else "en"

    retrieval_start = time.time()
    evidence, search_queries = retrieve(question, language)
    retrieval_seconds = time.time() - retrieval_start

    if language == "ar":
        evidence_text = "\n\n".join(
            f"المادة {chunk['article_number']} "
            f"(صفحة PDF {chunk['pdf_page_start']}):\n{chunk['text_ar']}"
            for chunk in evidence
        )
        prompt = f"""
أنت مساعد بحث في القانون المدني المصري.
أجب عن السؤال باستخدام الأدلة التالية فقط.
اذكر رقم المادة وصفحة PDF بعد كل معلومة مهمة.
إذا لم تكن الأدلة كافية، قل فقط:
لا توجد إجابة كافية في المواد المتاحة حاليًا.
لا تقدم نصيحة قانونية شخصية.

السؤال:
{question}

الأدلة:
{evidence_text}
"""
    else:
        evidence_text = "\n\n".join(
            f"Article {chunk['article_number']} "
            f"(PDF page {chunk['pdf_page_start']}):\n{chunk['text_en']}"
            for chunk in evidence
        )
        prompt = f"""
You are a research assistant for the Egyptian Civil Code.
Answer the question using only the evidence below.
Cite the article number and PDF page after every important claim.
If the evidence is insufficient, say only:
There is not enough information in the available articles.
Do not provide personalized legal advice.

Question:
{question}

Evidence:
{evidence_text}
"""

    generation_start = time.time()
    response = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    generation_seconds = time.time() - generation_start

    return {
        "answer": response.text,
        "language": language,
        "search_queries": search_queries,
        "sources": [
            {
                "article_number": chunk["article_number"],
                "pdf_page_start": chunk["pdf_page_start"],
                "pdf_page_end": chunk["pdf_page_end"],
            }
            for chunk in evidence
        ],
        "retrieval_seconds": round(retrieval_seconds, 2),
        "generation_seconds": round(generation_seconds, 2),
        "total_seconds": round(time.time() - total_start, 2),
    }