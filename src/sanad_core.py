import json
import re
import time
from pathlib import Path

import numpy as np
from google import genai
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent.parent
CHUNKS_PATH = BASE_DIR / "data" / "processed" / "chunks_all.jsonl"
EMBEDDINGS_PATH = BASE_DIR / "data" / "processed" / "embeddings_all.npz"

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
GENERATION_MODEL = "gemini-3.5-flash-lite"

RRF_K = 5
EMBEDDING_WEIGHT = 2
BM25_WEIGHT = 1
CANDIDATES_PER_METHOD = 20
EVIDENCE_COUNT = 5


def contains_arabic(text: str) -> bool:
    return any("\u0600" <= char <= "\u06ff" for char in text)


def tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[\u064b-\u0652]", "", text)
    text = text.replace("إ", "ا").replace("أ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return text.split()


def reciprocal_rank_fusion(
    rankings: list[tuple[list[int], float]],
) -> list[int]:
    scores: dict[int, float] = {}

    for ranking, weight in rankings:
        for rank, index in enumerate(ranking, start=1):
            scores[index] = scores.get(index, 0.0) + weight / (RRF_K + rank)

    return sorted(scores, key=scores.get, reverse=True)


class SanadEngine:
    def __init__(self, gemini_api_key: str):
        if not gemini_api_key:
            raise ValueError("GEMINI_API_KEY is missing.")

        self.client = genai.Client(api_key=gemini_api_key)

        with CHUNKS_PATH.open(encoding="utf-8") as file:
            self.chunks = [json.loads(line) for line in file if line.strip()]

        embeddings = np.load(EMBEDDINGS_PATH)
        keys = list(embeddings.files)
        ar_key = next((key for key in keys if "ar" in key.lower()), keys[0])
        en_key = next(
            (key for key in keys if "en" in key.lower() and key != ar_key),
            keys[1],
        )
        self.embeddings_ar = embeddings[ar_key]
        self.embeddings_en = embeddings[en_key]

        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)

        self.bm25_ar = BM25Okapi(
            [tokenize(chunk["text_ar"]) for chunk in self.chunks]
        )
        self.bm25_en = BM25Okapi(
            [tokenize(chunk["text_en"]) for chunk in self.chunks]
        )

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    def _generate_arabic_variants(self, question: str) -> list[str]:
        prompt = f"""
حوّل السؤال التالي إلى 3 أسئلة قانونية مختلفة بالعربية الفصحى.
حافظ على نفس المعنى، واستخدم مصطلحات قانونية مختلفة إن أمكن.
اكتب كل سؤال في سطر مستقل.
لا تكتب ترقيمًا ولا شرحًا ولا إجابة.

السؤال:
{question}
""".strip()

        response = self.client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt,
        )

        variants = []
        for line in (response.text or "").splitlines():
            cleaned = re.sub(r"^\s*[-*\d.)]+\s*", "", line).strip()
            if cleaned and cleaned != question and cleaned not in variants:
                variants.append(cleaned)

        return variants[:3]

    def _rank_one_query(self, query: str, language: str) -> list[int]:
        if language == "ar":
            bm25 = self.bm25_ar
            chunk_embeddings = self.embeddings_ar
        else:
            bm25 = self.bm25_en
            chunk_embeddings = self.embeddings_en

        bm25_scores = bm25.get_scores(tokenize(query))
        bm25_ranking = np.argsort(-bm25_scores)[:CANDIDATES_PER_METHOD].tolist()

        query_embedding = self.embedding_model.encode(
            f"query: {query}",
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        embedding_scores = chunk_embeddings @ query_embedding
        embedding_ranking = (
            np.argsort(-embedding_scores)[:CANDIDATES_PER_METHOD].tolist()
        )

        return reciprocal_rank_fusion(
            [
                (bm25_ranking, BM25_WEIGHT),
                (embedding_ranking, EMBEDDING_WEIGHT),
            ]
        )

    def _retrieve(
        self, question: str, language: str
    ) -> tuple[list[dict], list[str]]:
        if language == "ar":
            variants = self._generate_arabic_variants(question)
            search_queries = [question, *variants]
        else:
            search_queries = [question]

        rankings = [
            (self._rank_one_query(query, language), 1.0)
            for query in search_queries
        ]
        ranked_indices = reciprocal_rank_fusion(rankings)
        evidence = [
            self.chunks[index] for index in ranked_indices[:EVIDENCE_COUNT]
        ]

        return evidence, search_queries

    def _generate_answer(
        self, question: str, language: str, evidence: list[dict]
    ) -> str:
        if language == "ar":
            evidence_text = "\n\n".join(
                (
                    f"المادة {chunk['article_number']} "
                    f"(صفحة PDF {chunk['pdf_page_start']}):\n"
                    f"{chunk['text_ar']}"
                )
                for chunk in evidence
            )
            prompt = f"""
أنت مساعد بحث في مواد القانون المدني المصري.

أجب عن السؤال باستخدام الأدلة التالية فقط.
لا تستخدم أي معلومة من خارج الأدلة.
اذكر رقم المادة وصفحة الـ PDF بعد كل معلومة مهمة.
إذا كانت الأدلة غير كافية للإجابة، اكتب فقط:
لا توجد إجابة كافية في المواد المتاحة حاليًا.
لا تقدم استشارة قانونية شخصية.

السؤال:
{question}

الأدلة:
{evidence_text}
""".strip()
        else:
            evidence_text = "\n\n".join(
                (
                    f"Article {chunk['article_number']} "
                    f"(PDF page {chunk['pdf_page_start']}):\n"
                    f"{chunk['text_en']}"
                )
                for chunk in evidence
            )
            prompt = f"""
You are a research assistant for the Egyptian Civil Code.

Answer the question using only the evidence below.
Do not use information from outside the evidence.
Cite the article number and PDF page after every important claim.
If the evidence is not sufficient, write only:
There is not enough evidence in the available articles to answer this question.
Do not provide personalized legal advice.

Question:
{question}

Evidence:
{evidence_text}
""".strip()

        response = self.client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt,
        )
        return (response.text or "").strip()

    def ask(self, question: str) -> dict:
        question = question.strip()
        language = "ar" if contains_arabic(question) else "en"

        retrieval_start = time.perf_counter()
        evidence, search_queries = self._retrieve(question, language)
        retrieval_seconds = time.perf_counter() - retrieval_start

        generation_start = time.perf_counter()
        answer = self._generate_answer(question, language, evidence)
        generation_seconds = time.perf_counter() - generation_start

        return {
            "answer": answer,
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
            "total_seconds": round(retrieval_seconds + generation_seconds, 2),
        }
