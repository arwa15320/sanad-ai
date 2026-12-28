# Daily Log

## 2026-12-27 / 2026-12-28

- Inspected the bilingual Egyptian Civil Code PDF: 170 pages, Articles 1-1149.
- Extracted Articles 1-100 in Arabic and English.
- Marked Articles 54-80 as repealed.
- Applied documented corrections and created 73 article-based chunks.
- Tested BM25, multilingual-e5-small embeddings, and hybrid retrieval.
- Selected hybrid RRF with k=5 and embedding weight 2 for the current prototype.
- Built cached Arabic and English embeddings.
- Added answer generation with article and PDF page citations.
- Tested Arabic, English, and an out-of-scope question.
- Added a FastAPI service with GET /health and POST /ask.
- FastAPI test: retrieval 0.06 seconds, generation 3.26 seconds, total 3.31 seconds.
- Current generator for the prototype: gemini-3.5-flash-lite.
- Next: expand extraction beyond Article 100 and build a larger evaluation set.