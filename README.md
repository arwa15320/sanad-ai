# Sanad AI

Sanad AI is a bilingual Arabic/English research assistant for the Egyptian Civil Code. It answers questions from the Civil Code articles, cites the supporting article number and PDF page, and abstains when the available articles do not contain enough evidence.

> Sanad AI is a document research assistant. It is not a substitute for legal advice.

## Live Demo

Try Sanad AI here: https://sanad-ai-15320.streamlit.app/

## Highlights

- Arabic and English questions
- Egyptian dialect questions supported through Arabic multi-query expansion
- Article-level citations with PDF page numbers
- Evidence-only answer generation
- Abstention for out-of-scope questions
- FastAPI backend
- Streamlit user interface
- Retrieval evaluation with Recall@1, Recall@5, and MRR

## How It Works

```text
User question
    |
    v
Language detection
    |
    +-- Arabic: generate 3 formal legal variants with Gemini
    |
    v
Hybrid retrieval
    |-- BM25
    |-- multilingual-e5-small embeddings
    |-- Reciprocal Rank Fusion (RRF)
    |
    v
Top 5 Civil Code articles
    |
    v
Gemini answer generation from evidence only
    |
    v
Answer + article citations + PDF pages
```

## Data Processing

The source document is a bilingual Egyptian Civil Code PDF with Arabic and English columns.

The extraction pipeline:

1. Splits the Arabic and English columns by page position.
2. Rebuilds Arabic words character by character to preserve ligatures such as "لا".
3. Detects articles sequentially to avoid treating cross-references as article headings.
4. Removes section headings using font information.
5. Records repealed articles explicitly.
6. Marks uncertain articles as `needs_review` instead of guessing or completing them from translation.
7. Preserves the original extracted Arabic text and stores cleaned text separately with correction provenance.
8. Uses one active legal article as one retrieval chunk to preserve citations.

Current corpus:

| Item | Count |
|---|---:|
| Total article records | 1149 |
| Active searchable articles | 1082 |
| Repealed articles | 56 |
| Needs-review articles excluded from search | 11 |

## Retrieval

Sanad AI uses hybrid retrieval:

- BM25 for exact legal terms
- `intfloat/multilingual-e5-small` embeddings for semantic search
- Reciprocal Rank Fusion with `k=5`
- Embedding weight: 2
- BM25 weight: 1
- Top 20 candidates from each method
- Top 5 articles passed as evidence

For Arabic questions, Gemini generates three formal legal variants of the question. Sanad searches with the original question and the three variants, then combines the rankings. This is especially useful for Egyptian dialect questions.

## Evaluation

The first evaluation set contains 30 questions:

- 10 formal Arabic
- 10 Egyptian dialect
- 5 English
- 5 out-of-scope

Baseline hybrid retrieval on the 25 in-scope questions:

| Metric | Score |
|---|---:|
| Recall@1 | 0.64 |
| Recall@5 | 0.88 |
| MRR | 0.738 |

By question type:

| Type | Recall@1 | Recall@5 |
|---|---:|---:|
| Formal Arabic | 0.80 | 1.00 |
| Egyptian dialect | 0.50 | 0.70 |
| English | 0.60 | 1.00 |

After adding Arabic multi-query expansion, Egyptian dialect retrieval improved to:

| Metric | Before | After |
|---|---:|---:|
| Recall@1 | 0.50 | 0.80 |
| Recall@5 | 0.70 | 0.90 |
| MRR | 0.570 | 0.825 |

These results are from a small development evaluation set and should not be treated as a final benchmark.

## Tech Stack

- Python
- FastAPI
- Streamlit
- Sentence Transformers
- `intfloat/multilingual-e5-small`
- rank-bm25
- Gemini API (`gemini-3.5-flash-lite`)
- pdfplumber
- NumPy

## Project Structure

```text
sanad-ai/
├── app.py
├── requirements.txt
├── data/
│   ├── evaluation/
│   └── processed/
├── docs/
├── reports/
├── scripts/
├── src/
│   └── main.py
└── tests/
```

## Run Locally

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Add your Gemini API key

Create a `.env` file in the project root:

```text
GEMINI_API_KEY=your_api_key_here
```

Never commit the `.env` file.

### 3. Start the FastAPI backend

```powershell
uvicorn src.main:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 4. Start the Streamlit UI

Open a second terminal, activate the virtual environment, then run:

```powershell
streamlit run app.py
```

User interface:

```text
http://localhost:8501
```

## Example Questions

Arabic:

```text
لو استخدمت حقي بس عشان أضر حد تاني، ده يبقى إيه؟
```

```text
لو أجرت شقة لمدة معينة مقابل مبلغ معلوم، ده عقد إيه؟
```

English:

```text
What is a contract of sale?
```

Out of scope:

```text
ما هي غرامة تجاوز السرعة؟
```

For the out-of-scope question, Sanad AI should abstain instead of inventing an answer.

## Limitations

- The exact edition, publisher, licence, and amendment status of the source PDF still need verification.
- Sanad AI should not be described as representing current law until the source is verified.
- Eleven articles are marked `needs_review` and excluded from search until checked against another authoritative copy.
- The current evaluation set is small.
- Answer faithfulness and citation accuracy still need a larger dedicated evaluation.
- The raw source PDF is not included in this repository.

## Roadmap

- Expand the evaluation set
- Evaluate answer faithfulness and citation accuracy
- Add automated tests
- Add Docker support
- Add monitoring and tracing
- Verify doubtful articles against another authoritative Civil Code copy
