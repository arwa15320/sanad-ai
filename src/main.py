import os

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.sanad_core import SanadEngine


load_dotenv()

app = FastAPI(title="Sanad AI")
engine = SanadEngine(os.environ["GEMINI_API_KEY"])


class AskRequest(BaseModel):
    question: str = Field(min_length=3)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks": engine.chunk_count,
        "corpus_version": "v1-all-1149-clean",
    }


@app.post("/ask")
def ask(request: AskRequest):
    return engine.ask(request.question)
