
"""FastAPI endpoints for the Egyptian Civil Code RAG application."""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from rag.answer import generate_answer, get_retriever_state

logger = logging.getLogger(__name__)

DISCLAIMER = (
    "لأغراض البحث والمعلومات فقط؛ "
    "راجع النص القانوني الأصلي أو مختصًا قانونيًا."
)

app = FastAPI(
    title="Egyptian Civil Code RAG API",
    description=(
        "Question answering grounded in retrieved "
        "Egyptian Civil Code text."
    ),
    version="0.1.0",
)

# Allow requests from the local React frontend.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8080",
        "http://127.0.0.1:8080",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class AskRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Legal question in Arabic or English",
        examples=["ما شروط فسخ العقد وفقًا للقانون المدني المصري؟"],
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question cannot be empty or whitespace.")
        return value


class AskResponse(BaseModel):
    question: str
    answer: str
    disclaimer: str = DISCLAIMER


@app.get("/health", tags=["System"])
def health() -> dict[str, str]:
    """Check whether the API process is running."""
    return {"status": "ok"}


@app.get("/ready", tags=["System"])
def ready() -> dict[str, str | int]:
    """Check whether the RAG retrieval system is ready."""
    try:
        state = get_retriever_state()
        collection = state[1]
        count = collection.count()

        if count <= 0:
            raise RuntimeError("The vector collection is empty.")

        return {
            "status": "ready",
            "indexed_chunks": count,
        }

    except Exception as exc:
        logger.exception("RAG readiness check failed.")
        raise HTTPException(
            status_code=503,
            detail="RAG system is not ready.",
        ) from exc


@app.post("/ask", response_model=AskResponse, tags=["Questions"])
def ask(request: AskRequest) -> AskResponse:
    """Generate an answer grounded in retrieved legal provisions."""
    try:
        answer = generate_answer(request.question)

        return AskResponse(
            question=request.question,
            answer=answer,
        )

    except ValueError as exc:
        logger.warning("Question could not be processed: %s", exc)
        raise HTTPException(
            status_code=422,
            detail="Invalid question.",
        ) from exc

    except Exception as exc:
        logger.exception("Answer generation failed.")
        raise HTTPException(
            status_code=503,
            detail="Unable to process the question at this time.",
        ) from exc
