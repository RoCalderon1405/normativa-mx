"""Contracts passed between RAG stages (guide § 12.2)."""

from enum import Enum

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    id: str  # e.g. "LPAB:art11:frII:0"
    law: str  # "LPAB"
    article: str  # "11"
    fraction: str | None = None  # "II"
    page: int | None = None
    reform_date: str | None = None  # last reform printed on the PDF cover
    source_url: str
    text: str


class Candidate(BaseModel):
    chunk: Chunk
    lexical_rank: int | None = None
    vector_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None


class Outcome(str, Enum):
    answered = "answered"
    abstained = "abstained"
    failed = "failed"


class Citation(BaseModel):
    chunk_id: str
    label: str  # "LPAB, art. 11, fr. II"
    url: str


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class AskResponse(BaseModel):
    outcome: Outcome
    answer: str | None = None
    citations: list[Citation] = []
    reason: str | None = None  # why it abstained or failed
    trace_id: str | None = None
