"""Hybrid retrieval: Spanish full-text + pgvector, fused with Reciprocal Rank Fusion (guide § 09.1).

Note: Postgres ts_rank_cd is a lexical ranker but not true BM25. ParadeDB's pg_search is the
upgrade path if the ablation shows lexical search matters.
"""

from typing import Literal

from opentelemetry import trace

from app.config import settings
from app.db import connect
from app.embed import embed_query
from app.models import Candidate, Chunk

tracer = trace.get_tracer("normativa-mx")
Mode = Literal["lexical", "vector", "hybrid"]

COLS = "id, law, article, fraction, page, reform_date, source_url, body"

LEXICAL_SQL = f"""
SELECT {COLS} FROM chunks
WHERE index_version = %(v)s AND tsv @@ websearch_to_tsquery('spanish', %(q)s)
ORDER BY ts_rank_cd(tsv, websearch_to_tsquery('spanish', %(q)s)) DESC
LIMIT %(k)s
"""

VECTOR_SQL = f"""
SELECT {COLS} FROM chunks
WHERE index_version = %(v)s
ORDER BY embedding <=> %(e)s::vector
LIMIT %(k)s
"""


def _row_to_chunk(r) -> Chunk:
    return Chunk(
        id=r[0], law=r[1], article=r[2], fraction=r[3], page=r[4],
        reform_date=r[5], source_url=r[6], text=r[7],
    )


def rrf_fuse(
    lexical: list[Chunk], vector: list[Chunk], k: int = 60, limit: int | None = None
) -> list[Candidate]:
    """Reciprocal Rank Fusion: score = sum over lists of 1 / (k + rank), rank from 1."""
    by_id: dict[str, Candidate] = {}
    for rank, c in enumerate(lexical, start=1):
        cand = by_id.setdefault(c.id, Candidate(chunk=c))
        cand.lexical_rank = rank
        cand.rrf_score += 1.0 / (k + rank)
    for rank, c in enumerate(vector, start=1):
        cand = by_id.setdefault(c.id, Candidate(chunk=c))
        cand.vector_rank = rank
        cand.rrf_score += 1.0 / (k + rank)
    fused = sorted(by_id.values(), key=lambda c: c.rrf_score, reverse=True)
    return fused[:limit] if limit else fused


def retrieve(question: str, mode: Mode = "hybrid", k: int | None = None) -> list[Candidate]:
    k = k or settings.candidates_k
    with tracer.start_as_current_span("rag.retrieve") as span:
        span.set_attribute("app.retrieval.mode", mode)
        span.set_attribute("app.index.version", settings.index_version)
        conn = connect()
        params = {"v": settings.index_version, "q": question, "k": k}
        lexical, vector = [], []
        if mode in ("lexical", "hybrid"):
            lexical = [_row_to_chunk(r) for r in conn.execute(LEXICAL_SQL, params)]
        if mode in ("vector", "hybrid"):
            params["e"] = embed_query(question)
            vector = [_row_to_chunk(r) for r in conn.execute(VECTOR_SQL, params)]
        out = rrf_fuse(lexical, vector, k=settings.rrf_k, limit=k)
        span.set_attribute("app.retrieval.lexical_count", len(lexical))
        span.set_attribute("app.retrieval.vector_count", len(vector))
        span.set_attribute("app.retrieval.candidate_count", len(out))
        return out
