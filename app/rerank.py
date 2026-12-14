"""Second-stage reranking with a multilingual cross-encoder (guide § 10.1, § 10.3)."""

from opentelemetry import trace

from app.config import settings
from app.embed import rerank_scores
from app.models import Candidate

tracer = trace.get_tracer("normativa-mx")


def rerank(question: str, candidates: list[Candidate], top: int | None = None) -> list[Candidate]:
    top = top or settings.context_k
    with tracer.start_as_current_span("rag.rerank") as span:
        scores = rerank_scores(question, [c.chunk.text for c in candidates])
        for c, s in zip(candidates, scores):
            c.rerank_score = s
        ranked = sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)[:top]
        span.set_attribute("app.rerank.in", len(candidates))
        span.set_attribute("app.rerank.out", len(ranked))
        if ranked:
            span.set_attribute("app.rerank.top_score", ranked[0].rerank_score or 0.0)
        return ranked
