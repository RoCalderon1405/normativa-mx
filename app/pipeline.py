"""The whole query path, shared by the API and the eval harness."""

import anthropic

from app.config import settings
from app.generate import generate
from app.models import AskResponse, Candidate, Outcome
from app.rerank import rerank
from app.retrieve import Mode, retrieve


def answer(
    question: str, mode: Mode = "hybrid", use_reranker: bool = True
) -> tuple[AskResponse, list[Candidate]]:
    """Return the response and the final evidence list (for retrieval metrics)."""
    candidates = retrieve(question, mode=mode)
    evidence = (
        rerank(question, candidates) if use_reranker else candidates[: settings.context_k]
    )
    if not evidence:
        return AskResponse(outcome=Outcome.abstained, reason="Sin resultados."), candidates
    if use_reranker and (evidence[0].rerank_score or 0.0) < settings.min_rerank_score:
        return AskResponse(outcome=Outcome.abstained, reason="Evidencia débil."), evidence
    try:
        return generate(question, evidence), evidence
    except anthropic.APIConnectionError:
        return AskResponse(outcome=Outcome.failed, reason="LLM no disponible."), evidence
    except anthropic.APIStatusError as e:
        return AskResponse(outcome=Outcome.failed, reason=f"LLM error {e.status_code}"), evidence
