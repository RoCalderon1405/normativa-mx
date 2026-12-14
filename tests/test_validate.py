from app.generate import validate
from app.models import Candidate, Chunk, Outcome


def ev(i: str) -> Candidate:
    return Candidate(chunk=Chunk(id=i, law="LPAB", article="11", source_url="u", text="t"))


def test_unknown_citations_are_dropped():
    r = validate({"answer": "x", "citations": ["LPAB:art11:0", "FAKE:1"], "abstained": False},
                 [ev("LPAB:art11:0")])
    assert r.outcome == Outcome.answered
    assert [c.chunk_id for c in r.citations] == ["LPAB:art11:0"]
    assert r.citations[0].label == "LPAB, art. 11"


def test_answer_without_valid_citation_becomes_abstention():
    r = validate({"answer": "x", "citations": ["FAKE:1"], "abstained": False}, [ev("A")])
    assert r.outcome == Outcome.abstained


def test_model_abstention_passes_through():
    r = validate({"answer": "No hay evidencia", "citations": [], "abstained": True}, [ev("A")])
    assert r.outcome == Outcome.abstained and r.reason == "No hay evidencia"
