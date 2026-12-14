"""Retrieval and outcome metrics (guide § 27.1). Pure functions, no I/O."""

import math
from collections.abc import Sequence


def _relevant(retrieved_id: str, expected: set[str]) -> bool:
    """A chunk counts if its article matches: 'LPAB:art11:frII:0' matches expected 'LPAB:art11'."""
    return any(retrieved_id == e or retrieved_id.startswith(e + ":") for e in expected)


def _first_hits(retrieved: Sequence[str], expected: set[str]) -> list[bool]:
    """Mark each position relevant only the first time its expected article appears."""
    seen: set[str] = set()
    hits = []
    for rid in retrieved:
        match = next((e for e in expected if _relevant(rid, {e})), None)
        hits.append(match is not None and match not in seen)
        if match:
            seen.add(match)
    return hits


def recall_at_k(retrieved: Sequence[str], expected: set[str], k: int) -> float:
    if not expected:
        return 0.0
    return sum(_first_hits(retrieved[:k], expected)) / len(expected)


def precision_at_k(retrieved: Sequence[str], expected: set[str], k: int) -> float:
    top = retrieved[:k]
    if not top:
        return 0.0
    return sum(_relevant(r, expected) for r in top) / len(top)


def reciprocal_rank(retrieved: Sequence[str], expected: set[str]) -> float:
    for i, rid in enumerate(retrieved, start=1):
        if _relevant(rid, expected):
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], expected: set[str], k: int) -> float:
    gains = _first_hits(retrieved[:k], expected)
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(expected), k)))
    return dcg / ideal if ideal else 0.0


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def percentile(xs: Sequence[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, round(p / 100 * (len(s) - 1)))]
