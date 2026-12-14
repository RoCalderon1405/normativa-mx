"""Local models: multilingual embeddings and a multilingual cross-encoder. Loaded once per process."""

from functools import lru_cache

from app.config import settings


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embed_model)


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(settings.rerank_model)


def load_models() -> None:
    _embedder()
    _reranker()


# e5 models expect these prefixes on queries and passages.
def embed_passages(texts: list[str]) -> list[list[float]]:
    vecs = _embedder().encode([f"passage: {t}" for t in texts], normalize_embeddings=True)
    return [v.tolist() for v in vecs]


def embed_query(text: str) -> list[float]:
    return _embedder().encode(f"query: {text}", normalize_embeddings=True).tolist()


def rerank_scores(query: str, passages: list[str]) -> list[float]:
    if not passages:
        return []
    return [float(s) for s in _reranker().predict([(query, p) for p in passages])]
