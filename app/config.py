from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://rag:rag@localhost:5432/rag"
    index_version: str = "v1"

    embed_model: str = "intfloat/multilingual-e5-base"
    embed_dim: int = 768
    rerank_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

    answer_model: str = "claude-opus-5-5"
    judge_model: str = "claude-haiku-5-5"

    candidates_k: int = 30  # retrieved by each of lexical and vector search
    context_k: int = 5  # passed to the model after reranking
    rrf_k: int = 60
    # Below this rerank score the system abstains instead of answering. A guess:
    # calibrate it on the labelled questions (guide § 09.2).
    min_rerank_score: float = 0.0

    otel_endpoint: str | None = None


settings = Settings()
