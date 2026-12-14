"""Postgres schema: one table serves both lexical (Spanish full-text) and vector search."""

import psycopg
from pgvector.psycopg import register_vector

from app.config import settings

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    id            text PRIMARY KEY,
    index_version text NOT NULL,
    law           text NOT NULL,
    article       text NOT NULL,
    fraction      text,
    page          int,
    reform_date   text,
    source_url    text NOT NULL,
    body          text NOT NULL,
    sha256        text NOT NULL,
    embedding     vector({settings.embed_dim}) NOT NULL,
    tsv           tsvector GENERATED ALWAYS AS (to_tsvector('spanish', body)) STORED
);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_version_idx ON chunks (index_version);
"""


def connect() -> psycopg.Connection:
    conn = psycopg.connect(settings.database_url, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    register_vector(conn)
    return conn


def create_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)
