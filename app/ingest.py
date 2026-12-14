"""Ingest law PDFs: parse, chunk by article, embed, upsert. Idempotent per chunk hash (guide § 08.3).

Usage:  python -m app.ingest data/pdfs/LPAB.pdf data/pdfs/LIC.pdf ...
"""

import hashlib
import re
import sys
from pathlib import Path

from pypdf import PdfReader

from app.chunking import chunk_article, split_articles
from app.config import settings
from app.db import connect, create_schema
from app.embed import embed_passages
from app.models import Chunk

SOURCE_URL = "https://www.diputados.gob.mx/LeyesBiblio/pdf/{law}.pdf"
REFORM_RE = re.compile(r"[ÚU]ltima reforma publicada DOF (\d{2}-\d{2}-\d{4})", re.IGNORECASE)


def read_pdf(path: Path) -> tuple[str, list[int], str | None]:
    """Return full text, the character offset where each page starts, and the reform date."""
    reader = PdfReader(str(path))
    text, starts = "", []
    for page in reader.pages:
        starts.append(len(text))
        text += (page.extract_text() or "") + "\n"
    m = REFORM_RE.search(text[:3000])
    return text, starts, m.group(1) if m else None


def page_of(offset: int, starts: list[int]) -> int:
    page = 1
    for i, s in enumerate(starts):
        if s <= offset:
            page = i + 1
    return page


def build_chunks(path: Path) -> list[Chunk]:
    law = path.stem.upper()
    text, starts, reform = read_pdf(path)
    chunks: list[Chunk] = []
    for article, body in split_articles(text):
        page = page_of(text.find(body[:80]), starts)
        for n, raw in enumerate(chunk_article(article, body)):
            frac = f":fr{raw.fraction}" if raw.fraction else ""
            chunks.append(
                Chunk(
                    id=f"{law}:art{article}{frac}:{n}",
                    law=law,
                    article=article,
                    fraction=raw.fraction,
                    page=page,
                    reform_date=reform,
                    source_url=SOURCE_URL.format(law=law) + f"#page={page}",
                    text=raw.text,
                )
            )
    return chunks


def upsert(chunks: list[Chunk]) -> int:
    conn = connect()
    create_schema(conn)
    hashes = {c.id: hashlib.sha256(c.text.encode()).hexdigest() for c in chunks}
    existing = dict(
        conn.execute(
            "SELECT id, sha256 FROM chunks WHERE index_version = %s", (settings.index_version,)
        ).fetchall()
    )
    todo = [c for c in chunks if existing.get(c.id) != hashes[c.id]]
    for i in range(0, len(todo), 64):
        batch = todo[i : i + 64]
        vecs = embed_passages([c.text for c in batch])
        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO chunks (id, index_version, law, article, fraction, page,
                       reform_date, source_url, body, sha256, embedding)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (id) DO UPDATE SET body = EXCLUDED.body,
                       sha256 = EXCLUDED.sha256, embedding = EXCLUDED.embedding,
                       reform_date = EXCLUDED.reform_date, page = EXCLUDED.page""",
                [
                    (c.id, settings.index_version, c.law, c.article, c.fraction, c.page,
                     c.reform_date, c.source_url, c.text, hashes[c.id], v)
                    for c, v in zip(batch, vecs)
                ],
            )
    return len(todo)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        cs = build_chunks(Path(arg))
        print(f"{arg}: {len(cs)} chunks, {upsert(cs)} new or changed")
