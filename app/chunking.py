"""Split Mexican federal laws into article-level chunks (guide § 08.2).

Guess: articles start with a line like "Artículo 11.-" or "ARTÍCULO 11 Bis." and
fractions with a Roman numeral followed by a period. Check this against the real PDFs.
"""

import re
from dataclasses import dataclass

ARTICLE_RE = re.compile(
    r"^\s*Art[ií]culo\s+(\d+[\s-]?(?:Bis|Ter|Qu[aá]ter)?(?:\s*\d+)?)\s*[\.\-–]",
    re.IGNORECASE | re.MULTILINE,
)
FRACTION_RE = re.compile(r"^\s*([IVXL]{1,6})\.\s", re.MULTILINE)
MAX_CHARS = 1800  # about 400 tokens of Spanish text
OVERLAP_CHARS = 250  # about 60 tokens, used only by the fixed-window baseline


@dataclass
class RawChunk:
    article: str
    fraction: str | None
    text: str


def normalise_article(raw: str) -> str:
    return re.sub(r"[\s-]+", " ", raw.strip()).title().replace(" ", "-")


def split_articles(text: str) -> list[tuple[str, str]]:
    """Return (article number, article text) pairs in document order."""
    matches = list(ARTICLE_RE.finditer(text))
    out = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        out.append((normalise_article(m.group(1)), text[m.start() : end].strip()))
    return out


def chunk_article(article: str, body: str) -> list[RawChunk]:
    """One chunk per article; long articles split at fraction boundaries.

    The article header is repeated in every piece so each chunk can be cited on its own.
    """
    if len(body) <= MAX_CHARS:
        return [RawChunk(article, None, body)]
    header = body.split("\n", 1)[0][:200]
    parts = FRACTION_RE.split(body)
    # parts = [preamble, "I", text, "II", text, ...]
    chunks = [RawChunk(article, None, parts[0].strip())] if parts[0].strip() else []
    for numeral, frag in zip(parts[1::2], parts[2::2]):
        piece = f"{header}\n{numeral}. {frag.strip()}"
        for sub in _hard_split(piece):
            chunks.append(RawChunk(article, numeral, sub))
    if not chunks:  # no fractions found: fall back to fixed windows
        chunks = [RawChunk(article, None, s) for s in fixed_windows(body)]
    return chunks


def _hard_split(text: str) -> list[str]:
    return [text] if len(text) <= MAX_CHARS else fixed_windows(text)


def fixed_windows(text: str, size: int = MAX_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    """Baseline chunker: fixed windows with overlap."""
    if size <= overlap:
        raise ValueError("size must be larger than overlap")
    out, start = [], 0
    while start < len(text):
        out.append(text[start : start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return out
