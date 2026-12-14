# Normativa MX

A question-answering assistant over Mexican financial laws. It answers in Spanish, cites the exact
article and reform date, and abstains when the law does not say. Retrieval and generation are
measured separately by an eval harness, so every change shows whether it helped.

> Status: scaffold. Corpus ingestion and the eval dataset are in progress; results below will be
> filled from `evals/report.md`.

## Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline: ingestion"]
    PDF["4 law PDFs<br/>LPAB, LIC, LPDUSF, LRAF"] --> CH["Chunk by article<br/>law, article, page, date"]
    CH --> EM["Embed<br/>multilingual-e5"]
    EM --> DB[("Postgres + pgvector<br/>vectors + Spanish FTS")]
  end
  subgraph Online["Online: POST /ask"]
    Q["Question"] --> HS["Hybrid search<br/>lexical + vector, RRF top 30"]
    HS --> RR["Rerank<br/>cross-encoder, top 5"]
    RR --> GEN["Generate<br/>Claude, JSON + citations"]
    GEN --> VAL["Validate<br/>drop bad citations or abstain"]
  end
  DB --> HS
  EVAL["Eval harness<br/>recall@k, MRR, nDCG,<br/>faithfulness, abstention"] -.-> Q
  GEN -.-> TR["OpenTelemetry → Jaeger"]
```

| Stage | Choice | Why |
| --- | --- | --- |
| Corpus | 4 federal laws, public PDFs | Article structure makes citations exact |
| Chunking | One chunk per article, split at fractions over ~400 tokens | Keeps a rule and its exceptions together |
| Lexical | Postgres full-text, Spanish dictionary | Article numbers and legal terms match exactly |
| Vector | `multilingual-e5-base` in pgvector (HNSW) | Paraphrased questions |
| Fusion | Reciprocal Rank Fusion, k = 60 | No score calibration needed |
| Rerank | `mmarco-mMiniLMv2` cross-encoder | Multilingual, runs on CPU |
| Answer | Claude Opus 5.5, JSON schema output | Citations are ids the backend can check |
| Judge | Claude Haiku 5.5 | Cheap claim-by-claim faithfulness |
| Tracing | OpenTelemetry → Jaeger | One span per stage |

Every response has one of three outcomes: `answered`, `abstained` or `failed`.

## Run it

```bash
cp .env.example .env            # then: ant auth login, or set ANTHROPIC_API_KEY
./scripts/download_laws.sh
docker compose up -d --build
docker compose exec api python -m app.ingest data/pdfs/*.pdf
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "¿Cuál es el monto máximo que garantiza el IPAB por persona?"}'
```

Traces: http://localhost:16686

## Evaluate

```bash
docker compose exec api python -m evals.run_eval --retrieval-only   # no API key needed
docker compose exec api python -m evals.run_eval --split test       # full run
```

| Metric | Measures |
| --- | --- |
| Recall@5, Recall@20 | Did the right article reach the model? |
| MRR, nDCG@10 | How high was it ranked? |
| Citation precision | Do citations point to the expected articles? |
| Faithfulness | Share of answer claims supported by the cited text (LLM judge) |
| Abstention accuracy | Abstains on questions the laws do not cover, and only there |

### Results

_Pending first run._

## Limitations

- Postgres `ts_rank_cd` is a lexical ranker, not true BM25. ParadeDB `pg_search` is the upgrade path.
- The article parser assumes the Diputados PDF layout; other sources need their own parser.
- This is a portfolio project, not legal advice.

## Tests

```bash
pip install -e '.[dev]' && pytest -q
```
