"""Run the eval set through each configuration and write evals/report.md.

Usage:
  python -m evals.run_eval --retrieval-only      # no API key needed
  python -m evals.run_eval --split test          # full run incl. generation + judge
"""

import argparse
import json
import time
from pathlib import Path

from app.config import settings
from app.models import Outcome
from app.pipeline import answer
from app.rerank import rerank
from app.retrieve import retrieve
from evals.metrics import mean, ndcg_at_k, percentile, recall_at_k, reciprocal_rank

DATASET = Path(__file__).with_name("dataset.jsonl")
REPORT = Path(__file__).with_name("report.md")

CONFIGS = [
    ("lexical", "lexical", False),
    ("vector", "vector", False),
    ("hybrid (RRF)", "hybrid", False),
    ("hybrid + rerank", "hybrid", True),
]


def load(split: str | None) -> list[dict]:
    rows = [json.loads(line) for line in DATASET.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("expected_articles") or r.get("type") == "no_answer"]
    return [r for r in rows if split is None or r.get("split") == split]


def retrieval_metrics(rows: list[dict]) -> list[dict]:
    out = []
    answerable = [r for r in rows if r["type"] != "no_answer"]
    for name, mode, use_rr in CONFIGS:
        r5, r20, mrr, ndcg, lat = [], [], [], [], []
        for row in answerable:
            t0 = time.perf_counter()
            cands = retrieve(row["question"], mode=mode)
            if use_rr:
                cands = rerank(row["question"], cands, top=len(cands))
            lat.append((time.perf_counter() - t0) * 1000)
            ids = [c.chunk.id for c in cands]
            exp = set(row["expected_articles"])
            r5.append(recall_at_k(ids, exp, 5))
            r20.append(recall_at_k(ids, exp, 20))
            mrr.append(reciprocal_rank(ids, exp))
            ndcg.append(ndcg_at_k(ids, exp, 10))
        out.append({
            "config": name, "recall@5": mean(r5), "recall@20": mean(r20), "mrr": mean(mrr),
            "ndcg@10": mean(ndcg), "p50_ms": percentile(lat, 50), "p95_ms": percentile(lat, 95),
        })
    return out


def answer_metrics(rows: list[dict]) -> dict:
    from evals.judge import faithfulness

    abst_ok, faith, cite_prec, lat = [], [], [], []
    for row in rows:
        t0 = time.perf_counter()
        resp, evidence = answer(row["question"])
        lat.append((time.perf_counter() - t0) * 1000)
        should_abstain = row["type"] == "no_answer"
        abst_ok.append(float((resp.outcome == Outcome.abstained) == should_abstain))
        if resp.outcome == Outcome.answered:
            cited = {c.chunk_id for c in resp.citations}
            texts = [e.chunk.text for e in evidence if e.chunk.id in cited]
            score, _ = faithfulness(resp.answer or "", texts)
            faith.append(score)
            exp = set(row.get("expected_articles", []))
            if exp:
                cite_prec.append(
                    mean([float(any(c == e or c.startswith(e + ":") for e in exp)) for c in cited])
                )
    return {
        "faithfulness": mean(faith), "citation_precision": mean(cite_prec),
        "abstention_accuracy": mean(abst_ok), "p50_ms": percentile(lat, 50),
        "p95_ms": percentile(lat, 95), "n": len(rows),
    }


def write_report(ret: list[dict], ans: dict | None, n: int) -> None:
    lines = [
        "# Eval report", "",
        (f"Index `{settings.index_version}`, {n} questions, answer model `{settings.answer_model}`, "
        f"judge `{settings.judge_model}`."), "",
        "## Retrieval", "",
        "| Config | Recall@5 | Recall@20 | MRR | nDCG@10 | p50 ms | p95 ms |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in ret:
        lines.append(
            f"| {r['config']} | {r['recall@5']:.2f} | {r['recall@20']:.2f} | {r['mrr']:.2f} | "
            f"{r['ndcg@10']:.2f} | {r['p50_ms']:.0f} | {r['p95_ms']:.0f} |"
        )
    if ans:
        lines += [
            "", "## Answers (hybrid + rerank)", "",
            "| Faithfulness | Citation precision | Abstention accuracy | p50 ms | p95 ms |",
            "| --- | --- | --- | --- | --- |",
            (f"| {ans['faithfulness']:.2f} | {ans['citation_precision']:.2f} | "
            f"{ans['abstention_accuracy']:.2f} | {ans['p50_ms']:.0f} | {ans['p95_ms']:.0f} |"),
        ]
    REPORT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default=None)
    ap.add_argument("--retrieval-only", action="store_true")
    args = ap.parse_args()
    rows = load(args.split)
    ret = retrieval_metrics(rows)
    ans = None if args.retrieval_only else answer_metrics(rows)
    write_report(ret, ans, len(rows))
