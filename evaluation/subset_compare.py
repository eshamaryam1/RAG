"""Compare judged configurations on the same question subset.

The full baseline is judged on all 61 questions, the variants on a stratified 18-question
subset (Groq free-tier token budget). This restricts every config's per-question records to
the subset ids so the comparison is like-for-like.

    python subset_compare.py B_baseline A_c256_judged C_c1024_judged G_k10_judged H_rerank_judged I_hybrid_judged
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

HERE = Path(__file__).parent
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]
ANSWERABLE = {"simple_factual", "complex_conditional", "cross_document", "exclusions_limitations"}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def fmt(v, d=3):
    return "–" if v is None else f"{v:.{d}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--ids", default="subset_experiments.txt")
    args = ap.parse_args()
    ids = set((HERE / args.ids).read_text(encoding="utf-8").split())
    hdr = ("| Config | n | Faithfulness | Relevancy | Ctx precision | Ctx recall | Correctness | Unans. abstain | "
           "Mean latency | Prompt tok | Cost / query (USD) |")
    lines = [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    for name in args.configs:
        f = HERE / "results" / name / "per_question.jsonl"
        if not f.exists():
            continue
        recs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        recs = [r for r in recs if r["id"] in ids and "error" not in r]
        ans = [r for r in recs if r["category"] in ANSWERABLE]
        unans = [r for r in recs if r["category"] == "unanswerable"]
        lines.append("| " + " | ".join([
            name, str(len(recs)), *(fmt(mean([r.get(m) for r in ans])) for m in METRICS),
            fmt(mean([float(r["abstained"]) for r in unans]), 2),
            f"{mean([r['latency_ms'] for r in recs]) / 1000:.2f} s",
            fmt(mean([(r.get("usage") or {}).get("prompt_tokens") for r in recs]), 0),
            fmt(mean([r.get("cost_usd") or 0 for r in recs]), 5),
        ]) + " |")
    md = "\n".join(lines) + "\n"
    (HERE / "results" / "subset_comparison.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
