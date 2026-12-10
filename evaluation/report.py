"""Aggregate results/*/summary.json into a comparison table (Markdown) and charts."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
RES = HERE / "results"


def fmt(v, digits=3):
    return "–" if v is None else (f"{v:.{digits}f}" if isinstance(v, float) else str(v))


def main() -> None:
    rows = []
    for f in sorted(RES.glob("*/summary.json")):
        if f.parent.name.startswith("_"):   # scratch runs (e.g. threshold calibration)
            continue
        s = json.loads(f.read_text(encoding="utf-8"))
        rows.append(s)
    if not rows:
        print("no results yet")
        return
    hdr = ("| Config | Params | Faithfulness | Relevancy | Ctx precision | Ctx recall | Correctness | "
           "Doc hit | Page hit | Unans. abstain | Irrel. abstain | False abstain | Avg latency | P95 latency | "
           "Prompt tok | Cost (USD) |")
    lines = [hdr, "|" + "|".join(["---"] * (hdr.count("|") - 1)) + "|"]
    for s in rows:
        r, a, l = s["ragas"], s["abstention"], s["latency_ms"]
        params = ", ".join(f"{k}={v}" for k, v in s["params"].items()) or "defaults"
        lines.append("| " + " | ".join([
            s["config"], params, fmt(r["faithfulness"]), fmt(r["answer_relevancy"]), fmt(r["context_precision"]),
            fmt(r["context_recall"]), fmt(r["answer_correctness"]), fmt(s["retrieval"]["doc_hit_rate"]),
            fmt(s["retrieval"]["page_hit_rate"]), fmt(a["unanswerable_correct"], 2), fmt(a["irrelevant_correct"], 2),
            fmt(a["answerable_false_abstention"], 2),
            f"{l['mean'] / 1000:.2f} s" if l["mean"] else "–", f"{l['p95'] / 1000:.2f} s" if l["p95"] else "–",
            fmt(s["tokens"]["prompt_mean"], 0), f"{s['cost_usd_total']:.5f}",
        ]) + " |")
    md = "# RAG evaluation results\n\n" + "\n".join(lines) + "\n"
    (RES / "comparison.md").write_text(md, encoding="utf-8")
    print(md)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]
    names = [s["config"] for s in rows]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    width = 0.8 / len(metrics)
    for i, m in enumerate(metrics):
        vals = [s["ragas"][m] or 0 for s in rows]
        axes[0].bar([x + i * width for x in range(len(rows))], vals, width, label=m)
    axes[0].set_xticks([x + 0.4 - width / 2 for x in range(len(rows))], names, rotation=30, ha="right")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Ragas metrics by configuration")
    axes[0].legend(fontsize=8)
    lat = [(s["latency_ms"]["mean"] or 0) / 1000 for s in rows]
    corr = [s["ragas"]["answer_correctness"] or 0 for s in rows]
    axes[1].scatter(lat, corr)
    for n, x, y in zip(names, lat, corr):
        axes[1].annotate(n, (x, y), fontsize=8, xytext=(4, 4), textcoords="offset points")
    axes[1].set_xlabel("mean latency (s)")
    axes[1].set_ylabel("answer correctness")
    axes[1].set_title("Quality vs latency trade-off")
    fig.tight_layout()
    fig.savefig(RES / "comparison.png", dpi=130)
    print("wrote", RES / "comparison.png")


if __name__ == "__main__":
    main()
