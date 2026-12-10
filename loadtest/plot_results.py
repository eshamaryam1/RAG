"""Comparative graphs from loadtest/results/<label>/summary.csv.

    python loadtest/plot_results.py --label mock
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="mock")
    args = ap.parse_args()
    d = ROOT / "results" / args.label
    rows = list(csv.DictReader((d / "summary.csv").open()))
    by_rep: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_rep[int(r["replicas"])].append(r)

    panels = [("rps", "Throughput (req/s)"), ("avg_ms", "Average latency (ms)"),
              ("p95_ms", "P95 latency (ms)"), ("error_rate", "Error rate")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (key, title) in zip(axes.flat, panels):
        for rep, rs in sorted(by_rep.items()):
            rs = sorted(rs, key=lambda r: int(r["users"]))
            ax.plot([int(r["users"]) for r in rs], [float(r[key]) for r in rs], marker="o", label=f"{rep} replica(s)")
        ax.set_title(title)
        ax.set_xlabel("concurrent users")
        ax.grid(alpha=0.3)
        ax.legend()
        if key == "error_rate":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.suptitle(f"Horizontal scaling — {args.label}")
    fig.tight_layout()
    fig.savefig(d / "scaling.png", dpi=130)

    # CPU / memory per service at peak load for each replica count
    services = ["api", "retrieval", "embedding", "generation", "gateway", "qdrant-1", "qdrant-2", "qdrant-3", "mock-llm"]
    peak = {rep: max(rs, key=lambda r: int(r["users"])) for rep, rs in by_rep.items()}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    width = 0.8 / max(len(peak), 1)
    for i, (rep, r) in enumerate(sorted(peak.items())):
        xs = [x + i * width for x in range(len(services))]
        axes[0].bar(xs, [float(r.get(f"{s}_cpu_pct") or 0) for s in services], width, label=f"{rep} replica(s)")
        axes[1].bar(xs, [float(r.get(f"{s}_mem_mib") or 0) for s in services], width, label=f"{rep} replica(s)")
    for ax, t in zip(axes, ["CPU % (sum over replicas, 100% = 1 core) at peak load", "Memory MiB (sum over replicas) at peak load"]):
        ax.set_xticks([x + 0.4 - width / 2 for x in range(len(services))], services, rotation=30, ha="right")
        ax.set_title(t)
        ax.legend()
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(d / "resources.png", dpi=130)

    lines = ["| Replicas | Users | Req/s | Avg (ms) | P95 (ms) | P99 (ms) | Error rate | API CPU % | Embedding CPU % | Generation CPU % | Qdrant CPU % (3 nodes) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (int(r["replicas"]), int(r["users"]))):
        q = sum(float(r.get(f"qdrant-{i}_cpu_pct") or 0) for i in (1, 2, 3))
        lines.append(f"| {r['replicas']} | {r['users']} | {float(r['rps']):.2f} | {float(r['avg_ms']):.0f} | {float(r['p95_ms']):.0f} | "
                     f"{float(r['p99_ms']):.0f} | {float(r['error_rate']):.1%} | {r.get('api_cpu_pct', '')} | "
                     f"{r.get('embedding_cpu_pct', '')} | {r.get('generation_cpu_pct', '')} | {q:.1f} |")
    (d / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("wrote", d / "scaling.png", d / "resources.png")


if __name__ == "__main__":
    main()
