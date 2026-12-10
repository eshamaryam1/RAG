"""Experimental evaluation: one-factor-at-a-time study of chunk size, overlap, top-k and
reranking (plus hybrid search) around a 512/10%/k=5 baseline.

For each configuration that needs different chunking, the dataset snapshot is re-indexed
into its own collection *through the production ingestion pipeline* (POST /ingest/reindex)
while the online system keeps serving. Then run_eval.py evaluates the configuration via
query-time overrides (collection, top_k, rerank, hybrid).

    docker compose --profile eval run --rm evaluator python experiments.py
    docker compose --profile eval run --rm evaluator python experiments.py --only A,B,C
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).parent
API = os.getenv("API_URL", "http://gateway:80")

# name -> (chunk_size, overlap, top_k, rerank, hybrid, description)
CONFIGS: dict[str, tuple[int, float, int, bool, bool, str]] = {
    "A_c256":      (256, 0.10, 5, False, False, "chunk 256 tokens"),
    "B_baseline":  (512, 0.10, 5, False, False, "baseline: chunk 512, overlap 10%, k=5"),
    "C_c1024":     (1024, 0.10, 5, False, False, "chunk 1024 tokens"),
    "D_o0":        (512, 0.00, 5, False, False, "overlap 0%"),
    "E_o20":       (512, 0.20, 5, False, False, "overlap 20%"),
    "F_k3":        (512, 0.10, 3, False, False, "top-k 3"),
    "G_k10":       (512, 0.10, 10, False, False, "top-k 10"),
    "H_rerank":    (512, 0.10, 5, True, False, "cross-encoder rerank of top-20 -> 5"),
    "I_hybrid":    (512, 0.10, 5, False, True, "hybrid dense + BM25 (RRF)"),
}


def collection_for(size: int, overlap: float) -> str:
    return f"exp_c{size}_o{int(round(overlap * 100))}"


def ensure_indexed(client: httpx.Client, collection: str, size: int, overlap: float, n_docs: int) -> None:
    status = client.get("/ingest/status", params={"collection": collection}).json()
    if len(status["documents"]) >= n_docs:
        print(f"  {collection}: already indexed ({len(status['documents'])} docs)")
        return
    r = client.post("/ingest/reindex", json={"collection": collection, "chunk_size": size, "chunk_overlap": overlap})
    r.raise_for_status()
    print(f"  {collection}: queued {r.json()['documents']} docs, waiting for workers...")
    t0 = time.time()
    while time.time() - t0 < 1800:
        status = client.get("/ingest/status", params={"collection": collection}).json()
        done = len(status["documents"])
        if done >= n_docs:
            chunks = sum(d["chunks"] for d in status["documents"].values())
            print(f"  {collection}: indexed {done} docs / {chunks} chunks in {time.time() - t0:.0f}s")
            return
        time.sleep(5)
    raise TimeoutError(f"indexing {collection} did not finish")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated config name prefixes, e.g. A,B,H")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--workers", default=os.getenv("EVAL_WORKERS", "2"))
    ap.add_argument("--pace", default=os.getenv("EVAL_PACE_S", "0"))
    ap.add_argument("--limit")
    ap.add_argument("--ids", help="question subset passed to run_eval (e.g. @subset.txt)")
    ap.add_argument("--suffix", default="", help="appended to result folder names, e.g. _judged")
    args = ap.parse_args()

    selected = {k: v for k, v in CONFIGS.items()
                if not args.only or any(k.startswith(p) for p in args.only.split(","))}
    n_docs = len([p for p in (HERE.parent / "data" / "raw").glob("*") if p.suffix.lower() in {".pdf", ".txt", ".md"}]) or 5

    with httpx.Client(base_url=API, timeout=60) as client:
        for name, (size, overlap, k, rerank, hybrid, desc) in selected.items():
            print(f"== {name}: {desc}")
            coll = collection_for(size, overlap)
            ensure_indexed(client, coll, size, overlap, n_docs)
            cmd = [sys.executable, str(HERE / "run_eval.py"), "--config", name + args.suffix, "--collection", coll,
                   "--top-k", str(k), "--workers", args.workers, "--pace", args.pace]
            if rerank:
                cmd.append("--rerank")
            if hybrid:
                cmd.append("--hybrid")
            if args.no_judge:
                cmd.append("--no-judge")
            if args.limit:
                cmd += ["--limit", args.limit]
            if args.ids:
                cmd += ["--ids", args.ids]
            subprocess.run(cmd, check=True)
    subprocess.run([sys.executable, str(HERE / "report.py")], check=False)


if __name__ == "__main__":
    main()
