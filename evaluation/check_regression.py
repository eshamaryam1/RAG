"""Quality regression gate for CI.

    python evaluation/check_regression.py results/ci/summary.json evaluation/baseline.json

Fails (exit 1) if any tracked metric drops more than its tolerance below the baseline,
or if latency grows by more than the allowed factor.
"""
from __future__ import annotations

import json
import sys

TOLERANCE = 0.05            # absolute drop allowed on 0..1 metrics
LATENCY_FACTOR = 1.5        # mean latency may grow at most 50%


def get(d: dict, path: str):
    for k in path.split("."):
        d = d.get(k) if isinstance(d, dict) else None
    return d


def main() -> None:
    current, baseline = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
    checks = ["ragas.faithfulness", "ragas.answer_relevancy", "ragas.context_precision", "ragas.context_recall",
              "ragas.answer_correctness", "abstention.unanswerable_correct", "abstention.irrelevant_correct",
              "retrieval.doc_hit_rate"]
    failures = []
    for c in checks:
        cur, base = get(current, c), get(baseline, c)
        if cur is None or base is None:
            continue
        status = "OK"
        if cur < base - TOLERANCE:
            status = "REGRESSION"
            failures.append(c)
        print(f"{c:40s} baseline={base:.3f} current={cur:.3f} {status}")
    cur_l, base_l = get(current, "latency_ms.mean"), get(baseline, "latency_ms.mean")
    if cur_l and base_l and cur_l > base_l * LATENCY_FACTOR:
        failures.append("latency_ms.mean")
        print(f"latency mean {cur_l:.0f} ms > {LATENCY_FACTOR} x baseline {base_l:.0f} ms  REGRESSION")
    if failures:
        print("FAILED:", ", ".join(failures))
        sys.exit(1)
    print("quality gate passed")


if __name__ == "__main__":
    main()
