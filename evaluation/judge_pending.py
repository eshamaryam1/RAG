"""Judge saved answers as they appear: for each result folder given, wait until its
`responses.json` exists (written by run_eval.py right after the query phase), then run
`run_eval.py --judge-only` on it. Lets generation and judging (separate provider quotas)
proceed in parallel.

    python judge_pending.py A_c256_judged C_c1024_judged ... --ids @subset_experiments.txt
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent


def _complete(name: str) -> bool:
    """Answers saved and the generation run had no failed queries (a quota stop is re-run)."""
    d = HERE / "results" / name
    try:
        return (d / "responses.json").exists() and json.loads((d / "summary.json").read_text())["n_errors"] == 0
    except (OSError, ValueError, KeyError):
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--ids")
    ap.add_argument("--workers", default="1")
    ap.add_argument("--timeout", type=int, default=4 * 3600)
    args = ap.parse_args()
    t0 = time.time()
    for name in args.configs:
        saved = HERE / "results" / name / "responses.json"
        while not _complete(name):
            if time.time() - t0 > args.timeout:
                sys.exit(f"timed out waiting for {saved}")
            time.sleep(15)
        time.sleep(3)   # let the writer finish summary.json
        cmd = [sys.executable, str(HERE / "run_eval.py"), "--config", name, "--judge-only", "--workers", args.workers]
        if args.ids:
            cmd += ["--ids", args.ids]
        print(f"== judging {name}", flush=True)
        subprocess.run(cmd, check=False)
    subprocess.run([sys.executable, str(HERE / "report.py")], check=False)
    subprocess.run([sys.executable, str(HERE / "subset_compare.py"), *args.configs], check=False)


if __name__ == "__main__":
    main()
