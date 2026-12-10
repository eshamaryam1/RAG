"""Block until the stack is serving and the default collection is fully indexed.

    python scripts/wait_ready.py --timeout 900
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request

API = os.getenv("API_URL", "http://localhost:8080")


def get(url: str):
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.loads(r.read().decode())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--docs", type=int, default=5)
    args = ap.parse_args()
    t0 = time.time()
    last = ""
    while time.time() - t0 < args.timeout:
        try:
            st = get(f"{API}/ingest/status")
            n = len(st["documents"])
            msg = f"indexed {n}/{args.docs} documents, queue={st['queue']}"
            if n >= args.docs:
                print(msg, "- ready")
                return
        except Exception as exc:
            msg = f"waiting for API: {type(exc).__name__}"
        if msg != last:
            print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)
            last = msg
        time.sleep(5)
    print("timed out", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()
