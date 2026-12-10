"""Scalability benchmark: 1 / 2 / 4 replicas x 5 workloads (1, 10, 25, 50, 100 users).

For each replica count the stateless tiers (api, retrieval, embedding, generation) are
scaled with `docker compose up --scale`, then Locust runs headless inside the compose
network for each workload while `docker stats` samples per-service CPU/memory.

    python loadtest/run_scaling.py --label mock          # simulated LLM (infrastructure)
    python loadtest/run_scaling.py --label groq --users 1,2,5 --replicas 1 --duration 60   # real LLM

Results: loadtest/results/<label>/summary.csv (+ raw Locust CSVs, docker stats samples).
Run loadtest/plot_results.py afterwards for the comparison graphs.
Only standard library: runs on the host next to Docker.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIERS = ["api", "retrieval", "embedding", "generation"]


def sh(cmd: list[str], check: bool = True, capture: bool = False) -> str:
    res = subprocess.run(cmd, cwd=ROOT, check=check, text=True, capture_output=capture)
    return res.stdout if capture else ""


def wait_healthy(n: int, timeout: int = 240) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        out = sh(["docker", "compose", "ps", "--format", "json"], capture=True)
        rows = [json.loads(l) for l in out.splitlines() if l.strip()] if not out.strip().startswith("[") else json.loads(out)
        ok = all(sum(1 for r in rows if r.get("Service") == t and "healthy" in r.get("Status", "")) >= n for t in TIERS)
        if ok:
            time.sleep(8)  # let nginx re-resolve DNS and Prometheus discover targets
            return
        time.sleep(3)
    raise TimeoutError("replicas did not become healthy")


def _parse_mem(s: str) -> float:
    m = re.match(r"([\d.]+)\s*([KMG]i?B|B)", s.strip())
    if not m:
        return 0.0
    v, unit = float(m.group(1)), m.group(2)
    return v * {"B": 1 / 2**20, "KiB": 1 / 1024, "KB": 1 / 1024, "MiB": 1, "MB": 1, "GiB": 1024, "GB": 1024}[unit]


class StatsSampler(threading.Thread):
    """Samples `docker stats` and aggregates CPU% / memory per compose service."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.samples: list[dict] = []
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            out = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{json .}}"],
                                 text=True, capture_output=True).stdout
            agg_cpu: dict[str, float] = defaultdict(float)
            agg_mem: dict[str, float] = defaultdict(float)
            for line in out.splitlines():
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                name = d.get("Name", "")
                m = re.match(r"ragops-(.+?)-\d+$", name)
                if not m:
                    continue
                svc = m.group(1)
                agg_cpu[svc] += float(d.get("CPUPerc", "0%").rstrip("%") or 0)
                agg_mem[svc] += _parse_mem(d.get("MemUsage", "0B / 0B").split("/")[0])
            if agg_cpu:
                self.samples.append({"t": time.time(), "cpu": dict(agg_cpu), "mem": dict(agg_mem)})
            self._halt.wait(2)

    def stop(self) -> dict:
        self._halt.set()
        self.join(timeout=30)
        if not self.samples:
            return {}
        services = {s for smp in self.samples for s in smp["cpu"]}
        res = {}
        for s in services:
            cpus = [smp["cpu"].get(s, 0) for smp in self.samples]
            mems = [smp["mem"].get(s, 0) for smp in self.samples]
            res[s] = {"cpu_avg_pct": sum(cpus) / len(cpus), "cpu_max_pct": max(cpus),
                      "mem_avg_mib": sum(mems) / len(mems), "mem_max_mib": max(mems)}
        return res


def run_locust(users: int, duration: int, prefix: str, runner: str, host: str) -> dict:
    spawn = max(1, min(users, 20))
    common = ["--headless", "-u", str(users), "-r", str(spawn), "-t", f"{duration}s", "--only-summary",
              "--stop-timeout", "30"]
    if runner == "docker":   # Locust inside the compose network
        sh(["docker", "compose", "--profile", "loadtest", "run", "--rm", "-T", "locust",
            "-f", "/mnt/locust/locustfile.py", "--host", "http://gateway:80", *common,
            "--csv", f"/mnt/locust/{prefix}"], check=False)
    else:                    # Locust on the host, through the published gateway port
        sh([sys.executable, "-m", "locust", "-f", str(ROOT / "loadtest" / "locustfile.py"), "--host", host,
            *common, "--csv", str(ROOT / "loadtest" / prefix)], check=False)
    stats_file = ROOT / "loadtest" / f"{prefix}_stats.csv"
    with stats_file.open() as f:
        rows = list(csv.DictReader(f))
    agg = next(r for r in rows if r["Name"] == "Aggregated")
    n = int(agg["Request Count"])
    fails = int(agg["Failure Count"])
    return {"requests": n, "failures": fails, "error_rate": fails / n if n else 0.0,
            "rps": float(agg["Requests/s"]), "avg_ms": float(agg["Average Response Time"]),
            "p50_ms": float(agg["50%"]), "p95_ms": float(agg["95%"]), "p99_ms": float(agg["99%"]),
            "max_ms": float(agg["Max Response Time"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="mock")
    ap.add_argument("--replicas", default="1,2,4")
    ap.add_argument("--users", default="1,10,25,50,100")
    ap.add_argument("--duration", type=int, default=60)
    ap.add_argument("--tiers", default=",".join(TIERS), help="tiers to scale together")
    ap.add_argument("--runner", choices=["host", "docker"], default="host",
                    help="run Locust on the host (pip install locust) or in the compose network")
    ap.add_argument("--host", default="http://localhost:8080")
    args = ap.parse_args()
    tiers = args.tiers.split(",")
    out_dir = ROOT / "loadtest" / "results" / args.label
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    rows = []
    for n in [int(x) for x in args.replicas.split(",")]:
        print(f"=== scaling {tiers} to {n} replica(s)", flush=True)
        scale = sum((["--scale", f"{t}={n}"] for t in tiers), [])
        sh(["docker", "compose", "up", "-d", "--no-recreate", "--no-build", *scale, *tiers])
        wait_healthy(n if set(tiers) == set(TIERS) else 1)
        for u in [int(x) for x in args.users.split(",")]:
            print(f"--- {n} replicas, {u} users, {args.duration}s")
            sampler = StatsSampler()
            sampler.start()
            prefix = f"results/{args.label}/raw/r{n}_u{u}"
            res = run_locust(u, args.duration, prefix, args.runner, args.host)
            usage = sampler.stop()
            row = {"label": args.label, "replicas": n, "users": u, **res}
            for svc in ["api", "retrieval", "embedding", "generation", "qdrant-1", "qdrant-2", "qdrant-3", "gateway",
                        "mock-llm", "redis"]:
                if svc in usage:
                    row[f"{svc}_cpu_pct"] = round(usage[svc]["cpu_avg_pct"], 1)
                    row[f"{svc}_mem_mib"] = round(usage[svc]["mem_avg_mib"], 1)
            (out_dir / "raw" / f"r{n}_u{u}_docker_stats.json").write_text(json.dumps(usage, indent=2))
            rows.append(row)
            with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:   # survive an interrupted matrix
                f.write(json.dumps(row) + "\n")
            print(json.dumps({k: row[k] for k in ("replicas", "users", "rps", "avg_ms", "p95_ms", "error_rate")}), flush=True)
            time.sleep(10)  # cool-down between scenarios
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("label", "replicas", "users"), k))
    with (out_dir / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", out_dir / "summary.csv")


if __name__ == "__main__":
    main()
