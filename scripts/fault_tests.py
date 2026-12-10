"""Reliability and fault-tolerance tests (assignment section 9).

Each scenario injects a failure into the running compose stack while background traffic
hits the API, then checks the expected behaviour and records evidence. Standard library
only; run on the host:

    python scripts/fault_tests.py                 # all scenarios
    python scripts/fault_tests.py --only qdrant,llm

Writes reports/fault_tests.md and reports/fault_tests.json.

Scenarios
  embedding   stop one embedding replica  -> requests routed to the remaining replica(s)
  qdrant      stop one of three Qdrant nodes -> retrieval continues (replication_factor=2)
  llm         LLM API unavailable (mock-llm "down") -> bounded retries, graceful 503, circuit breaker
  invalid     upload a corrupt PDF -> failure logged, worker keeps running
  duplicate   upload an already indexed PDF -> skipped, no new points
  overload    burst of 300 concurrent requests -> load balancing / controlled 503 backpressure
  abstain     questions with no relevant context -> abstention, no unsupported answer
  ingest_online  re-index the whole corpus while serving queries -> online availability
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = os.getenv("API_URL", "http://localhost:8080")
QDRANT = os.getenv("QDRANT_URL", "http://localhost:6333")
QUESTIONS = [
    "What risks are covered under the motor insurance policy?",
    "Does home insurance cover theft? What conditions apply?",
    "Does international travel insurance cover medical emergencies?",
    "What documents are required to submit a motor insurance claim?",
]


# ----------------------------------------------------------------------------- helpers
def http(method: str, url: str, body: dict | bytes | None = None, headers: dict | None = None,
         timeout: float = 120) -> tuple[int, dict | str]:
    data = None
    hdrs = dict(headers or {})
    if isinstance(body, dict):
        data = json.dumps(body).encode()
        hdrs["Content-Type"] = "application/json"
    elif isinstance(body, bytes):
        data = body
    req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
            return r.status, (json.loads(raw) if raw.startswith(("{", "[")) else raw)
    except urllib.error.HTTPError as e:
        raw = e.read().decode()
        try:
            return e.code, json.loads(raw)
        except json.JSONDecodeError:
            return e.code, raw
    except Exception as e:  # connection refused, timeout
        return 0, repr(e)


def query(q: str, use_cache: bool = False) -> tuple[int, dict | str, float]:
    t0 = time.perf_counter()
    status, body = http("POST", f"{API}/query", {"question": q, "use_cache": use_cache})
    return status, body, (time.perf_counter() - t0) * 1000


def upload(name: str, content: bytes) -> tuple[int, dict | str]:
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n"
            f"Content-Type: application/pdf\r\n\r\n").encode() + content + f"\r\n--{boundary}--\r\n".encode()
    return http("POST", f"{API}/ingest", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})


def compose(*args: str, check: bool = False) -> str:
    r = subprocess.run(["docker", "compose", *args], cwd=ROOT, text=True, capture_output=True)
    if check and r.returncode:
        raise RuntimeError(r.stderr)
    return r.stdout.strip()


def docker(*args: str) -> str:
    return subprocess.run(["docker", *args], text=True, capture_output=True).stdout.strip()


def containers(service: str) -> list[str]:
    return [c for c in compose("ps", "-q", service).splitlines() if c]


def points(collection: str = "policies") -> int:
    s, b = http("GET", f"{QDRANT}/collections/{collection}")
    return b["result"]["points_count"] if s == 200 else -1


def recent_logs(service: str, contains: str, since: str = "3m") -> list[dict]:
    out = compose("logs", "--no-log-prefix", "--since", since, service)
    rows = []
    for line in out.splitlines():
        if contains in line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                rows.append({"raw": line})
    return rows


class Traffic(threading.Thread):
    """Closed-loop background traffic; records status codes over time."""

    def __init__(self, workers: int = 4) -> None:
        super().__init__(daemon=True)
        self.workers = workers
        self.results: list[tuple[float, int, float]] = []
        self.stop_evt = threading.Event()

    def run(self) -> None:
        def loop(i: int) -> None:
            k = i
            while not self.stop_evt.is_set():
                s, _, ms = query(QUESTIONS[k % len(QUESTIONS)])
                self.results.append((time.time(), s, ms))
                k += 1

        with cf.ThreadPoolExecutor(self.workers) as ex:
            for i in range(self.workers):
                ex.submit(loop, i)

    def stop(self) -> dict:
        self.stop_evt.set()
        time.sleep(1)
        n = len(self.results)
        ok = sum(1 for _, s, _ in self.results if s == 200)
        codes: dict[str, int] = {}
        for _, s, _ in self.results:
            codes[str(s)] = codes.get(str(s), 0) + 1
        lat = sorted(ms for _, s, ms in self.results if s == 200)
        return {"requests": n, "success": ok, "success_rate": round(ok / n, 4) if n else None, "status_codes": codes,
                "p50_ms": round(lat[len(lat) // 2], 1) if lat else None,
                "p95_ms": round(lat[int(len(lat) * 0.95) - 1], 1) if lat else None}


# ----------------------------------------------------------------------------- scenarios
def s_embedding() -> dict:
    ids = containers("embedding")
    if len(ids) < 2:
        compose("up", "-d", "--no-recreate", "--scale", "embedding=2", "embedding")
        time.sleep(40)
        ids = containers("embedding")
    traffic = Traffic(4)
    traffic.start()
    time.sleep(10)
    victim = ids[0]
    docker("stop", "-t", "0", victim)
    t_fail = time.time()
    time.sleep(30)
    stats = traffic.stop()
    after = [s for t, s, _ in traffic.results if t > t_fail + 5]
    docker("start", victim)
    passed = bool(after) and sum(1 for s in after if s == 200) / len(after) >= 0.99
    return {"passed": passed, "expected": "requests routed to the remaining embedding replica",
            "stopped_container": victim[:12], "traffic": stats,
            "success_rate_after_failure": round(sum(1 for s in after if s == 200) / len(after), 4) if after else None}


def s_qdrant() -> dict:
    victim = containers("qdrant-3")
    before = points()
    traffic = Traffic(4)
    traffic.start()
    time.sleep(10)
    compose("stop", "-t", "0", "qdrant-3")
    t_fail = time.time()
    time.sleep(40)
    s, cluster = http("GET", f"{QDRANT}/collections/policies/cluster")
    stats = traffic.stop()
    after = [s for t, s, _ in traffic.results if t > t_fail + 10]
    during_points = points()
    compose("start", "qdrant-3")
    time.sleep(20)
    rate = sum(1 for s in after if s == 200) / len(after) if after else 0
    return {"passed": rate >= 0.95, "expected": "retrieval continues from surviving replicas (3 shards x RF 2)",
            "points_before": before, "points_while_node_down": during_points, "traffic": stats,
            "success_rate_after_failure": round(rate, 4), "stopped": "qdrant-3",
            "cluster_view": cluster if isinstance(cluster, dict) else str(cluster)[:300],
            "note": "nginx skips the dead node; shards whose replica lived on qdrant-3 are served by the other replica"}


def s_llm() -> dict:
    gen_env = compose("exec", "-T", "generation", "printenv", "LLM_BASE_URL")
    if "mock-llm" not in gen_env:
        return {"passed": None, "skipped": "generation is not using mock-llm; set LLM_BASE_URL=http://mock-llm:8000/v1"}
    compose("exec", "-T", "mock-llm", "python", "-c",
            "import urllib.request,json;urllib.request.urlopen(urllib.request.Request('http://localhost:8000/admin/config',"
            "data=json.dumps({'down':True}).encode(),headers={'Content-Type':'application/json'}))")
    results = []
    for i in range(8):
        s, b, ms = query(f"{QUESTIONS[i % 4]} (variant {i})")
        results.append({"status": s, "ms": round(ms), "detail": b.get("detail") if isinstance(b, dict) else str(b)[:120]})
    compose("exec", "-T", "mock-llm", "python", "-c",
            "import urllib.request,json;urllib.request.urlopen(urllib.request.Request('http://localhost:8000/admin/config',"
            "data=json.dumps({'down':False}).encode(),headers={'Content-Type':'application/json'}))")
    retries = recent_logs("generation", "LLM call failed, retrying", "2m")
    breaker = recent_logs("generation", "circuit breaker opened", "2m")
    time.sleep(22)  # let the breaker close
    s, b, ms = query(QUESTIONS[0] + " (recovery)")
    graceful = all(r["status"] == 503 for r in results)
    return {"passed": graceful and s == 200, "expected": "bounded retries then graceful 503; recovery afterwards",
            "responses_while_down": results, "retry_log_lines": len(retries), "circuit_breaker_opened": bool(breaker),
            "fast_fail_after_breaker_ms": [r["ms"] for r in results[-3:]], "recovery_status": s}


def _mock_config(cfg: dict) -> None:
    compose("exec", "-T", "mock-llm", "python", "-c",
            "import urllib.request,json;urllib.request.urlopen(urllib.request.Request('http://localhost:8000/admin/config',"
            f"data=json.dumps({cfg!r}).encode(),headers={{'Content-Type':'application/json'}}))")


def s_quota() -> dict:
    # Reproduces the incident of 2026-12-08: the provider's daily token quota runs out (429 "tokens per
    # day", long Retry-After). Retrying inside the request cannot help, so generation must fail fast,
    # open the breaker for the provider-stated period and pass that Retry-After on to the client.
    gen_env = compose("exec", "-T", "generation", "printenv", "LLM_BASE_URL")
    if "mock-llm" not in gen_env:
        return {"passed": None, "skipped": "generation is not using mock-llm; set LLM_BASE_URL=http://mock-llm:8000/v1"}
    _mock_config({"quota_exhausted": True, "quota_retry_after": 25})
    results = []
    for i in range(5):
        req = urllib.request.Request(f"{API}/query", method="POST", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"question": f"{QUESTIONS[i % 4]} (quota {i})",
                                                      "use_cache": False}).encode())
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                s, ra, detail = r.status, r.headers.get("Retry-After"), "answered"
        except urllib.error.HTTPError as e:
            s, ra, detail = e.code, e.headers.get("Retry-After"), e.read().decode()[:150]
        results.append({"status": s, "ms": round((time.perf_counter() - t0) * 1000), "retry_after": ra,
                        "detail": detail})
    _mock_config({"quota_exhausted": False})
    tripped = recent_logs("generation", "provider quota exhausted", "2m")
    retries = recent_logs("generation", "LLM call failed, retrying", "1m")
    time.sleep(27)  # provider-stated wait, then the breaker closes
    s, b, ms = query(QUESTIONS[0] + " (after quota reset)")
    fast = all(r["status"] == 503 and r["ms"] < 3000 for r in results)
    return {"passed": fast and bool(tripped) and s == 200,
            "expected": "daily-quota 429: no futile retries, fast 503 + Retry-After, recovery after the window",
            "responses_while_exhausted": results, "breaker_tripped": bool(tripped), "retry_log_lines": len(retries),
            "recovery_status": s, "recovery_ms": round(ms)}


def s_invalid() -> dict:
    workers_before = containers("ingestion-worker")
    s, b = upload(f"corrupt-{uuid.uuid4().hex[:6]}.pdf", b"%PDF-1.4\nthis is not really a pdf\n%%EOF")
    time.sleep(15)
    logs = recent_logs("ingestion-worker", "ingestion failed permanently", "1m")
    workers_after = containers("ingestion-worker")
    status = compose("ps", "--format", "{{.Service}} {{.Status}}", "ingestion-worker")
    st, info = http("GET", f"{API}/ingest/status")
    return {"passed": s == 202 and bool(logs) and len(workers_after) == len(workers_before) and "Restarting" not in status,
            "expected": "failure logged + recorded in DLQ, worker keeps running", "upload_status": s,
            "failure_log": logs[-1] if logs else None, "worker_status": status.splitlines(),
            "recent_failures": info.get("recent_failures", [])[:2] if isinstance(info, dict) else None}


def s_duplicate() -> dict:
    pdf = ROOT / "data" / "raw" / "Motor-Insurance-Policy-Wording.pdf"
    before = points()
    s, b = upload(pdf.name, pdf.read_bytes())
    s2, b2 = upload("motor-copy.pdf", pdf.read_bytes())  # same bytes, different name
    time.sleep(15)
    after = points()
    logs = recent_logs("ingestion-worker", "duplicate", "1m")
    return {"passed": before == after and len(logs) >= 2, "expected": "duplicate detected by SHA-256, nothing re-indexed",
            "points_before": before, "points_after": after, "duplicate_log_lines": [l.get("msg") for l in logs]}


def s_overload() -> dict:
    n = 300
    t0 = time.time()
    with cf.ThreadPoolExecutor(n) as ex:
        res = list(ex.map(lambda i: query(QUESTIONS[i % 4] + f" #{i % 7}"), range(n)))
    elapsed = time.time() - t0
    codes: dict[str, int] = {}
    for s, _, _ in res:
        codes[str(s)] = codes.get(str(s), 0) + 1
    crashed = [l for l in compose("ps", "--format", "{{.Service}} {{.Status}}").splitlines() if "Restarting" in l or "Exited (1" in l]
    lat = sorted(ms for s, _, ms in res if s == 200)
    return {"passed": not crashed and codes.get("0", 0) == 0 and set(codes) <= {"200", "503"},
            "expected": "requests are served or rejected fast with 503 + Retry-After; nothing crashes",
            "concurrent_requests": n, "status_codes": codes, "elapsed_s": round(elapsed, 1),
            "p50_ms_ok": round(lat[len(lat) // 2]) if lat else None, "crashed_services": crashed}


def s_abstain() -> dict:
    # Out-of-domain questions must be stopped by gate 1 (similarity threshold, no LLM call).
    # In-domain but unanswerable questions pass gate 1 and rely on gate 2 (the LLM replying
    # INSUFFICIENT_CONTEXT), which only a real LLM can exercise; the mock always answers.
    gate1 = ["What is the price of Bitcoin today?", "Who won the 2022 FIFA World Cup?"]
    gate2 = ["Does travel insurance cover damage to a spacecraft?",
             "What is the premium amount for a 2023 Honda Civic under the motor policy?"]
    real_llm = "mock-llm" not in compose("exec", "-T", "generation", "printenv", "LLM_BASE_URL")
    out = []
    for q in gate1 + gate2:
        s, b, ms = query(q)
        out.append({"question": q, "status": s, "abstained": b.get("abstained") if isinstance(b, dict) else None,
                    "reason": b.get("abstain_reason") if isinstance(b, dict) else None,
                    "top_score": round(b.get("top_score", 0), 3) if isinstance(b, dict) else None,
                    "ms": round(ms)})
    ok1 = all(o["abstained"] and o["reason"] == "no_relevant_context" for o in out[:2])
    ok2 = all(o["abstained"] for o in out[2:]) if real_llm else None
    return {"passed": ok1 and (ok2 is not False), "expected": "abstain instead of answering without support",
            "gate1_out_of_domain_ok": ok1, "gate2_llm_ok": ok2 if real_llm else "not testable with mock LLM",
            "llm": "real" if real_llm else "mock", "results": out}


def s_ingest_online() -> dict:
    coll = f"online_test_{uuid.uuid4().hex[:6]}"
    traffic = Traffic(4)
    traffic.start()
    time.sleep(5)
    s, b = http("POST", f"{API}/ingest/reindex", {"collection": coll, "chunk_size": 384, "chunk_overlap": 0.1})
    t0 = time.time()
    done = 0
    while time.time() - t0 < 600:
        st, info = http("GET", f"{API}/ingest/status?collection={coll}")
        done = len(info.get("documents", {})) if isinstance(info, dict) else 0
        if done >= 5:
            break
        time.sleep(3)
    took = time.time() - t0
    stats = traffic.stop()
    http("DELETE", f"{QDRANT}/collections/{coll}")
    return {"passed": done >= 5 and (stats["success_rate"] or 0) >= 0.99,
            "expected": "queries keep succeeding while the corpus is re-indexed",
            "reindex_seconds": round(took, 1), "documents_indexed": done, "traffic_during_ingestion": stats}


SCENARIOS = {"embedding": s_embedding, "qdrant": s_qdrant, "llm": s_llm, "quota": s_quota, "invalid": s_invalid,
             "duplicate": s_duplicate, "overload": s_overload, "abstain": s_abstain, "ingest_online": s_ingest_online}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated scenario names")
    args = ap.parse_args()
    names = args.only.split(",") if args.only else list(SCENARIOS)
    report: dict[str, dict] = {}
    for name in names:
        print(f"=== {name}")
        try:
            report[name] = SCENARIOS[name]()
        except Exception as exc:
            report[name] = {"passed": False, "error": repr(exc)}
        print(json.dumps(report[name], indent=2, default=str)[:2000])
        time.sleep(5)
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    prev = json.loads((out / "fault_tests.json").read_text()) if (out / "fault_tests.json").exists() else {}
    prev.update(report)
    (out / "fault_tests.json").write_text(json.dumps(prev, indent=2, default=str))
    lines = ["# Fault-tolerance test results", "", "| Scenario | Expected behaviour | Result |", "|---|---|---|"]
    for k, v in prev.items():
        res = "PASS" if v.get("passed") else ("SKIPPED" if v.get("passed") is None else "FAIL")
        lines.append(f"| {k} | {v.get('expected', v.get('skipped', ''))} | {res} |")
    lines += ["", "Full evidence (status codes, latencies, log lines) is in `fault_tests.json`."]
    (out / "fault_tests.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
