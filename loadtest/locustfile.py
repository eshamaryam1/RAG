"""Locust workload for the RAG query API.

Each simulated user loops: pick a realistic insurance question -> POST /query -> think.
Caching is disabled by default so every request exercises the full pipeline
(embedding -> Qdrant -> LLM); set LOCUST_USE_CACHE=true to measure the cached path.
503 responses (backpressure / LLM unavailable) are counted as failures.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

from locust import HttpUser, between, events, task

USE_CACHE = os.getenv("LOCUST_USE_CACHE", "false").lower() == "true"

QUESTIONS = [
    "What risks are covered under the motor insurance policy?",
    "What are the major exclusions under the home insurance policy?",
    "Does international travel insurance cover medical emergencies?",
    "What documents are required to submit a motor insurance claim?",
    "Does motor insurance cover damage caused by flooding?",
    "What is the difference between domestic and international travel insurance coverage?",
    "Under what circumstances can an insurance claim be rejected?",
    "Does home insurance cover theft? What conditions apply?",
    "Does travel insurance cover damage to a spacecraft?",
    "What is the price of Bitcoin today?",
]
_ds = Path(__file__).resolve().parent.parent / "evaluation" / "dataset.jsonl"
for p in (_ds, Path("/mnt/evaluation/dataset.jsonl")):
    if p.exists():
        QUESTIONS += [json.loads(l)["question"] for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        break


class RagUser(HttpUser):
    wait_time = between(0.5, 1.5)

    @task
    def query(self) -> None:
        q = random.choice(QUESTIONS)
        with self.client.post("/query", json={"question": q, "use_cache": USE_CACHE},
                              name="/query", catch_response=True, timeout=120) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
                return
            try:
                body = resp.json()
            except ValueError:
                resp.failure("invalid JSON")
                return
            if "answer" not in body:
                resp.failure("no answer field")
            else:
                resp.success()


@events.init_command_line_parser.add_listener
def _(parser):  # noqa: D401 - allow `--tags` style passthrough without errors
    parser.add_argument("--scenario", default="", help="label stored with results")
