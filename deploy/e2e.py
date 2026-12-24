"""End-to-end check of the running containers: answers, the review loop, traces in Phoenix and metrics in Prometheus."""

import json
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

API, PHOENIX, PROMETHEUS = "http://127.0.0.1:8000", "http://127.0.0.1:6006", "http://127.0.0.1:9090"
CASES = [json.loads(line) for line in (Path(__file__).parents[1] / "evals/golden/test.jsonl").open(encoding="utf-8")]


def wait_for(what: str, check: Callable[[], Any], seconds: int = 90) -> Any:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if result := check():
                return result
        except (httpx.HTTPError, KeyError, ValueError):
            pass
        time.sleep(2)
    raise SystemExit(f"timed out waiting for {what}")


def main() -> None:
    client = httpx.Client(timeout=60)
    replies = [(case, client.post(f"{API}/ask", json={"question": case["question"]}).json()) for case in CASES[:40]]
    statuses = Counter(reply["status"] for _, reply in replies)
    print("answers:", dict(statuses))
    assert statuses["answered"] >= 30

    case, reply = next((c, r) for c, r in replies if r["status"] == "answered" and c["kind"] == "number")
    print(f"asked: {case['question']}\nanswer: {reply['answer']}\nsql: {reply['sql']}")
    client.post(f"{API}/answers/{reply['id']}/feedback", json={"helpful": False, "comment": "wrong month"})
    assert reply["id"] in [item["id"] for item in client.get(f"{API}/reviews").json()]
    correction = {"reviewer": "e2e", "kind": "number", "expected": case["expected"]}
    assert client.post(f"{API}/answers/{reply['id']}/review", json=correction).status_code == 204
    assert client.get(f"{API}/cases").json()[-1]["question"] == case["question"]
    print("review loop: a complaint became a golden case")

    def spans() -> list[dict[str, Any]]:
        projects = client.get(f"{PHOENIX}/v1/projects").json()["data"]
        name = next(p["name"] for p in projects if p["name"] in ("snowgauge", "default"))
        return client.get(f"{PHOENIX}/v1/projects/{name}/spans", params={"limit": 200}).json()["data"]

    found = wait_for("spans in Phoenix", spans)
    kinds = Counter(span["span_kind"] for span in found)
    print("spans in Phoenix:", dict(kinds))
    assert {"AGENT", "LLM", "TOOL"} <= set(kinds)

    def scraped() -> float:
        query = {"query": "sum(snowgauge_answers_total)"}
        return float(client.get(f"{PROMETHEUS}/api/v1/query", params=query).json()["data"]["result"][0]["value"][1])

    print("answers counted by Prometheus:", wait_for("metrics", scraped))
    rules = client.get(f"{PROMETHEUS}/api/v1/rules").json()["data"]["groups"][0]["rules"]
    assert all(rule["health"] in ("ok", "unknown") for rule in rules), rules
    print(f"alert rules loaded: {len(rules)}")


if __name__ == "__main__":
    main()
