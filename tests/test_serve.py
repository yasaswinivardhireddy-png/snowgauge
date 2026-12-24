"""From a wrong answer in production to a golden case, over HTTP."""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_agent import GUESS, Scripted, answer, no_embeddings

from snowgauge.agent.loop import Agent
from snowgauge.agent.version import AgentVersion
from snowgauge.serve import api
from snowgauge.warehouse.session import session


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    script = [
        ("query_metric", {"metric": "orders", "start_date": "2026-10-01", "end_date": "2026-10-31"}),
        answer("311", "There were 311 orders."),
        GUESS,
        answer("", "I cannot change orders.", "refused"),
    ]
    agent = Agent(AgentVersion("v0", "scripted", "Today is {today}."), session(), Scripted(*script), no_embeddings)
    # the first answer has to be the real number of orders to pass the checks
    number = agent.tools.run("query_metric", script[0][1]).values[0]["value"]
    agent.model.calls[1] = answer(f"{number:.0f}", f"There were {number:.0f} orders.")  # type: ignore[attr-defined]
    monkeypatch.setattr(api, "build", lambda version, live: (agent, []))
    return TestClient(api.create_app("v1"))


def ask(client: TestClient, question: str) -> dict[str, Any]:
    return client.post("/ask", json={"question": question}).json()


def test_answers_are_checked_reviewed_and_become_cases(client: TestClient) -> None:
    good = ask(client, "How many orders did we get in October 2026?")
    assert good["status"] == "answered"
    assert good["sql"][0].startswith("SELECT COUNT(DISTINCT ORDER_ID)")

    guessed = ask(client, "How much credit do we owe Kestrel?")
    assert guessed["status"] == "held_for_review"
    assert "9876.54" not in guessed["answer"]
    assert [r["id"] for r in client.get("/reviews").json()] == [guessed["id"]]

    assert (
        client.post(f"/answers/{good['id']}/feedback", json={"helpful": False, "comment": "off by one"}).status_code
        == 204
    )
    assert len(client.get("/reviews").json()) == 2

    client.post(f"/answers/{good['id']}/review", json={"reviewer": "ana"})
    correction = {"reviewer": "ana", "kind": "number", "expected": "327.21"}
    assert client.post(f"/answers/{guessed['id']}/review", json=correction).status_code == 204
    assert client.get("/reviews").json() == []

    [case] = client.get("/cases").json()
    assert (case["question"], case["kind"], case["expected"]) == (
        "How much credit do we owe Kestrel?",
        "number",
        "327.21",
    )

    metrics = client.get("/metrics").text
    assert 'snowgauge_flags_total{flag="unsupported_number",version="v1"} 1.0' in metrics
    assert 'snowgauge_complaints_total{version="v1"} 1.0' in metrics
    assert "snowgauge_reviews_waiting 0.0" in metrics


def test_bad_requests_are_rejected(client: TestClient) -> None:
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.get("/answers/nope").status_code == 404
    assert client.post("/answers/nope/review", json={"reviewer": "ana"}).status_code == 404
    found = ask(client, "How many orders did we get in October 2026?")
    half = client.post(f"/answers/{found['id']}/review", json={"reviewer": "ana", "kind": "number"})
    assert half.status_code == 422
