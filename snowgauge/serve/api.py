"""The HTTP API: questions, feedback, reviews and metrics."""

import os
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, HTTPException, Request, Response
from opentelemetry import trace as otel
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from ..agent.models import ModelError
from ..agent.version import load
from ..evals.run import build
from .store import AnswerStore, NotFound
from .telemetry import configure


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Reply(BaseModel):
    id: str
    status: str  # answered, not_available, refused or held_for_review
    answer: str
    value: str
    sources: list[str]
    sql: list[str]


class Feedback(BaseModel):
    helpful: bool
    comment: str = Field(default="", max_length=500)


class Review(BaseModel):
    reviewer: str = Field(min_length=1, max_length=100)
    kind: str | None = None
    expected: str | None = None


def create_app(version: str, live: bool = True, store: AnswerStore | None = None) -> FastAPI:
    configure()
    agent, _ = build(load(version), live)
    sample = float(os.environ.get("SNOWGAUGE_REVIEW_SAMPLE", "0.1"))
    answers = store or AnswerStore(os.environ.get("SNOWGAUGE_DB", ":memory:"), sample)
    app = FastAPI(title="Snowgauge", version=version)

    registry = CollectorRegistry()
    outcomes = Counter("snowgauge_answers", "Answers by result", ["version", "status"], registry=registry)
    flags = Counter("snowgauge_flags", "Checks that failed", ["version", "flag"], registry=registry)
    tokens = Counter("snowgauge_tokens", "Tokens used", ["version", "direction"], registry=registry)
    seconds = Histogram("snowgauge_answer_seconds", "Time to answer", ["version"], registry=registry,
                        buckets=(1, 2, 5, 10, 20, 40, 80, 160))  # fmt: skip
    complaints = Counter("snowgauge_complaints", "Answers that users called wrong", ["version"], registry=registry)
    queue = Gauge("snowgauge_reviews_waiting", "Answers that wait for a person", registry=registry)
    queue.set_function(lambda: len(answers.waiting(1000)))

    @app.middleware("http")
    async def no_sniffing(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(NotFound)
    async def not_found(_: Request, __: Exception) -> Response:
        return Response('{"detail":"there is no such answer"}', 404, media_type="application/json")

    @app.post("/ask")
    def ask(body: Question) -> Reply:
        try:
            trace = agent.ask(body.question)
        except ModelError as error:
            raise HTTPException(503, "the model is not available") from error
        answer_id = answers.add(trace)
        outcomes.labels(version, trace.status).inc()
        for flag in trace.flags:
            flags.labels(version, flag).inc()
        tokens.labels(version, "input").inc(sum(step.prompt_tokens for step in trace.steps))
        tokens.labels(version, "output").inc(sum(step.completion_tokens for step in trace.steps))
        seconds.labels(version).observe(trace.seconds)
        otel.get_current_span().set_attribute("snowgauge.answer_id", answer_id)
        sources = list(dict.fromkeys(chunk.split("#")[0] for step in trace.steps for chunk in step.chunks))
        sql = [step.sql for step in trace.steps if step.sql]
        if trace.flags:
            held = "This answer did not pass the automatic checks. A colleague will look at it."
            return Reply(id=answer_id, status="held_for_review", answer=held, value="", sources=sources, sql=sql)
        return Reply(
            id=answer_id, status=trace.status, answer=trace.answer, value=trace.value, sources=sources, sql=sql
        )

    @app.get("/answers/{answer_id}")
    def details(answer_id: str) -> dict[str, object]:
        return answers.get(answer_id)

    @app.post("/answers/{answer_id}/feedback", status_code=204)
    def feedback(answer_id: str, body: Feedback) -> None:
        answers.get(answer_id)
        if not body.helpful:
            complaints.labels(version).inc()
            answers.complain(answer_id, body.comment)

    @app.get("/reviews")
    def reviews() -> list[dict[str, object]]:
        return answers.waiting()

    @app.post("/answers/{answer_id}/review", status_code=204)
    def review(answer_id: str, body: Review) -> None:
        try:
            answers.review(answer_id, body.reviewer, body.kind, body.expected)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/cases")
    def cases() -> list[dict[str, object]]:
        """Reviewed answers as golden cases, ready to be added to evals/golden/traces.jsonl."""
        return [case.to_dict() for case in answers.cases()]

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": version}

    return app
