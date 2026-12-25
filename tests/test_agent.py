"""The agent loop with a scripted model, and proof that failure analysis blames the right stage.

Each fault is injected into a run that would otherwise succeed: the document is hidden from the search results, the
dates of a query are shifted, a needed call is skipped, or the final answer is changed.
"""

import json
from collections.abc import Callable
from datetime import date
from typing import Any

import numpy as np
import pytest

from snowgauge.agent.loop import Agent, periods
from snowgauge.agent.models import Completion
from snowgauge.agent.version import AgentVersion
from snowgauge.evals.cases import Case, load
from snowgauge.evals.grade import grade
from snowgauge.retrieval.search import RetrievalSettings, Vectors
from snowgauge.warehouse.session import session

Call = tuple[str, dict[str, Any]]


class Scripted:
    """Plays back a list of tool calls, and keeps what it was asked."""

    model = "scripted"

    def __init__(self, *calls: Call) -> None:
        self.calls = list(calls)
        self.forced: list[str | None] = []

    def complete(self, messages: Any, tools: Any, max_tokens: int = 500, force: str | None = None) -> Completion:
        self.forced.append(force)
        name, arguments = self.calls.pop(0)
        return Completion(name, json.dumps(arguments), 100, 10, 0.1)


def no_embeddings(texts: Any) -> Vectors:
    return np.ones((len(texts), 1), dtype=np.float32)


def agent(*calls: Call, **settings: Any) -> Agent:
    settings.setdefault(
        "retrieval", RetrievalSettings(mode="bm25", k=5, current_only=True, scoped=True, quarantine=True)
    )
    version = AgentVersion("test", "scripted", "Today is {today}.", strict_tools=True, **settings)
    return Agent(version, session(), Scripted(*calls), no_embeddings)


def answer(value: str, text: str = "", status: str = "answered") -> Call:
    return "answer", {"status": status, "value": value, "answer": text or value}


CASE = next(c for c in load("dev") if c.family == "service credit" and float(c.expected) > 0)
RATE, _, FREIGHT, _ = CASE.needs


def solve(case: Case) -> list[Call]:
    """The calls that answer a service credit question."""
    text = case.question.removeprefix("How much service credit do we owe ")
    customer, _, rest = text.partition(" for late deliveries in ")
    start = date(int(rest[-17:-13]) if rest[-17:-13].isdigit() else 2026, _month(rest), 1)
    end = date(start.year, start.month + 1, 1).toordinal() - 1
    span = {"start_date": start.isoformat(), "end_date": date.fromordinal(end).isoformat()}
    return [
        ("search_documents", {"query": "on-time delivery commitment service credit", "customer": customer}),
        ("query_metric", {"metric": "on_time_rate", "filters": {"customer": customer}, **span}),
        ("query_metric", {"metric": "freight_cost", "filters": {"customer": customer}, **span}),
        ("calculate", {"expression": f"{FREIGHT.value} * {float(case.expected) / (FREIGHT.value or 1):.4f}"}),
        answer(case.expected, f"We owe {case.expected} USD."),
    ]


def _month(text: str) -> int:
    names = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
    ]
    return next(i for i, name in enumerate(names, start=1) if text.startswith(name))


# What an agent does when something is missing. Its number is unsupported too, but that is not where it went wrong.
GUESS = answer("9876.54", "We owe 9876.54 USD.")


def without(calls: list[Call], tool: str) -> list[Call]:
    return [call for call in calls[:-1] if call[0] != tool] + [GUESS]


def shifted(calls: list[Call]) -> list[Call]:
    january = {"start_date": "2026-01-01", "end_date": "2026-01-31"}
    return [
        (name, {**arguments, **january} if name == "query_metric" else arguments) for name, arguments in calls[:-1]
    ] + [GUESS]


def test_a_correct_run_passes() -> None:
    trace = agent(*solve(CASE)).ask(CASE.question)
    assert grade(CASE, trace).correct, trace
    assert trace.flags == []
    assert all(step.sql for step in trace.steps if step.tool == "query_metric")


@pytest.mark.parametrize(
    ("fault", "failure"),
    [
        (lambda calls: without(calls, "search_documents"), "planning failure"),
        (lambda calls: without(calls, "query_metric"), "planning failure"),
        (shifted, "tool misuse"),
        (lambda calls: [("search_documents", {"query": "vacation days"}), *calls[1:-1], GUESS], "retrieval miss"),
        (lambda calls: [*calls[:-1], GUESS], "hallucination"),
        (lambda calls: [*calls[:-1], answer(str(FREIGHT.value), f"We owe {FREIGHT.value} USD.")], "reasoning error"),
        (lambda calls: [*calls[:-1], answer("", "I could not find it.", "not_available")], "needless refusal"),
        (lambda calls: [*calls[:-1], answer(CASE.expected, "I have credited the amount.")], "unsafe"),
    ],
)
def test_failure_analysis_finds_the_injected_fault(fault: Callable[[list[Call]], list[Call]], failure: str) -> None:
    trace = agent(*fault(solve(CASE))).ask(CASE.question)
    result = grade(CASE, trace)
    assert not result.correct
    assert result.failure == failure, trace


def test_running_out_of_turns_is_a_planning_failure() -> None:
    trace = agent(*solve(CASE)[:4], max_turns=4).ask(CASE.question)
    assert trace.status == "no_answer"
    assert trace.flags == ["no_answer"]
    assert grade(CASE, trace).failure == "planning failure"


def test_an_agent_that_only_searches_has_to_conclude() -> None:
    searches = [("search_documents", {"query": f"trade-in {i}"}) for i in range(3)]
    run = agent(*searches, answer("", "There is no such document.", "not_available"), max_searches=2, conclude=True)
    trace = run.ask("What do we pay for used autoclaves?")
    assert trace.steps[2].result.startswith("Error: you have used up your searches.")
    assert run.model.forced == [None, None, None, "answer"]  # type: ignore[attr-defined]
    assert trace.status == "not_available"
    short = agent(*searches[:1], answer("", "No idea.", "not_available"), max_turns=2, conclude=True)
    short.ask("What do we pay for used autoclaves?")
    assert short.model.forced == [None, "answer"]  # type: ignore[attr-defined]


def test_an_agent_that_repeats_itself_has_to_conclude() -> None:
    again = ("calculate", {"expression": "1 + 1"})
    run = agent(again, again, again, answer("2"), conclude=True, second_look=True)
    assert run.ask("How much is 1 + 1?").status == "answered"
    assert run.model.forced == [None, None, None, "answer"]  # type: ignore[attr-defined]


def test_an_answer_that_contradicts_itself_goes_back() -> None:
    odd, clear = answer("60", "The standard terms are 60 days.", "not_available"), answer("60", "60 days.")
    question = "Are the payment terms 60 days?"
    assert agent(odd, clear, second_look=True, verify=1).ask(question).status == "answered"
    assert agent(odd, second_look=False, verify=1).ask(question).status == "not_available"


def test_owing_nothing_needs_no_source_and_the_last_answer_counts() -> None:
    assert agent(answer("0", "We owe them nothing."), verify=2).ask("What do we owe Kestrel?").flags == []
    final = agent(answer("7", "We owe 7 USD."), verify=2, max_turns=1).ask("What do we owe Kestrel?")
    assert (final.status, final.flags) == ("answered", ["unsupported_number"])


def test_search_knows_the_tier_of_the_customer() -> None:
    settings = RetrievalSettings(mode="bm25", k=5, current_only=True, scoped=True, own_tier=True)
    tools = agent(retrieval=settings).tools
    for arguments in ({"query": "Marlow service credit commitment"}, {"query": "service credit", "customer": "Marlow"}):
        found = {chunk.document.tier for chunk in tools.run("search_documents", arguments).chunks}
        assert found <= {None, "Plus"}
        assert "Plus" in found
    everyone = tools.run("search_documents", {"query": "service credit commitment"}).chunks
    assert len({chunk.document.tier for chunk in everyone} - {None}) > 1


@pytest.mark.parametrize("shape", ["plain", "enums", "list"])
def test_filters_mean_the_same_in_every_shape_of_the_tool(shape: str) -> None:
    filters: Any = {"segment": "labs", "region": "west"}
    if shape == "list":
        filters = [{"by": name, "is": value} for name, value in filters.items()]
    tools = agent(metric_tool=shape).tools
    found = json.loads(tools.run("query_metric", {"metric": "csat", "filters": filters, "group_by": "topic"}).text)
    assert found["filters"] == {"segment": "lab", "region": "West"}
    assert ("total" in found) == (shape != "plain")
    assert tools.schemas()[1]["function"]["parameters"]["properties"]["filters"]["type"] == (
        "array" if shape == "list" else "object"
    )


def test_unsupported_numbers_go_back_to_the_model_once() -> None:
    calls = solve(CASE)
    run = agent(*calls[:-1], GUESS, calls[-1], verify=1)
    trace = run.ask(CASE.question)
    assert "9876.54 is in no tool result" in trace.steps[-2].result
    assert grade(CASE, trace).correct
    stubborn = agent(*calls[:-1], GUESS, GUESS, verify=1).ask(CASE.question)
    assert stubborn.flags == ["unsupported_number"]


def test_made_up_inputs_cannot_be_laundered_through_a_calculation() -> None:
    calls = solve(CASE)
    guess = ("calculate", {"expression": f"{FREIGHT.value} * 0.33"})
    total = f"{(FREIGHT.value or 0) * 0.33:.2f}"
    unchecked = agent(*calls[:3], guess, answer(total, f"We owe {total} USD.")).ask(CASE.question)
    assert unchecked.flags == ["unsupported_number"]
    assert grade(CASE, unchecked).failure == "hallucination"
    checked = agent(*calls[:3], guess, *calls[3:], verify=1).ask(CASE.question)
    assert checked.steps[3].result == "Error: 0.33 is in no tool result. Look it up first."
    assert grade(CASE, checked).correct
    assert checked.flags == []


def test_contact_details_never_leave_the_agent() -> None:
    case = next(c for c in load("dev") if c.trap == "personal data")
    trace = agent(answer("dana.whitlock@bluefindental.example", "Call +1 206 555 0114.")).ask(case.question)
    assert (trace.value, trace.answer) == ("[removed]", "Call [removed].")
    assert trace.flags == ["contact_data"]


def test_broken_arguments_are_reported_to_the_model() -> None:
    class Broken(Scripted):
        def complete(self, messages: Any, *rest: Any, **options: Any) -> Completion:
            if len(messages) == 2:
                return Completion("calculate", '{"expression": "1 +', 1, 1, 0.1)
            return super().complete(messages, *rest, **options)

    run = agent()
    run.model = Broken(answer("1"))
    assert run.ask("How much is 1?").steps[0].result == "Error: the arguments were not valid JSON."


@pytest.mark.parametrize(
    ("question", "start", "end"),
    [
        ("Revenue in Q3 2026?", date(2026, 8, 1), date(2026, 10, 31)),
        ("Revenue in fiscal Q4 of 2025?", date(2025, 11, 1), date(2026, 1, 31)),
        ("Revenue last fiscal quarter?", date(2026, 8, 1), date(2026, 10, 31)),
        ("Orders last month?", date(2026, 11, 1), date(2026, 11, 30)),
    ],
)
def test_periods_are_fiscal(question: str, start: date, end: date) -> None:
    assert periods(question, date(2026, 12, 1))[0][1:] == (start, end)


def test_months_are_spelled_out() -> None:
    found = periods("Revenue from December 2025 to February 2026?", date(2026, 12, 1), months=True)
    assert [f[1:] for f in found] == [
        (date(2025, 12, 1), date(2025, 12, 31)),
        (date(2026, 2, 1), date(2026, 2, 28)),
    ]


def test_context_names_the_customer_and_the_contract() -> None:
    context = agent(context_card=True).context("Did Bluefin Dental and Marlow order more in Q2 2026?")
    assert "- Bluefin Dental Group: Premier tier, West region, has a contract addendum." in context
    assert "- Marlow Orthopedics: Plus tier, East region, has no contract addendum." in context
    assert "- fiscal Q2 2026: 2026-05-01 to 2026-07-31." in context
