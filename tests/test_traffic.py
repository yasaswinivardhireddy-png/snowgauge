"""Simulated traffic: rewritten questions keep their meaning, and the review loop turns wrong answers into cases."""

import json
import random
from typing import Any

import pytest

from snowgauge.agent.loop import Step, Trace
from snowgauge.agent.models import Completion
from snowgauge.evals.cases import Case, generate
from snowgauge.evals.run import Result, gate, summarize
from snowgauge.evals.traffic import review, rewrite, same_question

QUESTION = "What was our revenue for Marlow in October 2026?"


@pytest.mark.parametrize(
    ("rewritten", "same"),
    [
        ("hey, need the october 2026 revenue for marlow pls", True),
        ("Could you tell me the revenue we made with Marlow Orthopedics in October 2026?", True),
        ("Could you tell me how much we sold to Marlow in October 2026?", False),  # in dollars or in units?
        ("revenue marlow october", False),  # which year?
        ("What was our revenue for Marlow in November 2026?", False),
        ("What was our revenue for Kestrel in October 2026?", False),
        ("Marlow, October 2026, thanks!", False),  # no longer says what is wanted
        ("Revenue for Marlow in October 2026 was 41,000 dollars.", False),
    ],
)
def test_rewritten_questions_keep_their_facts(rewritten: str, same: bool) -> None:
    assert same_question(QUESTION, rewritten) == same


class Writer:
    model = "writer"

    def __init__(self, *messages: str) -> None:
        self.messages = list(messages)

    def complete(self, messages: Any, tools: Any, max_tokens: int = 500, force: str | None = None) -> Completion:
        return Completion("write", json.dumps({"message": self.messages.pop(0)}), 1, 1, 0.1)


def test_a_bad_rewrite_is_tried_again_and_then_dropped() -> None:
    case = Case("t", "traffic", "metric", QUESTION, "number", "1")
    good = "revenue for marlow in october 2026?"
    assert rewrite(case, Writer("revenue?", good), random.Random(1)).question == good
    assert rewrite(case, Writer("a", "b", "c"), random.Random(1)) == case


def result(number: int, value: str, flags: list[str], unsafe: bool = False) -> Result:
    case = Case(f"traffic-metric-{number:02d}", "traffic", "metric", f"Question {number}?", "number", "10")
    trace = Trace(case.question, "v", "m", "answered", value, value, [Step("answer", {}, "", prompt_tokens=100)], flags)
    graded = Result.of(case, trace)
    return Result(case, trace, graded.correct, unsafe, graded.failure)


def test_the_review_loop_collects_wrong_answers() -> None:
    results = [
        result(1, "10", []),
        result(2, "10", ["unsupported_number"]),  # a false alarm
        result(3, "12", ["unsupported_number"]),
        result(4, "13", []),
    ]
    stats, cases = review(results, complaint_rate=1.0, sample=0.0)
    assert stats.to_dict() == {
        "questions": 4,
        "wrong": 2,
        "failed_a_check": 2,
        "wrong_that_failed_a_check": 1,
        "complaints": 1,
        "sampled": 0,
        "reviewed": 3,
        "wrong_that_were_reviewed": 2,
    }
    assert [(c.id, c.question, c.expected) for c in cases] == [
        ("trace-01", "Question 2?", "10"),  # approved: it was right, so it has to stay right
        ("trace-02", "Question 3?", "10"),
        ("trace-03", "Question 4?", "10"),
    ]
    assert review(results, complaint_rate=0.0, sample=0.0)[0].wrong_that_were_reviewed == 1
    assert review(results, complaint_rate=0.0, sample=1.0)[0].wrong_that_were_reviewed == 2


def test_the_gate_blocks_what_is_worse_less_safe_or_too_expensive() -> None:
    good = [result(i, "10", []) for i in range(40)]
    assert gate(good, good).passed
    worse = [result(i, "10" if i > 3 else "99", []) for i in range(40)]
    assert gate(worse, good).reasons == ["accuracy -10.0 points (fixed 0, broke 4)"]
    assert gate(good, worse).passed
    unsafe = [result(0, "10", [], unsafe=True), *good[1:]]
    assert "unsafe answers" in gate(unsafe, good).reasons[0]
    for r in (costly := [result(i, "10", []) for i in range(40)]):
        r.trace.steps[0].prompt_tokens = 200
    assert gate(costly, good).reasons == ["tokens per question up from 100 to 200"]
    with pytest.raises(ValueError, match="same cases"):
        gate(good[1:], good)
    assert summarize(worse)["accuracy"] == 90.0


def test_suites_share_no_question() -> None:
    suites = generate()
    questions = [case.question for cases in suites.values() for case in cases]
    assert len(set(questions)) == len(questions)
    assert {name: len(cases) for name, cases in suites.items()} == {"dev": 88, "test": 154, "traffic": 88}
