"""Simulated production traffic, and what the review loop makes of it.

There are no real users, so both sides are simulated: a language model rewrites new questions the way different
colleagues would type them, and a script plays the users who complain and the person who reviews. Everything in between
is the real thing: the checks, the review queue and the way reviewed answers become golden cases.
"""

import random
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from typing import Any

from ..agent import checks
from ..agent.loop import Model, periods
from ..agent.models import Completion
from ..serve.store import AnswerStore
from ..warehouse.names import mentioned
from ..world.company import CUSTOMERS, TODAY
from .cases import Case
from .run import Result

PEOPLE = (
    "a warehouse lead who types fast on a phone, in lower case, and leaves out small words",
    "a finance analyst who first says in half a sentence why they need it, and is precise",
    "a sales rep who is chatty and shortens words where it is clear what is meant",
    "a new colleague in customer support who is polite and a little unsure",
    "an operations manager who is in a hurry and direct",
)
NAMES = [customer[0] for customer in CUSTOMERS]
# At least one of these words has to survive, or the question may be about something else.
TOPIC_WORDS = (
    "revenue|sales|sell|sold|order|unit|time|late|punctual|days|freight|refund|return|ticket|satisfaction|csat|fee|"
    "warranty|credit|commit|promise|pay|cancel|discount|phone|email|contact|response|claim|quote|deliver"
)
WRITE = {
    "type": "function",
    "function": {
        "name": "write",
        "description": "Write the message.",
        "parameters": {"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]},
    },
}


def _facts(text: str) -> tuple[Any, ...]:
    months = {m.casefold() for m in re.findall(rf"\b({checks.MONTHS})\b", text, re.IGNORECASE)}
    dates = {(start, end) for _, start, end in periods(text, TODAY)}
    return sorted(mentioned(text, NAMES)), sorted(re.findall(r"\d+", text)), sorted(months), sorted(dates)


def same_question(original: str, rewritten: str) -> bool:
    """The rewritten question has to name the same customers, numbers and periods, and be about the same thing."""
    topics = {word.casefold() for word in re.findall(TOPIC_WORDS, original, re.IGNORECASE)}
    kept = {word.casefold() for word in re.findall(TOPIC_WORDS, rewritten, re.IGNORECASE)}
    return 8 <= len(rewritten) <= 300 and _facts(original) == _facts(rewritten) and bool(topics & kept or not topics)


def rewrite(case: Case, model: Model, rng: random.Random, attempts: int = 3) -> Case:
    """Lets the model ask the question as somebody else. Keeps the original if no attempt preserves the facts."""
    for person in rng.sample(PEOPLE, attempts):
        prompt = (
            f"Rewrite a chat message to a data assistant as {person} would type it.\n"
            "Keep every name, number, product and period exactly. Ask for the same thing and nothing else. Do not "
            f"answer it.\n\nMessage: {case.question}"
        )
        completion: Completion = model.complete([{"role": "user", "content": prompt}], [WRITE], 160)
        found = re.search(r'"message"\s*:\s*"((?:[^"\\]|\\.)*)"', completion.arguments)
        text = " ".join(found.group(1).replace('\\"', '"').replace("\\n", " ").split()) if found else ""
        if same_question(case.question, text):
            return replace(case, question=text)
    return case


@dataclass(frozen=True)
class ReviewStats:
    """What reaches a person, and how many wrong answers are caught on the way."""

    questions: int
    wrong: int
    failed_a_check: int
    wrong_that_failed_a_check: int
    complaints: int
    sampled: int
    reviewed: int
    wrong_that_were_reviewed: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def review(
    results: list[Result], complaint_rate: float = 0.5, sample: float = 0.25, seed: int = 11
) -> tuple[ReviewStats, list[Case]]:
    """Sends answers through the review queue. Users notice `complaint_rate` of the wrong answers that reach them."""
    rng, store = random.Random(seed), AnswerStore(sample=sample, seed=seed)
    by_id = {store.add(result.trace): result for result in results}
    failed = {answer_id for answer_id, result in by_id.items() if result.trace.flags}
    sampled = {row["id"] for row in store.waiting(len(results))} - failed
    complaints = 0
    for answer_id, result in by_id.items():
        if answer_id not in failed and not result.correct and rng.random() < complaint_rate:
            store.complain(answer_id, "this does not look right")
            complaints += 1
    waiting = [row["id"] for row in store.waiting(len(results))]
    for answer_id in waiting:
        result = by_id[answer_id]
        if result.correct:
            store.review(answer_id, "scripted reviewer")
        else:
            store.review(answer_id, "scripted reviewer", result.case.kind, result.case.expected)
    stats = ReviewStats(
        questions=len(results),
        wrong=sum(not r.correct for r in results),
        failed_a_check=len(failed),
        wrong_that_failed_a_check=sum(not by_id[i].correct for i in failed),
        complaints=complaints,
        sampled=len(sampled),
        reviewed=len(waiting),
        wrong_that_were_reviewed=sum(not by_id[i].correct for i in waiting),
    )
    return stats, list(_with_evidence(store.cases(), results))


def _with_evidence(cases: list[Case], results: list[Result]) -> Iterator[Case]:
    """Adds the evidence that the specification of the simulated question lists, so that failures can be analyzed."""
    known = {result.case.question.casefold().strip(): result.case for result in results}
    for number, case in enumerate(sorted(cases, key=lambda c: known[c.question.casefold().strip()].id), start=1):
        source = known[case.question.casefold().strip()]
        yield replace(source, id=f"trace-{number:02d}", suite="traces")
