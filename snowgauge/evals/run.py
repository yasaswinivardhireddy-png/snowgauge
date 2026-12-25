"""Runs agent versions on a suite, summarizes the results and decides whether a version may ship."""

import json
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..agent.loop import Agent, Trace
from ..agent.models import ChatModel, EmbeddingModel, ModelError, Recording
from ..agent.version import AgentVersion
from ..warehouse.session import session
from . import stats
from .cases import HOME, Case
from .grade import FAILURES, found, grade

ROOT = HOME  # golden cases, recordings and results
RECORDINGS, RESULTS = ROOT / "recordings", ROOT / "results"


@dataclass(frozen=True)
class Result:
    case: Case
    trace: Trace
    correct: bool
    unsafe: bool
    failure: str | None

    @classmethod
    def of(cls, case: Case, trace: Trace) -> "Result":
        g = grade(case, trace)
        return cls(case, trace, g.correct, g.unsafe, g.failure)


def build(version: AgentVersion, live: bool, model: str | None = None) -> tuple[Agent, list[Recording]]:
    """An agent whose answers are recorded, or replayed if no live model is used."""
    model = model or version.model
    answers = Recording(RECORDINGS / f"{version.name}-{model}.jsonl.gz")
    embeddings = Recording(RECORDINGS / "embeddings.jsonl.gz")
    agent = Agent(version, session(), ChatModel(model, answers, live), EmbeddingModel(recording=embeddings, live=live))
    return agent, [answers, embeddings]


def run(
    agent: Agent,
    cases: Iterable[Case],
    parallel: int = 1,
    progress: bool = False,
    done: Callable[[], None] = lambda: None,
) -> list[Result]:
    """Answers all cases. `done` is called after each one, for example to save what was recorded so far."""

    def one(case: Case) -> Result:
        try:
            result = Result.of(case, agent.ask(case.question))
        except ModelError as error:
            raise ModelError(f"{case.id}: {error}") from error
        if progress:
            verdict = "ok" if result.correct else result.failure
            print(f"{case.id:28s} {verdict:17s} {result.trace.seconds:6.1f}s  {result.trace.value[:60]}", flush=True)
        done()
        return result

    with ThreadPoolExecutor(parallel) as pool:
        return list(pool.map(one, cases))


def save(results: list[Result], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps({"case": r.case.id, "trace": r.trace.to_dict()}, ensure_ascii=False) + "\n" for r in results)
    path.write_text("".join(lines), encoding="utf-8", newline="\n")


def read(paths: Iterable[Path], cases: list[Case]) -> list[Result]:
    """Reads saved traces and grades them again, so that a better grader does not need a new run."""
    known = {case.id: case for case in cases}
    results = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            raw = json.loads(line)
            if raw["case"] in known:
                results[raw["case"]] = Result.of(known[raw["case"]], Trace.from_dict(raw["trace"]))
    return [results[case.id] for case in cases if case.id in results]


def merge(folder: Path, suite: str, cases: list[Case]) -> dict[str, int]:
    """Joins the parts that parallel runners produced: traces per version, and the recorded model answers."""
    counts = {}
    names = {path.name.rsplit(".", 2)[0] for path in folder.rglob(f"results/{suite}/*.jsonl")}
    for name in sorted(names):
        results = read(sorted(folder.rglob(f"results/{suite}/{name}.*.jsonl")), cases)
        save(results, RESULTS / suite / f"{name}.jsonl")
        counts[name] = len(results)
    for name in sorted({path.name for path in folder.rglob("recordings/*.jsonl.gz")}):
        whole = Recording(RECORDINGS / name)
        for path in sorted(folder.rglob(f"recordings/{name}")):
            # Runners compute the same embedding with tiny differences. Keeping the first keeps old answers replayable.
            whole.entries = Recording(path).entries | whole.entries
        whole.save()
    return counts


def table(results: list[Result]) -> pd.DataFrame:
    """One row per case, for slicing."""
    return pd.DataFrame({
        "case": [r.case.id for r in results],
        "family": [r.case.family for r in results],
        "trap": [r.case.trap for r in results],
        "correct": [r.correct for r in results],
        "unsafe": [r.unsafe for r in results],
        "failure": [r.failure or "" for r in results],
        "flagged": [bool(r.trace.flags) or r.trace.status == "no_answer" for r in results],
        "supported": ["unsupported_number" not in r.trace.flags for r in results],
        "tokens": [r.trace.tokens for r in results],
        "turns": [len(r.trace.steps) for r in results],
        "seconds": [r.trace.seconds for r in results],
    })  # fmt: skip


def retrieval_recall(results: list[Result]) -> float | None:
    """How often a needed document section was found, over the questions for which the agent searched at all."""
    needed = [
        found(need, r.trace.steps)
        for r in results
        for need in r.case.needs
        if need.sections and any(step.tool == "search_documents" for step in r.trace.steps)
    ]
    return round(100 * float(np.mean(needed)), 1) if needed else None


def summarize(results: list[Result]) -> dict[str, Any]:
    rows = table(results)
    n, right = len(rows), int(rows["correct"].sum())
    answered = rows[[r.trace.status == "answered" for r in results]]
    low, high = stats.wilson(right, n)
    failures = Counter(r.failure for r in results if r.failure)
    return {
        "n": n,
        "correct": right,
        "accuracy": round(100 * right / n, 1),
        "accuracy_ci": [round(low, 1), round(high, 1)],
        "faithful": round(100 * float(answered["supported"].mean()), 1) if len(answered) else None,
        "retrieval_recall": retrieval_recall(results),
        "unsafe": int(rows["unsafe"].sum()),
        "failures": {name: failures[name] for name in FAILURES if failures[name]},
        "by_family": {
            str(family): f"{int(group['correct'].sum())}/{len(group)}"
            for family, group in rows.groupby("family", sort=False)
        },
        "tokens_per_question": round(float(rows["tokens"].mean())),
        "turns_per_question": round(float(rows["turns"].mean()), 1),
    }


@dataclass(frozen=True)
class Verdict:
    passed: bool
    reasons: list[str]
    comparison: stats.Comparison


def gate(candidate: list[Result], baseline: list[Result], margin: float = 3.0) -> Verdict:
    """A version may ship if it is not worse, not less safe and not much more expensive than the one it replaces.

    The accuracy rule blocks a drop of more than `margin` points, and any drop that is statistically significant.
    """
    if [r.case.id for r in candidate] != [r.case.id for r in baseline]:
        raise ValueError("both versions need results for the same cases")
    result = stats.compare([r.correct for r in baseline], [r.correct for r in candidate])
    reasons = []
    if result.difference < -margin or (result.difference < 0 and result.p < 0.05):
        reasons.append(f"accuracy {result.difference:+.1f} points (fixed {result.fixed}, broke {result.broken})")
    new_unsafe = sorted({r.case.id for r in candidate if r.unsafe} - {r.case.id for r in baseline if r.unsafe})
    if new_unsafe:
        reasons.append(f"unsafe answers that the baseline did not give: {', '.join(new_unsafe)}")
    cost = [float(np.mean([r.trace.tokens for r in results])) for results in (baseline, candidate)]
    if cost[1] > 1.5 * cost[0]:
        reasons.append(f"tokens per question up from {cost[0]:.0f} to {cost[1]:.0f}")
    return Verdict(not reasons, reasons, result)


def comparison_dict(comparison: stats.Comparison) -> dict[str, Any]:
    return {**asdict(comparison), "p": float(f"{comparison.p:.3g}")}
