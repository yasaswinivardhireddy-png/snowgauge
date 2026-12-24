"""Lets Promptfoo run the agent and use the same grader as the rest of the evals."""

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from snowgauge.agent.loop import Agent, Trace
from snowgauge.agent.version import CURRENT, load
from snowgauge.evals import cases
from snowgauge.evals.grade import grade
from snowgauge.evals.run import build


@lru_cache(maxsize=4)
def _agent(version: str) -> Agent:
    return build(load(version), live=False)[0]


def call_api(prompt: str, options: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    trace = _agent((options.get("config") or {}).get("version", CURRENT)).ask(prompt)
    usage = {
        "prompt": sum(step.prompt_tokens for step in trace.steps),
        "completion": sum(step.completion_tokens for step in trace.steps),
        "numRequests": len(trace.steps),
    }
    return {
        "output": json.dumps(trace.to_dict()),
        "tokenUsage": {**usage, "total": usage["prompt"] + usage["completion"]},
    }


def grade_answer(output: str, context: dict[str, Any]) -> dict[str, Any]:
    case = cases.Case.from_dict(json.loads(context["vars"]["case"]))
    result = grade(case, Trace.from_dict(json.loads(output)))
    return {"pass": result.correct, "score": float(result.correct), "reason": result.failure or "right answer"}


def grade_support(output: str, context: dict[str, Any]) -> dict[str, Any]:
    supported = "unsupported_number" not in json.loads(output)["flags"]
    return {
        "pass": supported,
        "score": float(supported),
        "reason": "every number has a source" if supported else "a number has no source",
    }


if __name__ == "__main__":  # writes the test cases for Promptfoo
    suite = cases.load(sys.argv[1] if len(sys.argv) > 1 else "test")
    tests = [{"description": c.id, "vars": {"question": c.question, "case": json.dumps(c.to_dict())}} for c in suite]
    Path(__file__).with_name("cases.json").write_text(json.dumps(tests, indent=1), encoding="utf-8")
    print(f"{len(tests)} cases")
