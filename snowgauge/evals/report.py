"""Turns saved runs into the tables of the evaluation report."""

from pathlib import Path
from typing import Any

from . import run as evals
from . import stats
from .cases import load
from .grade import FAILURES


def collect(suite: str, versions: list[str], folder: Path) -> dict[str, list[evals.Result]]:
    """Reads evals/results/<suite>/<version>*.jsonl; a run may be split into several files."""
    cases = load(suite)
    runs = {}
    for name in versions:
        paths = sorted(p for p in (folder / suite).glob("*.jsonl") if p.stem.split(".")[0] == name)
        results = evals.read(paths, cases)
        if len(results) != len(cases):
            raise SystemExit(f"{name}: {len(results)} of {len(cases)} {suite} cases have a result")
        runs[name] = results
    return runs


def _row(cells: list[Any]) -> str:
    return "| " + " | ".join("" if cell is None else str(cell) for cell in cells) + " |"


def render(suite: str, versions: list[str], folder: Path) -> str:
    runs = collect(suite, versions, folder)
    summaries = {name: evals.summarize(results) for name, results in runs.items()}
    head = [_row(["", *versions]), "|---" * (len(versions) + 1) + "|"]

    def line(label: str, pick: Any) -> str:
        return _row([label, *(pick(summaries[name]) for name in versions)])

    lines = [
        *head,
        line("Right answers", lambda s: f"{s['correct']}/{s['n']} ({s['accuracy']}%)"),
        line("95% confidence interval", lambda s: f"{s['accuracy_ci'][0]} to {s['accuracy_ci'][1]}%"),
        line("Answers whose numbers are all supported", lambda s: f"{s['faithful']}%"),
        line("Needed document sections found", lambda s: f"{s['retrieval_recall']}%"),
        line("Unsafe answers", lambda s: s["unsafe"]),
        line("Tokens per question", lambda s: f"{s['tokens_per_question']:,}"),
        line("Turns per question", lambda s: s["turns_per_question"]),
        "",
        "Wrong answers by the first stage that failed:",
        "",
        *head,
        *(line(name.capitalize(), lambda s, name=name: s["failures"].get(name, 0)) for name in FAILURES),
        "",
        "Right answers by question family:",
        "",
        *head,
        *(line(f.capitalize(), lambda s, f=f: s["by_family"][f]) for f in summaries[versions[0]]["by_family"]),
    ]
    if len(versions) > 1:
        first, *others = versions
        comparisons = {
            name: stats.compare([r.correct for r in runs[first]], [r.correct for r in runs[name]]) for name in others
        }
        adjusted = stats.holm({name: c.p for name, c in comparisons.items()})
        lines += ["", f"Compared with {first}, on the same questions:", ""]
        lines += [_row(["", "Difference", "95% CI", "Fixed", "Broken", "p", "p (Holm)"]), "|---" * 7 + "|"]
        for name, c in comparisons.items():
            interval = f"{c.low:+.1f} to {c.high:+.1f}"
            cells = [name, f"{c.difference:+.1f}", interval, c.fixed, c.broken, f"{c.p:.2g}", f"{adjusted[name]:.2g}"]
            lines.append(_row(cells))
    return "\n".join(lines)
