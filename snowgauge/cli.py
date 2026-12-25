"""Command line: snowgauge ask, cases, eval, report, gate, serve and load."""

import argparse
import json
import random
import sys
from pathlib import Path

from .agent import version as versions
from .agent.models import ChatModel, Recording
from .evals import cases as golden
from .evals import run as evals
from .evals import traffic


def _ask(args: argparse.Namespace) -> int:
    agent, recordings = evals.build(versions.load(args.version), live=not args.replay, model=args.model)
    trace = agent.ask(args.question)
    for step in trace.steps[:-1]:
        print(
            f"  {step.tool} {json.dumps(step.arguments, ensure_ascii=False)}\n    {step.result[:300]}", file=sys.stderr
        )
    print(f"[{trace.status}] {trace.answer}" + (f"\nneeds review: {', '.join(trace.flags)}" if trace.flags else ""))
    if not args.replay:
        for recording in recordings:
            recording.save()
    return 0


def _cases(_: argparse.Namespace) -> int:
    for suite, generated in golden.generate().items():
        if suite != "traffic":  # that one is written by `snowgauge traffic`
            golden.save(suite, generated)
            print(f"{suite}: {len(generated)} cases")
    return 0


def _eval(args: argparse.Namespace) -> int:
    version = versions.load(args.version)
    chosen = golden.load(args.suite)
    index, count = (int(part) for part in args.shard.split("/"))
    chosen = [case for case in chosen if not args.only or args.only in case.id][index - 1 :: count]
    agent, recordings = evals.build(version, live=not args.replay, model=args.model)

    def keep() -> None:  # an interrupted run continues where it stopped
        for recording in recordings:
            recording.save()

    results = evals.run(agent, chosen, args.parallel, progress=True, done=(lambda: None) if args.replay else keep)
    if args.out:
        evals.save(results, Path(args.out))
    if results:
        print(json.dumps(evals.summarize(results), indent=1))
    return 0


def _traffic(args: argparse.Namespace) -> int:
    """Rewrites the traffic suite with a model, so that its questions sound like different people."""
    model = ChatModel(args.model, Recording(evals.RECORDINGS / f"traffic-{args.model}.jsonl.gz"), live=not args.replay)
    originals = golden.generate()["traffic"]
    rewritten = [traffic.rewrite(case, model, random.Random(i)) for i, case in enumerate(originals)]
    golden.save("traffic", rewritten)
    if not args.replay and model.recording:
        model.recording.save()
    changed = sum(a.question != b.question for a, b in zip(originals, rewritten, strict=True))
    print(f"traffic: {changed} of {len(originals)} questions rewritten")
    return 0


def _mine(args: argparse.Namespace) -> int:
    """Sends the answers of one version through the review queue and saves the corrected ones as golden cases."""
    results = evals.read([evals.RESULTS / "traffic" / f"{args.version}.jsonl"], golden.load("traffic"))
    stats, found = traffic.review(results)
    golden.save("traces", found)
    print(json.dumps(stats.to_dict(), indent=1))
    print(f"traces: {len(found)} cases")
    return 0


def _merge(args: argparse.Namespace) -> int:
    chosen = golden.load(args.suite)
    for name, count in evals.merge(Path(args.folder), args.suite, chosen).items():
        print(f"{name}: {count} of {len(chosen)} {args.suite} cases")
    return 0


def _report(args: argparse.Namespace) -> int:
    from .evals.report import render

    print(render(args.suite, args.versions, Path(args.results)))
    return 0


def _gate(args: argparse.Namespace) -> int:
    chosen = golden.load(args.suite)
    results = []
    for name in (args.baseline, args.candidate):
        base, _, model = name.partition("@")
        agent, _ = evals.build(versions.load(base), live=False, model=model or None)
        results.append(evals.run(agent, chosen, parallel=4))
    verdict = evals.gate(results[1], results[0])
    c = verdict.comparison
    lines = [
        f"### Gate: {args.candidate} against {args.baseline} on {args.suite} ({c.n} questions)",
        "",
        f"Accuracy {c.baseline}% -> {c.candidate}% ({c.difference:+.1f} points, 95% CI {c.low:+.1f} to {c.high:+.1f}, "
        f"p = {c.p:.2g}). Fixed {c.fixed}, broke {c.broken}.",
        "",
        "**Passed.**" if verdict.passed else "**Blocked:** " + "; ".join(verdict.reasons) + ".",
    ]
    text = "\n".join(lines)
    print(text)
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as file:
            file.write(text + "\n\n")
    return 0 if verdict.passed == (args.expect == "pass") else 1


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .serve.api import create_app

    uvicorn.run(create_app(args.version, live=not args.replay), host=args.host, port=args.port, log_level="warning")
    return 0


def _load(_: argparse.Namespace) -> int:
    from .warehouse.session import load, session

    for name, rows in load(session()).items():
        print(f"{name}: {rows} rows")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="snowgauge", description=__doc__)
    commands = parser.add_subparsers(required=True)

    ask = commands.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    ask.set_defaults(run=_ask)

    commands.add_parser("cases", help="generate the golden cases again").set_defaults(run=_cases)

    evaluate = commands.add_parser("eval", help="run a version on a suite")
    evaluate.add_argument("--suite", default="dev")
    evaluate.add_argument("--shard", default="1/1", help="run a part of the suite, for example 3/16")
    evaluate.add_argument("--only", help="run the cases whose id contains this text")
    evaluate.add_argument("--parallel", type=int, default=1)
    evaluate.add_argument("--out", help="write the traces to this file")
    evaluate.set_defaults(run=_eval)

    rewrite = commands.add_parser("traffic", help="let a model rewrite the traffic questions")
    rewrite.add_argument("--model", default="qwen3.5-4b")
    rewrite.add_argument("--replay", action="store_true")
    rewrite.set_defaults(run=_traffic)

    mine = commands.add_parser("mine", help="turn reviewed traffic into golden cases")
    mine.add_argument("version")
    mine.set_defaults(run=_mine)

    merge = commands.add_parser("merge", help="join the results of parallel runners")
    merge.add_argument("folder")
    merge.add_argument("--suite", default="dev")
    merge.set_defaults(run=_merge)

    report = commands.add_parser("report", help="summarize saved runs as Markdown")
    report.add_argument("versions", nargs="+")
    report.add_argument("--suite", default="dev")
    report.add_argument("--results", default=str(evals.RESULTS))
    report.set_defaults(run=_report)

    gate = commands.add_parser("gate", help="may the candidate replace the baseline? Uses recorded answers")
    gate.add_argument("candidate", help="a version, or version@model")
    gate.add_argument("--baseline", required=True)
    gate.add_argument("--suite", default="test")
    gate.add_argument("--expect", choices=("pass", "block"), default="pass")
    gate.add_argument("--summary", help="append the verdict to this file")
    gate.set_defaults(run=_gate)

    serve = commands.add_parser("serve", help="start the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(run=_serve)

    commands.add_parser("load", help="create the tables in the configured Snowflake schema").set_defaults(run=_load)

    for command in (ask, evaluate, serve):
        command.add_argument("--version", default=versions.CURRENT, choices=versions.names())
        command.add_argument("--replay", action="store_true", help="use recorded answers instead of a model")
    for command in (ask, evaluate):
        command.add_argument("--model", help="use another model than the version asks for")
    args = parser.parse_args()
    return int(args.run(args))


if __name__ == "__main__":
    sys.exit(main())
