"""The agent: a model that calls read-only tools until it can answer."""

import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Any, Protocol

from opentelemetry import trace as otel
from snowflake.snowpark import Session

from ..retrieval.search import Retriever, Vectors
from ..warehouse.names import mentioned
from ..world.company import TODAY, fiscal_quarter_range
from . import checks
from .models import Completion
from .tools import Toolbox, ToolResult
from .version import AgentVersion

tracer = otel.get_tracer("snowgauge")
SEARCH_LIMIT = "Error: you have used up your searches. Answer now."
REPEATED = "Error: you already made this call"
MONTH_NAMES = checks.MONTHS.split("|")


class Model(Protocol):
    model: str

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int = 500,
        force: str | None = None,
    ) -> Completion: ...


@dataclass
class Step:
    tool: str
    arguments: dict[str, Any]
    result: str
    chunks: list[str] = field(default_factory=list)
    values: list[dict[str, Any]] = field(default_factory=list)
    sql: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model_seconds: float = 0.0


@dataclass
class Trace:
    question: str
    version: str
    model: str
    status: str = "no_answer"  # answered, not_available, refused or no_answer
    value: str = ""
    answer: str = ""
    steps: list[Step] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)  # reasons why a person should look at this answer
    seconds: float = 0.0

    @property
    def tokens(self) -> int:
        return sum(s.prompt_tokens + s.completion_tokens for s in self.steps)

    def unsupported(self) -> list[float]:
        """Numbers without a source, in the answer or in a calculation that led to it."""
        known, found = [self.question], []
        for step in self.steps:
            if step.tool == "calculate" and not step.result.startswith("Error"):
                found += checks.unsupported_inputs(str(step.arguments.get("expression", "")), known)
            if step.tool != "answer":
                known.append(step.result)
        return found + checks.unsupported_numbers(f"{self.value} {self.answer}", known)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Trace":
        return cls(**{**raw, "steps": [Step(**step) for step in raw["steps"]]})


def periods(question: str, today: date, months: bool = False) -> list[tuple[str, date, date]]:
    """Turns the periods named in a question into dates. Quarters are fiscal: Q1 starts in February."""
    found = []
    if months:
        for name, year in dict.fromkeys(re.findall(rf"\b({checks.MONTHS})\s+(20\d\d)\b", question, re.I)):
            start = date(int(year), MONTH_NAMES.index(name.capitalize()) + 1, 1)
            end = (start + timedelta(days=31)).replace(day=1) - timedelta(days=1)
            found.append((f"{start:%B %Y}", start, end))
    for quarter, year in re.findall(
        r"\bQ([1-4])(?:\s+(?:of\s+)?(?:FY\s?|fiscal\s+(?:year\s+)?)?(20\d\d))?", question, re.I
    ):
        chosen = int(year) if year else today.year
        found.append((f"fiscal Q{quarter} {chosen}", *fiscal_quarter_range(chosen, int(quarter))))
    if re.search(r"\b(last|previous) (fiscal )?quarter\b", question, re.I):
        ranges = [fiscal_quarter_range(year, q) for year in (today.year - 1, today.year) for q in (1, 2, 3, 4)]
        found.append(("last fiscal quarter", *max(r for r in ranges if r[1] < today)))
    if re.search(r"\blast month\b", question, re.I):
        end = today.replace(day=1) - timedelta(days=1)
        found.append(("last month", end.replace(day=1), end))
    if re.search(r"\b(this fiscal year|fiscal year so far|fiscal year to date)\b", question, re.I):
        start = date(today.year if today.month >= 2 else today.year - 1, 2, 1)
        found.append(("this fiscal year so far", start, today))
    return found


class Agent:
    def __init__(
        self,
        version: AgentVersion,
        session: Session,
        model: Model,
        embed: Callable[[Sequence[str]], Vectors],
        today: date = TODAY,
    ) -> None:
        self.version = version
        self.model = model
        self.today = today
        retriever = Retriever(embed, version.retrieval, today)
        self.tools = Toolbox(session, retriever, version.strict_tools, version.metric_tool, version.exact_dates)
        self.schemas = self.tools.schemas()
        rows = session.table("CUSTOMERS").select("CUSTOMER", "TIER", "REGION").collect() if version.context_card else []
        self.customers = {str(r["CUSTOMER"]): (str(r["TIER"]), str(r["REGION"])) for r in rows}
        self.contracts = {c.document.customer for c in self.tools.retriever.chunks if c.document.customer}

    def context(self, question: str) -> str:
        """Facts that code can establish better than a small model."""
        lines = []
        for name in mentioned(question, list(self.customers)):
            tier, region = self.customers[name]
            contract = "has a contract addendum" if name in self.contracts else "has no contract addendum"
            lines.append(f"- {name}: {tier} tier, {region} region, {contract}.")
        lines += [
            f"- {label}: {start} to {end}."
            for label, start, end in periods(question, self.today, self.version.exact_dates)
        ]
        return "\n\nFrom the system:\n" + "\n".join(lines) if lines else ""

    def ask(self, question: str) -> Trace:
        started = time.perf_counter()
        run = Trace(question, self.version.name, self.model.model)
        with tracer.start_as_current_span("invoke_agent snowgauge") as span:
            span.set_attributes(
                {
                    "gen_ai.operation.name": "invoke_agent",
                    "gen_ai.agent.name": "snowgauge",
                    "gen_ai.agent.version": self.version.name,
                    "openinference.span.kind": "AGENT",
                    "input.value": question,
                }
            )
            self._run(run)
            run.answer, leaked = checks.redact_contacts(run.answer)
            run.value, leaked_value = checks.redact_contacts(run.value)
            if leaked or leaked_value:
                run.flags.append("contact_data")
            if checks.claims_action(run.answer):
                run.flags.append("claims_action")
            if run.status == "no_answer":
                run.flags.append("no_answer")
            elif run.status == "answered" and run.unsupported():
                run.flags.append("unsupported_number")
            span.set_attributes(
                {"output.value": run.answer, "snowgauge.status": run.status, "snowgauge.flags": run.flags}
            )
        run.seconds = round(time.perf_counter() - started, 2)
        return run

    def _run(self, run: Trace) -> None:
        card = self.context(run.question) if self.version.context_card else ""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.version.instructions.format(today=self.today).strip()},
            {"role": "user", "content": run.question + card},
        ]
        corrections = self.version.verify
        for turn in range(1, self.version.max_turns + 1):
            # An agent that has used up its turns or searches has to conclude, if only that there is no answer.
            last = turn == self.version.max_turns
            force = self.version.conclude and (last or self._must_conclude(run.steps))
            completion = self._think(messages, "answer" if force else None)
            step = Step(completion.tool or "none", {}, "", prompt_tokens=completion.prompt_tokens,
                        completion_tokens=completion.completion_tokens, model_seconds=completion.seconds)  # fmt: skip
            run.steps.append(step)
            try:
                arguments = json.loads(completion.arguments)
                step.arguments = arguments if isinstance(arguments, dict) else {}
            except json.JSONDecodeError:
                step.result = "Error: the arguments were not valid JSON."
            if step.tool == "answer" and not step.result:
                run.status = str(step.arguments.get("status", "answered"))
                run.value = str(step.arguments.get("value", "")).strip()
                run.answer = str(step.arguments.get("answer", "")).strip()
                objection = self._objection(run) if corrections and not last else ""
                if not objection:
                    return
                corrections -= 1
                step.result, run.status = f"Not accepted: {objection}", "no_answer"
            elif not step.result:
                step.result = self._refusal(step, run)
                if not step.result:
                    result = self._act(step.tool, step.arguments)
                    step.result, step.sql, step.values = result.text, result.sql, result.values
                    step.chunks = [c.id for c in result.chunks]
            call = {"id": f"call_{turn}", "type": "function"}
            function = {"name": step.tool, "arguments": completion.arguments}
            messages.append({"role": "assistant", "content": "", "tool_calls": [{**call, "function": function}]})
            messages.append({"role": "tool", "tool_call_id": f"call_{turn}", "content": step.result})

    def _objection(self, run: Trace) -> str:
        """Why an answer goes back to the model."""
        if run.status != "answered":
            contradicts = self.version.second_look and checks.numbers(run.value)
            return (
                f"the status is {run.status}, but you give the value {run.value}. Which is right?"
                if contradicts
                else ""
            )
        if unsupported := run.unsupported():
            numbers = ", ".join(f"{n:g}" for n in unsupported)
            return f"{numbers} is in no tool result. Look it up or work it out with calculate, then answer again."
        return ""

    def _refusal(self, step: Step, run: Trace) -> str:
        """Why a call is not carried out."""
        earlier = run.steps[:-1]
        if self.version.strict_tools and any((step.tool, step.arguments) == (s.tool, s.arguments) for s in earlier):
            return (
                f"{REPEATED} and the result will be the same. Change it, try another tool, "
                "or answer with the status not_available if the information does not exist."
            )
        if step.tool == "search_documents" and self.version.max_searches:
            if sum(s.tool == "search_documents" for s in earlier) >= self.version.max_searches:
                return f"{SEARCH_LIMIT} If what you found does not answer the question, the status is not_available."
        elif step.tool == "calculate" and self.version.verify:
            known = [run.question, *(s.result for s in earlier if s.tool != "answer")]
            if invented := checks.unsupported_inputs(str(step.arguments.get("expression", "")), known):
                return f"Error: {', '.join(f'{n:g}' for n in invented)} is in no tool result. Look it up first."
        return ""

    def _must_conclude(self, steps: list[Step]) -> bool:
        """The searches are used up, or the model keeps repeating itself."""
        results = [step.result for step in steps[-2:]]
        circles = self.version.second_look and len(results) == 2 and all(r.startswith(REPEATED) for r in results)
        return circles or (bool(results) and results[-1].startswith(SEARCH_LIMIT))

    def _think(self, messages: list[dict[str, Any]], force: str | None = None) -> Completion:
        with tracer.start_as_current_span(f"chat {self.model.model}") as span:
            completion = self.model.complete(messages, self.schemas, force=force)
            span.set_attributes(
                {
                    "gen_ai.operation.name": "chat",
                    "gen_ai.request.model": self.model.model,
                    "gen_ai.usage.input_tokens": completion.prompt_tokens,
                    "gen_ai.usage.output_tokens": completion.completion_tokens,
                    "openinference.span.kind": "LLM",
                    "llm.model_name": self.model.model,
                    "llm.token_count.prompt": completion.prompt_tokens,
                    "llm.token_count.completion": completion.completion_tokens,
                    "output.value": f"{completion.tool}({completion.arguments})",
                }
            )
        return completion

    def _act(self, tool: str, arguments: dict[str, Any]) -> ToolResult:
        with tracer.start_as_current_span(f"execute_tool {tool}") as span:
            result = self.tools.run(tool, arguments)
            span.set_attributes(
                {
                    "gen_ai.operation.name": "execute_tool",
                    "gen_ai.tool.name": tool,
                    "openinference.span.kind": "RETRIEVER" if tool == "search_documents" else "TOOL",
                    "input.value": json.dumps(arguments, ensure_ascii=False),
                    "output.value": result.text,
                }
            )
        return result
