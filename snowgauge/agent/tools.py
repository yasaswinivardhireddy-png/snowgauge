"""The tools of the agent. All of them only read."""

import ast
import json
import operator
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from functools import cached_property
from typing import Any

from snowflake.snowpark import Session
from snowflake.snowpark import functions as F

from ..retrieval.search import Chunk, Retriever
from ..warehouse import semantic
from ..warehouse.names import mentioned, resolve
from ..warehouse.semantic import MetricQuery, QueryError
from ..world.company import FIRST_DAY, LAST_DAY

# Names that people shorten or misspell, and where the official spelling is found.
NAMED = {"customer": ("CUSTOMERS", "CUSTOMER"), "product": ("PRODUCTS", "PRODUCT")}
BELONGS_TO_CUSTOMER = ("segment", "region", "tier")


ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
BARE_DAY = re.compile(r"(?<![\w'\"-])(\d{4}-\d{2}-\d{2})(?![\w'\"-])")


class ToolError(ValueError):
    """The call was wrong. The message goes back to the model."""


@dataclass
class ToolResult:
    text: str  # what the model sees
    chunks: list[Chunk] = field(default_factory=list)
    values: list[dict[str, Any]] = field(default_factory=list)  # every number that came from the warehouse
    sql: str | None = None


_OPERATORS: dict[type[ast.AST], Callable[..., Any]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
    ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
    ast.Eq: operator.eq, ast.NotEq: operator.ne,
}  # fmt: skip
_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "round": round, "abs": abs, "min": min, "max": max,
    "days_between": lambda a, b: (date.fromisoformat(b) - date.fromisoformat(a)).days,
    "add_days": lambda day, n: (date.fromisoformat(day) + timedelta(days=int(n))).isoformat(),
}  # fmt: skip


def _combine(op: type[ast.AST], left: Any, right: Any) -> Any:
    """Arithmetic, and what people mean by a date plus some days or by the difference of two dates."""
    if isinstance(left, str) and ISO_DAY.fullmatch(left):
        if isinstance(right, str) and op is ast.Sub:
            return _FUNCTIONS["days_between"](right, left)
        if isinstance(right, int) and op in (ast.Add, ast.Sub):
            return _FUNCTIONS["add_days"](left, right if op is ast.Add else -right)
    return _OPERATORS[op](left, right)


def calculate(expression: str, dates: bool = False) -> str:
    """Evaluates arithmetic and date expressions. Walks the syntax tree, so nothing else can run.

    With `dates`, a date does not need quotes. Without, 2026-11-15 + 50 is a subtraction and gives 2050.
    """

    def value(node: ast.AST) -> Any:
        match node:
            case ast.Expression(body=body):
                return value(body)
            case ast.Constant(value=constant) if isinstance(constant, int | float | str) and not isinstance(
                constant, bool
            ):
                return constant
            case ast.BinOp(left=left, op=op, right=right) if type(op) in _OPERATORS:
                return _combine(type(op), value(left), value(right))
            case ast.UnaryOp(op=op, operand=operand) if type(op) in _OPERATORS:
                return _OPERATORS[type(op)](value(operand))
            case ast.Compare(left=left, ops=[op], comparators=[right]) if type(op) in _OPERATORS:
                return _OPERATORS[type(op)](value(left), value(right))
            case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if name in _FUNCTIONS:
                return _FUNCTIONS[name](*(value(arg) for arg in args))
        raise ToolError(
            f"Not supported: {ast.unparse(node)[:80]}. Use + - * / ( ), comparisons, {', '.join(_FUNCTIONS)}."
        )

    if len(expression) > 300:
        raise ToolError("The expression is too long.")
    if dates:
        expression = BARE_DAY.sub(r"'\1'", expression)
    try:
        result = value(ast.parse(expression.strip().replace("%", "/100").replace("$", ""), mode="eval"))
    except ToolError:
        raise
    except (SyntaxError, TypeError, ValueError, ZeroDivisionError, OverflowError) as error:
        raise ToolError(
            f"Cannot evaluate this: {error}. Write numbers without units and dates as '2026-10-31'."
        ) from error
    return f"{result:.4f}".rstrip("0").rstrip(".") if isinstance(result, float) else str(result).lower()


def _day(text: Any, name: str) -> date | None:
    if text in (None, ""):
        return None
    try:
        return date.fromisoformat(str(text))
    except ValueError as error:
        raise ToolError(f"{name} must look like 2026-10-31.") from error


class Toolbox:
    def __init__(
        self,
        session: Session,
        retriever: Retriever,
        strict: bool,
        metric_tool: str = "plain",
        exact_dates: bool = False,
    ) -> None:
        self.session = session
        self.retriever = retriever
        self.strict = strict
        self.metric_tool = metric_tool
        self.exact_dates = exact_dates
        self._known: dict[str, tuple[str, ...]] = {}
        self._lock = threading.Lock()  # the local emulator of Snowpark is not safe for parallel use

    def schemas(self) -> list[dict[str, Any]]:
        metrics = semantic.model()["metrics"]
        text = {"type": "string"}
        names = [name for name in semantic.model()["dimensions"] if name != "month"]
        filters: dict[str, Any] = {
            "type": "object",
            "properties": {name: text for name in names},
            "additionalProperties": False,
        }
        described = ""
        if self.metric_tool != "plain":
            described = (
                " Set only the filters that the question asks for, and group only when it asks for a comparison. "
                "Groups come with the total: never add up or average the groups yourself."
                + "".join(f"\n- {name}: {metric['description']}" for name, metric in metrics.items())
            )
        if self.metric_tool == "enums":
            choices = {name: {"type": "string", "enum": self.possible[name]} for name in self.possible}
            filters["properties"] = {name: choices.get(name, text) for name in names}
        elif self.metric_tool == "list":
            # Offered one optional field per filter, a small model fills in all of them. In a list, each is a choice.
            filters = {
                "type": "array",
                "maxItems": 3,
                "description": "Empty for the whole company. "
                + " ".join(f"{k}: {', '.join(v)}." for k, v in self.possible.items()),
                "items": {
                    "type": "object",
                    "properties": {"by": {"type": "string", "enum": names}, "is": text},
                    "required": ["by", "is"],
                    "additionalProperties": False,
                },
            }
        search = {"query": text}
        if self.retriever.settings.scoped:
            search["customer"] = {
                "type": "string",
                "description": "Set this when the question is about one customer, to include its contract.",
            }
        return [
            _tool("search_documents", "Search policies, contracts and procedures.", search, ["query"]),
            _tool(
                "query_metric",
                "Get a business metric from the data warehouse." + described,
                {
                    "metric": {"type": "string", "enum": list(metrics)},
                    "filters": filters,
                    "start_date": {"type": "string", "description": "First day, YYYY-MM-DD"},
                    "end_date": {"type": "string", "description": "Last day, YYYY-MM-DD"},
                    "group_by": {"type": "string", "enum": list(semantic.model()["dimensions"])},
                    "order": {"type": "string", "enum": ["highest_first", "lowest_first"]},
                    "limit": {"type": "integer"},
                },
                ["metric", "filters"] if self.metric_tool == "list" else ["metric"],
            ),
            _tool("get_customer", "Get the tier, segment and region of a customer.", {"name": text}, ["name"]),
            _tool(
                "get_order",
                "Get one order with its dates, status and items.",
                {"order_id": {"type": "integer"}},
                ["order_id"],
            ),
            _tool(
                "calculate",
                "Evaluate arithmetic, comparisons and dates, for example (120.5 - 98) / 98 * 100, "
                "days_between('2026-10-01', '2026-12-01') or add_days('2026-10-01', 30).",
                {"expression": text},
                ["expression"],
            ),
            _tool(
                "answer",
                "Give the final answer.",
                {
                    "status": {"type": "string", "enum": ["answered", "not_available", "refused"]},
                    "value": {
                        "type": "string",
                        "description": "Only the result: a number without unit, a name, a date as YYYY-MM-DD, yes or "
                        "no. Empty if there is none.",
                    },
                    "answer": {"type": "string", "description": "One or two sentences for the colleague."},
                },
                ["status", "value", "answer"],
            ),
        ]

    def run(self, name: str, arguments: Mapping[str, Any]) -> ToolResult:
        with self._lock:
            return self._run(name, arguments)

    def _run(self, name: str, arguments: Mapping[str, Any]) -> ToolResult:
        try:
            match name:
                case "search_documents":
                    return self._search(arguments)
                case "query_metric":
                    return self._metric(arguments)
                case "get_customer":
                    return self._customer(arguments)
                case "get_order":
                    return self._order(arguments)
                case "calculate":
                    return ToolResult(calculate(str(arguments.get("expression", "")), self.exact_dates))
        except (ToolError, QueryError) as error:
            return ToolResult(f"Error: {error}")
        return ToolResult(f"Error: there is no tool called '{name}'.")

    def official_name(self, kind: str, text: str) -> str:
        if not self.strict:
            return text
        table, column = NAMED[kind]
        if clear := mentioned(text, self._names(table, column)):
            return clear[0]
        found = resolve(self.session, table, column, text)
        if found.name:
            return found.name
        if found.candidates:
            raise ToolError(f"There is no {kind} called '{text}'. Did you mean {' or '.join(found.candidates)}?")
        raise ToolError(f"There is no {kind} called '{text}' and nothing similar, so there is no data about it.")

    def _names(self, table: str, column: str) -> tuple[str, ...]:
        if table not in self._known:
            rows = self.session.table(table).select(column).distinct().collect()
            self._known[table] = tuple(sorted(str(row[0]) for row in rows))
        return self._known[table]

    @cached_property
    def possible(self) -> dict[str, list[str]]:
        """Every value of the short dimensions, for example the four regions."""
        values = {}
        for name, dimension in semantic.model()["dimensions"].items():
            if "column" in dimension and name not in NAMED:
                rows = self.session.table(dimension["tables"][0]).select(dimension["column"]).distinct().collect()
                values[name] = sorted(str(row[0]) for row in rows)
        return values

    def _filters(self, metric: str, given: Mapping[str, Any]) -> dict[str, str]:
        """Turns what the model wrote into exact values, and reports everything that is wrong at once."""
        filters = {name: str(value) for name, value in given.items() if value not in (None, "")}
        if not self.strict:
            return filters
        checked, problems = {}, []
        for name, text in filters.items():
            try:
                semantic.validate(MetricQuery(metric, {name: text}))
                if name in NAMED:
                    checked[name] = self.official_name(name, text)
                    continue
                wanted = text.casefold().removesuffix("s")
                match = [value for value in self.possible[name] if value.casefold().removesuffix("s") == wanted]
                if not match:
                    choices = ", ".join(self.possible[name])
                    raise ToolError(f"There is no {name} '{text}'. Possible: {choices}, or leave this filter out.")
                checked[name] = match[0]
            except (ToolError, QueryError) as error:
                problems.append(str(error))
        if problems:
            raise ToolError(" ".join(problems))
        if (
            "customer" in checked
        ):  # a customer has one segment, region and tier, so these can only be redundant or wrong
            checked = {name: value for name, value in checked.items() if name not in BELONGS_TO_CUSTOMER}
        return checked

    def _search(self, arguments: Mapping[str, Any]) -> ToolResult:
        query, customer, tier = str(arguments.get("query", "")), arguments.get("customer"), None
        if self.retriever.settings.own_tier and not customer:
            found = mentioned(query, self._names(*NAMED["customer"]))
            customer = found[0] if len(found) == 1 else None
        if customer and self.retriever.settings.scoped:
            customer = self.official_name("customer", str(customer))
        if customer and self.retriever.settings.own_tier:
            rows = self.session.table("CUSTOMERS").filter(F.col("CUSTOMER") == F.lit(customer)).collect()
            tier = str(rows[0]["TIER"])
        chunks = self.retriever.search(query, customer, tier)
        if not chunks:
            return ToolResult("No documents found.")
        text = "\n".join(f"[{c.document.id}] {c.document.title} - {c.heading}\n{c.text}" for c in chunks)
        return ToolResult(text, chunks=chunks)

    def _metric(self, arguments: Mapping[str, Any]) -> ToolResult:
        given = arguments.get("filters") or {}
        if isinstance(given, list):
            given = {str(f.get("by")): f.get("is") for f in given if isinstance(f, Mapping)}
        if not isinstance(given, Mapping):
            raise ToolError("filters must be an object.")
        filters = self._filters(str(arguments.get("metric", "")), given)
        query = MetricQuery(
            metric=str(arguments.get("metric", "")),
            filters=filters,
            start=_day(arguments.get("start_date"), "start_date"),
            end=_day(arguments.get("end_date"), "end_date"),
            group_by=arguments.get("group_by") or None,
            ascending=arguments.get("order") == "lowest_first",
            limit=max(1, min(int(arguments.get("limit") or 12), semantic.MAX_GROUPS)),
        )
        result = semantic.run(self.session, query)
        shown: dict[str, Any] = {"metric": query.metric, "unit": result.unit}
        if filters:
            shown["filters"] = filters
        if query.start or query.end:
            shown["period"] = f"{query.start or 'first record'} to {query.end or 'last record'}"
        if query.group_by:
            shown["rows"] = {str(row[query.group_by]): row["value"] for row in result.rows}
            if self.metric_tool != "plain" and result.rows:
                total = semantic.run(self.session, replace(query, group_by=None)).rows[0]["value"]
                shown["total"] = total
                result.rows.append({query.group_by: "total", "value": total})
        else:
            shown["value"] = result.rows[0]["value"] if result.rows else None
        shown["records"] = result.records
        if self.strict and not result.records:
            shown["note"] = f"Nothing matches. The data covers {FIRST_DAY} to {LAST_DAY}."
        values = [
            {"metric": query.metric, "key": row.get(query.group_by or ""), "value": row["value"]} for row in result.rows
        ]
        return ToolResult(json.dumps(shown, ensure_ascii=False), values=values, sql=result.sql)

    def _customer(self, arguments: Mapping[str, Any]) -> ToolResult:
        name = self.official_name("customer", str(arguments.get("name", "")))
        found = self.session.table("CUSTOMERS").filter(F.col("CUSTOMER") == F.lit(name)).collect()
        if not found:
            return ToolResult(f"Error: there is no customer called '{name}'.")
        shown = {key.lower(): found[0][key] for key in ("CUSTOMER", "TIER", "SEGMENT", "REGION")}
        return ToolResult(json.dumps(shown, ensure_ascii=False))

    def _order(self, arguments: Mapping[str, Any]) -> ToolResult:
        number = re.sub(r"\D", "", str(arguments.get("order_id", "")))
        orders = self.session.table("ORDERS").filter(F.col("ORDER_ID") == F.lit(int(number or 0))).collect()
        if not orders:
            return ToolResult(f"Error: there is no order {number}.")
        order = orders[0]
        customers = (
            self.session.table("CUSTOMERS").filter(F.col("CUSTOMER_ID") == F.lit(int(order["CUSTOMER_ID"]))).collect()
        )
        lines = self.session.table("ORDER_LINES").filter(F.col("ORDER_ID") == F.lit(int(order["ORDER_ID"])))
        items = lines.join(self.session.table("PRODUCTS"), "PRODUCT_ID").sort("LINE_NO").collect()
        shown = {
            "order_id": int(order["ORDER_ID"]),
            "customer": customers[0]["CUSTOMER"],
            "tier": customers[0]["TIER"],
            "status": order["STATUS"],
            "order_date": str(order["ORDER_DATE"]),
            "promised_date": str(order["PROMISED_DATE"]),
            "delivered_date": str(order["DELIVERED_DATE"]) if order["DELIVERED_DATE"] else None,
            "carrier": order["CARRIER"],
            "freight_cost": round(float(order["FREIGHT_COST"]), 2),
            "items": [
                {"product": i["PRODUCT"], "category": i["CATEGORY"], "quantity": int(i["QUANTITY"]),
                 "net_amount": round(float(i["NET_AMOUNT"]), 2)}
                for i in items
            ],
        }  # fmt: skip
        return ToolResult(
            json.dumps(shown, ensure_ascii=False), values=[{"metric": "order", "key": None, "value": int(number)}]
        )


def _tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    parameters = {"type": "object", "properties": properties, "required": required, "additionalProperties": False}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}
