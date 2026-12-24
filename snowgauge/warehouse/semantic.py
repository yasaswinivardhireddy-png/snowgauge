"""Compiles semantic queries to Snowpark DataFrames, and to the equivalent SQL for people who want to check a number."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from snowflake.snowpark import DataFrame, Session
from snowflake.snowpark import functions as F

MAX_GROUPS = 40


class QueryError(ValueError):
    """The query cannot be answered. The message is written for the model, which can correct the call."""


@dataclass(frozen=True)
class MetricQuery:
    metric: str
    filters: Mapping[str, str] = field(default_factory=dict)
    start: date | None = None
    end: date | None = None
    group_by: str | None = None
    ascending: bool = False
    limit: int = MAX_GROUPS


@dataclass(frozen=True)
class MetricResult:
    query: MetricQuery
    unit: str
    rows: list[dict[str, Any]]  # {"value": ...} or {"<dimension>": ..., "value": ...}
    records: int  # how many records are behind the result; 0 means that nothing matched
    sql: str


@lru_cache(maxsize=1)
def model() -> dict[str, Any]:
    return yaml.safe_load((Path(__file__).parent / "semantic.yaml").read_text(encoding="utf-8"))


def validate(q: MetricQuery) -> None:
    metrics, dimensions = model()["metrics"], model()["dimensions"]
    if q.metric not in metrics:
        raise QueryError(f"Unknown metric '{q.metric}'. Available: {', '.join(metrics)}.")
    table = metrics[q.metric]["table"]
    allowed = [name for name, d in dimensions.items() if table in d["tables"]]
    for name in [*q.filters, *([q.group_by] if q.group_by else [])]:
        if name not in allowed:
            raise QueryError(f"'{q.metric}' cannot be filtered or grouped by '{name}'. Possible: {', '.join(allowed)}.")
    if q.start and q.end and q.start > q.end:
        raise QueryError("start_date is after end_date.")


def _aggregate(value: Mapping[str, Any]) -> F.Column:
    if "count_distinct" in value:
        return F.count_distinct(value["count_distinct"])
    if "avg" in value:
        return F.avg(F.col(value["avg"]) * F.lit(value.get("times", 1)))
    return F.sum(F.col(value["sum"]))


def compile_query(session: Session, q: MetricQuery) -> DataFrame:
    """Returns TOTAL, RECORDS and, for ratios, PER; grouped queries add GROUP_KEY and are sorted by their value."""
    validate(q)
    metric, dimensions = model()["metrics"][q.metric], model()["dimensions"]
    day = F.col(metric["date"])
    frame = session.table(metric["table"])
    for name, value in q.filters.items():
        dimension = dimensions[name]
        column = F.to_char(day, "YYYY-MM") if "month_of" in dimension else F.col(dimension["column"])
        frame = frame.filter(column == F.lit(value))
    if q.start:
        frame = frame.filter(day >= F.lit(q.start))
    if q.end:
        frame = frame.filter(day <= F.lit(q.end))
    per = metric["value"].get("per_distinct")
    aggregates = [_aggregate(metric["value"]).alias("TOTAL"), F.count(day).alias("RECORDS")]
    if per:
        aggregates.append(F.count_distinct(per).alias("PER"))
    if not q.group_by:
        return frame.agg(*aggregates)
    dimension = dimensions[q.group_by]
    key = F.to_char(day, "YYYY-MM") if "month_of" in dimension else F.col(dimension["column"])
    grouped = frame.with_column("GROUP_KEY", key).group_by("GROUP_KEY").agg(*aggregates)
    if q.group_by == "month":
        return grouped.sort(F.col("GROUP_KEY").asc()).limit(q.limit)
    rank = F.col("TOTAL") / F.col("PER") if per else F.col("TOTAL")
    grouped = grouped.with_column("RANK_VALUE", rank)
    order = F.col("RANK_VALUE").asc() if q.ascending else F.col("RANK_VALUE").desc()
    return grouped.sort(order, F.col("GROUP_KEY").asc()).limit(q.limit)


def to_sql(q: MetricQuery) -> str:
    """The same query as SQL. Tests run it on DuckDB and compare the result with Snowpark."""
    validate(q)
    metric, dimensions = model()["metrics"][q.metric], model()["dimensions"]
    day, value = metric["date"], metric["value"]
    if "count_distinct" in value:
        select = f"COUNT(DISTINCT {value['count_distinct']})"
    elif "avg" in value:
        select = f"AVG({value['avg']})" + (f" * {value['times']}" if "times" in value else "")
    else:
        select = f"SUM({value['sum']})" + (
            f" / COUNT(DISTINCT {value['per_distinct']})" if "per_distinct" in value else ""
        )

    def expression(name: str) -> str:
        dimension = dimensions[name]
        return f"TO_CHAR({day}, 'YYYY-MM')" if "month_of" in dimension else str(dimension["column"])

    where = [f"{expression(name)} = '" + text.replace("'", "''") + "'" for name, text in q.filters.items()]
    if q.start:
        where.append(f"{day} >= '{q.start}'")
    if q.end:
        where.append(f"{day} <= '{q.end}'")
    columns = [f"{expression(q.group_by)} AS {q.group_by}"] if q.group_by else []
    sql = f"SELECT {', '.join([*columns, f'{select} AS value'])} FROM {metric['table']}"
    if where:
        sql += " WHERE " + " AND ".join(where)
    if q.group_by:
        order = "1" if q.group_by == "month" else f"value {'ASC' if q.ascending else 'DESC'}, 1"
        sql += f" GROUP BY 1 ORDER BY {order} LIMIT {q.limit}"
    return sql


def run(session: Session, q: MetricQuery) -> MetricResult:
    # collect() and not to_pandas(): after a sort, to_pandas() of the local emulator (Snowpark 1.60) attaches values to
    # the wrong group. tests/test_semantic.py compares every result with DuckDB.
    metric = model()["metrics"][q.metric]
    rows: list[dict[str, Any]] = []
    records = 0
    for record in compile_query(session, q).collect():
        total = record["TOTAL"]
        number = None if total is None or total != total else float(total)
        if number is not None and "per_distinct" in metric["value"]:
            number = number / int(record["PER"]) if record["PER"] else None
        value = None if number is None else round(number, 2)
        rows.append({**({q.group_by: record["GROUP_KEY"]} if q.group_by else {}), "value": value})
        records += int(record["RECORDS"])
    return MetricResult(q, metric["unit"], rows if records else [], records, to_sql(q))
