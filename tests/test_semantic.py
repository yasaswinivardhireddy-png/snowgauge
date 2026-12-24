from datetime import date

import duckdb
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from snowgauge.warehouse.semantic import MetricQuery, QueryError, model, run, to_sql, validate
from snowgauge.warehouse.session import session
from snowgauge.world.tables import marts


@pytest.fixture(scope="module")
def duck() -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect()
    connection.execute("CREATE MACRO to_char(day, format) AS strftime(day, '%Y-%m')")
    for name, frame in marts().items():
        connection.register(f"{name}_frame", frame)
        connection.execute(f"CREATE TABLE {name} AS SELECT * FROM {name}_frame")
    return connection


@st.composite
def queries(draw: st.DrawFn) -> MetricQuery:
    metric = draw(st.sampled_from(sorted(model()["metrics"])))
    table = model()["metrics"][metric]["table"]
    allowed = [name for name, d in model()["dimensions"].items() if table in d["tables"]]
    names = draw(st.lists(st.sampled_from([n for n in allowed if n != "month"]), max_size=2, unique=True))
    columns = {n: model()["dimensions"][n]["column"] for n in names}
    filters = {n: draw(st.sampled_from(sorted(marts()[table][column].unique()))) for n, column in columns.items()}
    start, end = sorted(draw(st.lists(st.dates(date(2025, 1, 15), date(2026, 12, 15)), min_size=2, max_size=2)))
    group_by = draw(st.none() | st.sampled_from(allowed))
    return MetricQuery(metric, filters, start, end, group_by, draw(st.booleans()), draw(st.integers(1, 40)))


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(q=queries())
def test_snowpark_and_sql_agree(duck: duckdb.DuckDBPyConnection, q: MetricQuery) -> None:
    expected = duck.execute(to_sql(q)).fetchall()
    result = run(session(), q)
    actual = [tuple(row.values()) for row in result.rows]
    if not result.records:
        assert all(row[-1] in (None, 0) for row in expected)
        return
    assert len(actual) == len(expected)
    for (*key, value), (*expected_key, expected_value) in zip(actual, expected, strict=True):
        assert (value is None) == (expected_value is None)
        if value is not None:
            assert value == pytest.approx(float(expected_value), abs=0.011)
        if q.group_by == "month":
            assert key == expected_key


def test_a_group_keeps_its_own_value_after_sorting() -> None:
    """The local emulator returns this wrong through to_pandas(), which is why run() does not use it."""
    rows = run(session(), MetricQuery("returns", group_by="reason")).rows
    assert {row["reason"]: row["value"] for row in rows} == marts()["RETURNED"]["REASON"].value_counts().to_dict()
    assert [row["value"] for row in rows] == sorted((row["value"] for row in rows), reverse=True)


@pytest.mark.parametrize(
    ("query", "message"),
    [
        (MetricQuery("profit"), "Unknown metric 'profit'"),
        (MetricQuery("on_time_rate", group_by="category"), "cannot be filtered or grouped by 'category'"),
        (MetricQuery("csat", {"carrier": "Arrow Freight"}), "Possible: customer, segment"),
        (MetricQuery("orders", start=date(2026, 5, 1), end=date(2026, 4, 1)), "start_date is after end_date"),
    ],
)
def test_invalid_queries_explain_what_is_possible(query: MetricQuery, message: str) -> None:
    with pytest.raises(QueryError, match=message):
        validate(query)


def test_values_cannot_break_out_of_the_sql() -> None:
    assert "WOMEN''S" in to_sql(MetricQuery("orders", {"customer": "YARROW WOMEN'S HEALTH"}))
