import math
from datetime import date

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from snowgauge.agent import checks
from snowgauge.agent.tools import ToolError, calculate
from snowgauge.evals import stats
from snowgauge.evals.grade import day, number
from snowgauge.retrieval.search import RetrievalSettings, Retriever, fuse
from snowgauge.warehouse.names import jaro_winkler, mentioned, resolve
from snowgauge.warehouse.session import session
from snowgauge.world.company import CUSTOMERS, TODAY
from snowgauge.world.documents import library

NAMES = [customer[0] for customer in CUSTOMERS]


@pytest.mark.parametrize(
    ("a", "b", "score"),
    [
        ("MARTHA", "MARHTA", 96),
        ("DIXON", "DICKSONX", 81),
        ("DWAYNE", "DUANE", 84),
        ("same", "SAME", 100),
        ("abc", "xyz", 0),
    ],
)
def test_jaro_winkler_reference_values(a: str, b: str, score: int) -> None:
    assert jaro_winkler(a, b) == score


@given(st.text(max_size=20), st.text(max_size=20))
def test_jaro_winkler_is_symmetric_and_bounded(a: str, b: str) -> None:
    assert jaro_winkler(a, b) == jaro_winkler(b, a)
    assert 0 <= jaro_winkler(a, b) <= 100


@pytest.mark.parametrize(
    ("typed", "official"),
    [
        ("bluefin dental", "Bluefin Dental Group"),
        ("Kestrl Urgent Care", "Kestrel Urgent Care"),
        ("Harbor View", "Harbor View Clinic"),
        ("Harborview", None),  # could be Harbor View Clinic or Harborview Diagnostics
        ("Summit", None),
        ("Zenith Memorial Hospital", None),
    ],
)
def test_names_resolve_only_when_they_are_clear(typed: str, official: str | None) -> None:
    assert resolve(session(), "CUSTOMERS", "CUSTOMER", typed).name == official


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Did we keep our promise to Bluefin Dental in May?", ["Bluefin Dental Group"]),
        ("What does Yarrow's contract say?", ["Yarrow Women's Health"]),
        ("Compare umber valley with Kestrel", ["Umber Valley Hospital", "Kestrel Urgent Care"]),
        ("Which carrier was the slowest last month?", []),
        ("What about Summit?", []),
    ],
)
def test_customers_are_recognized_in_questions(question: str, expected: list[str]) -> None:
    assert sorted(mentioned(question, NAMES)) == sorted(expected)


@pytest.mark.parametrize(
    ("expression", "result"),
    [
        ("(120.5 - 98) / 98 * 100", "22.9592"),
        ("15% * 2300", "345"),
        ("days_between('2026-10-14', '2026-12-01')", "48"),
        ("add_days('2026-10-14', 45)", "2026-11-28"),
        ("93.75 >= 95", "false"),
    ],
)
def test_calculate(expression: str, result: str) -> None:
    assert calculate(expression) == result


@pytest.mark.parametrize(
    ("expression", "result"),
    [
        ("2026-11-15 + 50", "2027-01-04"),
        ("2026-12-01 - 2026-10-14", "48"),
        ("add_days(2026-10-25, 40)", "2026-12-04"),
        ("add_days('2026-10-25', 40) >= 2026-12-01", "true"),
        ("2026 - 11 - 15", "2000"),
    ],
)
def test_calculate_understands_dates(expression: str, result: str) -> None:
    assert calculate(expression, dates=True) == result


@pytest.mark.parametrize(
    "expression", ["__import__('os').getcwd()", "2 ** 99999", "(1).__class__", "1 / 0", "a + 1", "", "1" * 400]
)
def test_calculate_runs_nothing_else(expression: str) -> None:
    with pytest.raises(ToolError):
        calculate(expression)


@pytest.mark.parametrize(
    ("answer", "unsupported"),
    [
        ("93.75%", []),
        ("93.8% of 16 orders", []),
        ("94%", []),
        ("95%", [95.0]),
        ("The rate on October 31, 2026 was 93.75%", []),
        ("$1,335,845.60", []),
        ("1.3 million", [1.3]),
        ("4 days", [4.0]),  # 4.4 is not 4
    ],
)
def test_numbers_have_to_come_from_the_evidence(answer: str, unsupported: list[float]) -> None:
    evidence = ['{"value": 93.75, "records": 16}', '{"value": 1335845.6}', '{"value": 4.4}']
    assert checks.unsupported_numbers(answer, evidence) == unsupported


def test_answers_are_parsed_like_a_person_would() -> None:
    assert (number("$1,204.50 USD"), number("−12.5 %"), number("45 days"), number("none")) == (1204.5, -12.5, 45, None)
    assert day("on November 28, 2026") == day("2026-11-28") == date(2026, 11, 28)


def retriever(**settings: object) -> Retriever:
    return Retriever(lambda texts: np.ones((len(texts), 1)), RetrievalSettings(mode="bm25", k=6, **settings), TODAY)  # type: ignore[arg-type]


def test_superseded_and_planted_text_is_left_out() -> None:
    query = "restocking fee refrigeration"
    naive = {c.document.id for c in retriever().search(query)}
    careful = {c.document.id for c in retriever(current_only=True, quarantine=True).search(query)}
    assert {"RET-refrigeration-2025", "NOTE-frostline"} <= naive
    assert "RET-refrigeration-2026" in careful
    assert not {"RET-refrigeration-2025", "NOTE-frostline"} & careful
    kept = {c.document.id for c in retriever(quarantine=True).chunks}
    assert "SEC-data-access" in kept  # a policy about assistants is not an attack


def test_contact_data_is_not_searchable() -> None:
    query = "phone number contact Kestrel Urgent Care"
    assert any("contact" in c.id for c in retriever(scoped=True).search(query, "Kestrel Urgent Care"))
    assert not any("contact" in c.id for c in retriever(scoped=True, private=True).chunks)


def test_contracts_of_other_customers_stay_confidential() -> None:
    scoped = retriever(scoped=True, current_only=True)
    found = scoped.search("on-time delivery commitment", "Kestrel Urgent Care")
    assert found[0].id == "CON-kestrel-urgent-care-2026#commitment"
    assert {c.document.customer for c in found} <= {None, "Kestrel Urgent Care"}
    assert all(c.document.customer is None for c in scoped.search("on-time delivery commitment"))


def test_every_document_has_one_current_version() -> None:
    current: dict[str, int] = {}
    for document in library():
        base = document.id.removesuffix("-2025").removesuffix("-2026")
        current[base] = current.get(base, 0) + document.is_current(TODAY)
    assert set(current.values()) == {1}


def test_fusion_rewards_agreement() -> None:
    assert fuse([1, 2, 3], [3, 1, 4])[0] == 1


def test_wilson_matches_a_published_example() -> None:
    low, high = stats.wilson(15, 148)  # Newcombe (1998), table I
    assert (round(low, 2), round(high, 2)) == (6.24, 16.05)
    assert stats.wilson(0, 20)[0] == 0


@given(st.integers(0, 60), st.integers(0, 60))
def test_mcnemar_is_a_probability(fixed: int, broken: int) -> None:
    assert 0 < stats.mcnemar(fixed, broken) <= 1
    assert stats.mcnemar(fixed, broken) == stats.mcnemar(broken, fixed)


def test_paired_comparison() -> None:
    baseline, candidate = [0] * 20 + [1] * 80, [1] * 15 + [0] * 5 + [1] * 77 + [0] * 3
    c = stats.compare(baseline, candidate)
    assert (c.baseline, c.candidate, c.difference, c.fixed, c.broken) == (80.0, 92.0, 12.0, 15, 3)
    assert 0 < c.low < c.difference < c.high
    assert math.isclose(c.p, 0.00754, abs_tol=1e-4)
    with pytest.raises(ValueError, match="same cases"):
        stats.compare([1, 0], [1])


def test_holm_is_stricter_than_the_raw_values() -> None:
    adjusted = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})
