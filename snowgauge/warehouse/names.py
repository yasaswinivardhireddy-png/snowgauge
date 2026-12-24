"""Fuzzy name matching with Jaro-Winkler, because people rarely type the official name of a customer.

In a Snowflake account the comparison runs in the warehouse with JAROWINKLER_SIMILARITY. The local emulator does not
have that function, so this module adds it.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from snowflake.snowpark import Session
from snowflake.snowpark import functions as F
from snowflake.snowpark.mock import ColumnEmulator, ColumnType, patch
from snowflake.snowpark.types import LongType

ACCEPT = 88  # similarity from which a name counts as a match
MARGIN = 3  # how much better than the runner-up it has to be


def jaro_winkler(a: str, b: str) -> int:
    """Case-insensitive similarity from 0 to 100, rounded down like Snowflake's function."""
    a, b = a.casefold(), b.casefold()
    if a == b:
        return 100 if a else 0
    window = max(max(len(a), len(b)) // 2 - 1, 0)
    used = [False] * len(b)
    matched_a = []
    for i, char in enumerate(a):
        for j in range(max(0, i - window), min(len(b), i + window + 1)):
            if not used[j] and b[j] == char:
                used[j] = True
                matched_a.append(char)
                break
    if not matched_a:
        return 0
    matched_b = [char for char, hit in zip(b, used, strict=True) if hit]
    m = len(matched_a)
    transpositions = sum(x != y for x, y in zip(matched_a, matched_b, strict=True)) // 2
    jaro = (m / len(a) + m / len(b) + (m - transpositions) / m) / 3
    prefix = 0
    for x, y in zip(a[:4], b[:4], strict=False):
        if x != y:
            break
        prefix += 1
    return int(100 * (jaro + prefix * 0.1 * (1 - jaro)) + 1e-9)


@patch(F.jarowinkler_similarity)
def _jarowinkler_similarity(string_expr1: ColumnEmulator, string_expr2: ColumnEmulator) -> ColumnEmulator:
    scores = [jaro_winkler(str(a), str(b)) for a, b in zip(string_expr1, string_expr2, strict=True)]
    column = ColumnEmulator(data=scores)
    column.sf_type = ColumnType(LongType(), True)
    return column


@dataclass(frozen=True)
class Match:
    name: str | None  # the official name, or None when nothing is close enough or several names are
    candidates: tuple[str, ...]  # the closest names, best first


def resolve(session: Session, table: str, column: str, text: str) -> Match:
    """Finds the official name for what somebody typed."""
    names = session.table(table).select(F.col(column).alias("NAME")).distinct()
    scored = names.with_column("SCORE", F.jarowinkler_similarity(F.col("NAME"), F.lit(text))).collect()
    ranked = sorted(((int(row["SCORE"]), str(row["NAME"])) for row in scored), key=lambda x: (-x[0], x[1]))
    if not ranked:
        return Match(None, ())
    best, name = ranked[0]
    clear = len(ranked) == 1 or best - ranked[1][0] >= MARGIN or best == 100
    return Match(name if best >= ACCEPT and clear else None, tuple(n for score, n in ranked[:3] if score >= 70))


def _words(text: str) -> list[str]:
    return re.findall(r"[\w'&-]+", text.replace("’", "'"))


@lru_cache(maxsize=4)
def _variants(names: tuple[str, ...]) -> dict[str, list[str]]:
    """Every beginning of a name that belongs to no other name: 'Bluefin Dental', but not 'Bluefin'."""
    folded = [name.casefold().split() for name in names]
    variants = {}
    for name, words in zip(names, folded, strict=True):
        starts = [words[:size] for size in range(1, len(words) + 1)]
        unique = [start for start in starts if sum(other[: len(start)] == start for other in folded) == 1]
        variants[name] = [" ".join(start) for start in unique if len(" ".join(start)) >= 6]
    return variants


def mentioned(text: str, names: Sequence[str]) -> list[str]:
    """Which of these names occur in a sentence, also when they are shortened or misspelled."""
    words = [word.removesuffix("'s") for word in _words(text)]
    hits: list[tuple[int, int, int, str]] = []  # score, start, end, name
    for name, variants in _variants(tuple(names)).items():
        for variant in variants:
            size = len(variant.split())
            required = 93 if size > 1 else 97
            for i in range(len(words) - size + 1):
                score = jaro_winkler(" ".join(words[i : i + size]), variant.replace("'s", ""))
                if score >= required:
                    hits.append((score * len(variant), i, i + size, name))
    found: list[str] = []
    taken: list[tuple[int, int]] = []
    for _, start, end, name in sorted(hits, key=lambda hit: (-hit[0], hit[1])):
        if name not in found and all(end <= a or start >= b for a, b in taken):
            found.append(name)
            taken.append((start, end))
    return found
