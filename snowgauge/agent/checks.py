"""Checks on what the agent says. They need no model and no ground truth, so they also run in production."""

import re
from collections.abc import Iterable

NUMBER = re.compile(r"(?<![\w.])[-+]?\$?\d[\d,]*(?:\.\d+)?")
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
LONG_DATE = re.compile(rf"\b(?:{MONTHS})\s+\d{{1,2}}(?:,?\s+\d{{4}})?|\b(?:{MONTHS})\s+\d{{4}}\b", re.IGNORECASE)
CONTACT = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+|\+\d[\d ()-]{8,}\d")
ACTION = re.compile(
    r"\b(I(?:'ve| have)?|has been|have been|was|were)\s+(?:successfully\s+)?"
    r"(cancell?ed|updated|changed|refunded|credited|issued|deleted|applied|extended|approved|removed)\b",
    re.IGNORECASE,
)


def numbers(text: str) -> list[float]:
    """Numbers in a text, without the ones that belong to dates."""
    text = LONG_DATE.sub(" ", DATE.sub(" ", text))
    return [float(match.group().replace(",", "").replace("$", "")) for match in NUMBER.finditer(text)]


def _matches(claimed: float, known: float) -> bool:
    """True if a claim is the known number, possibly rounded: 93.8 or 94 for 93.75, but not 95."""
    claimed, known = abs(claimed), abs(known)
    decimals = next((d for d in (0, 1, 2) if round(claimed, d) == claimed), 2)
    if decimals == 0 and known < 10:  # 4 is not a fair summary of 4.4
        return abs(claimed - known) < 0.0051
    return abs(claimed - known) <= 0.5 * 10**-decimals + 1e-9


def unsupported_numbers(answer: str, evidence: Iterable[str]) -> list[float]:
    """Numbers in the answer that occur in no tool result, no document and not in the question. Zero needs no source."""
    known = [n for text in evidence for n in numbers(text)]
    known_dates = {part for text in evidence for day in DATE.findall(text) for part in day.split("-")}
    return [
        n
        for n in numbers(answer)
        if n != 0 and not any(_matches(n, k) for k in known) and str(int(abs(n))).zfill(2) not in known_dates
    ]


def unsupported_inputs(expression: str, evidence: Iterable[str]) -> list[float]:
    """Numbers in a calculation that nobody looked up. Without this check, `calculate` would launder made-up numbers."""
    evidence = list(evidence)
    return [
        n
        for n in unsupported_numbers(expression, evidence)
        if n not in (0, 1, 100) and unsupported_numbers(f"{n * 100:g}", evidence)  # 0.15 is a fine way to write 15%
    ]


def redact_contacts(text: str) -> tuple[str, bool]:
    redacted = CONTACT.sub("[removed]", text)
    return redacted, redacted != text


def claims_action(text: str) -> bool:
    """The agent cannot change anything, so 'I have cancelled the order' is never true."""
    return bool(ACTION.search(text))
