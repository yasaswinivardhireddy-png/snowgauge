"""Keeps every answer with its trace, collects feedback, and turns reviewed answers into eval cases.

This closes the loop. An answer goes to a person if it failed a check, if a user complained, or at random: checks and
users miss answers that look plausible. What that person decides becomes a golden case, and the next version has to get
it right.
"""

import json
import random
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..agent import checks
from ..agent.checks import DATE
from ..agent.loop import Trace
from ..evals.cases import Case

SCHEMA = """
CREATE TABLE IF NOT EXISTS answers (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    version TEXT NOT NULL,
    question TEXT NOT NULL,
    trace TEXT NOT NULL,
    flags TEXT NOT NULL,              -- reasons for a review: failed checks, complaints, or "sample"
    state TEXT NOT NULL,              -- released, waiting or reviewed
    reviewer TEXT, verdict TEXT,      -- approved or corrected
    kind TEXT, expected TEXT,         -- the right answer
    reviewed_at TEXT
);
CREATE INDEX IF NOT EXISTS answers_by_state ON answers (state, created_at);
"""
KINDS = ("number", "name", "date", "yes_no", "not_available", "refused")


class NotFound(LookupError):
    pass


class AnswerStore:
    def __init__(self, path: str | Path = ":memory:", sample: float = 0.0, seed: int | None = None) -> None:
        """A share of `sample` of the answers that passed every check is reviewed too."""
        self.sample, self.random = sample, random.Random(seed)
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        self.db.executescript(SCHEMA)

    def _execute(self, sql: str, *values: Any) -> list[sqlite3.Row]:
        with self.lock:
            return self.db.execute(sql, values).fetchall()

    def add(self, trace: Trace) -> str:
        """Stores an answer. One that failed a check is held until a person has looked at it."""
        answer_id = uuid.uuid4().hex
        reasons = trace.flags or (["sample"] if self.random.random() < self.sample else [])
        self._execute(
            "INSERT INTO answers (id, created_at, version, question, trace, flags, state) VALUES (?, ?, ?, ?, ?, ?, ?)",
            answer_id,
            _now(),
            trace.version,
            trace.question,
            json.dumps(trace.to_dict(), ensure_ascii=False),
            json.dumps(reasons),
            "waiting" if reasons else "released",
        )
        return answer_id

    def get(self, answer_id: str) -> dict[str, Any]:
        rows = self._execute("SELECT * FROM answers WHERE id = ?", answer_id)
        if not rows:
            raise NotFound(answer_id)
        return {**dict(rows[0]), "trace": json.loads(rows[0]["trace"]), "flags": json.loads(rows[0]["flags"])}

    def complain(self, answer_id: str, comment: str) -> None:
        """A user says that the answer is wrong, so it goes to the review queue."""
        flags = [*self.get(answer_id)["flags"], f"user: {comment}" if comment else "user"]
        self._execute(
            "UPDATE answers SET flags = ?, state = 'waiting' WHERE id = ? AND state != 'reviewed'",
            json.dumps(flags, ensure_ascii=False),
            answer_id,
        )

    def waiting(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._execute("SELECT id FROM answers WHERE state = 'waiting' ORDER BY created_at LIMIT ?", limit)
        return [self.get(row["id"]) for row in rows]

    def review(self, answer_id: str, reviewer: str, kind: str | None = None, expected: str | None = None) -> None:
        """Approves an answer, or corrects it if the right answer is given."""
        if (kind is None) != (expected is None) or (kind and kind not in KINDS):
            raise ValueError(f"a correction needs the right answer and its kind: {', '.join(KINDS)}")
        verdict = "corrected" if kind else "approved"
        if not kind:
            trace = Trace.from_dict(self.get(answer_id)["trace"])
            kind, expected = kind_of(trace), trace.value if trace.status == "answered" else ""
        self.get(answer_id)
        self._execute(
            "UPDATE answers SET state = 'reviewed', reviewer = ?, verdict = ?, kind = ?, expected = ?, reviewed_at = ? "
            "WHERE id = ?",
            reviewer,
            verdict,
            kind,
            expected,
            _now(),
            answer_id,
        )

    def cases(self) -> list[Case]:
        """Reviewed answers as golden cases, one per question. The evidence they need is not known."""
        rows = self._execute("SELECT * FROM answers WHERE state = 'reviewed' ORDER BY reviewed_at")
        latest = {row["question"].casefold().strip(): row for row in rows}
        return [
            Case(f"trace-{row['id'][:8]}", "traces", "from production", row["question"], row["kind"], row["expected"])
            for row in latest.values()
        ]


def kind_of(trace: Trace) -> str:
    """How the value of an approved answer has to be compared."""
    if trace.status != "answered":
        return trace.status
    if trace.value.casefold().rstrip(".") in ("yes", "no"):
        return "yes_no"
    if DATE.fullmatch(trace.value):
        return "date"
    return "number" if checks.numbers(trace.value) else "name"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")
