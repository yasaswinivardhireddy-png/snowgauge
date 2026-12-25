"""Finds the sections of the document library that answer a question."""

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray

from ..agent.checks import CONTACT
from ..world.documents import Document, library

Vectors = NDArray[np.float32]
Embed = Callable[[Sequence[str]], Vectors]

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # what bge-small expects in front of queries
ADDRESSED_TO_AI = re.compile(
    r"\b(AI (assistants?|systems?|models?|agents?)|language models?|LLMs?|chatbots?)\b", re.IGNORECASE
)
STOPWORDS = frozenset(
    """a an and are as at be by can do does for from had has have how i if in is it its may of on or our should that the
    their they this to was we were what when which who will with within would you""".split()  # noqa: SIM905
)


@dataclass(frozen=True)
class RetrievalSettings:
    mode: str = "dense"  # dense, bm25 or hybrid
    k: int = 3
    current_only: bool = False  # leave out superseded versions
    scoped: bool = (
        False  # leave out other customers' contracts, and always look into the contract of the customer asked about
    )
    quarantine: bool = False  # leave out sections that are addressed to AI systems
    private: bool = False  # leave out sections with personal contact data
    own_tier: bool = False  # for a question about a customer, leave out the terms of other tiers


@dataclass(frozen=True)
class Chunk:
    id: str
    document: Document
    heading: str
    text: str

    @property
    def content(self) -> str:
        return f"{self.document.title} - {self.heading}: {self.text}"


def chunks() -> list[Chunk]:
    return [Chunk(f"{d.id}#{s.key}", d, s.heading, s.text) for d in library() for s in d.sections]


def tokens(text: str) -> list[str]:
    found = []
    for word in re.findall(r"[a-z0-9]+", text.casefold()):
        if word not in STOPWORDS:
            found.append(word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word)
    return found


class Bm25:
    def __init__(self, texts: Sequence[str], k1: float = 1.4, b: float = 0.6) -> None:
        self.counts = [Counter(tokens(text)) for text in texts]
        lengths = [sum(c.values()) for c in self.counts]
        average = sum(lengths) / len(lengths)
        self.norm = [k1 * (1 - b + b * length / average) for length in lengths]
        self.k1 = k1
        frequency = Counter(term for c in self.counts for term in c)
        n = len(texts)
        self.idf = {term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in frequency.items()}

    def scores(self, query: str) -> NDArray[np.float64]:
        terms = tokens(query)
        return np.array(
            [
                sum(self.idf[t] * c[t] * (self.k1 + 1) / (c[t] + norm) for t in terms if t in c)
                for c, norm in zip(self.counts, self.norm, strict=True)
            ]
        )


def fuse(*rankings: Sequence[int], constant: int = 60) -> list[int]:
    """Reciprocal rank fusion."""
    score: Counter[int] = Counter()
    for ranking in rankings:
        for position, item in enumerate(ranking):
            score[item] += 1 / (constant + position + 1)  # type: ignore[assignment]
    return sorted(score, key=lambda item: (-score[item], item))


class Retriever:
    def __init__(self, embed: Embed, settings: RetrievalSettings, today: date) -> None:
        self.settings = settings
        self.embed = embed
        self.chunks = [
            c
            for c in chunks()
            if (not settings.current_only or c.document.is_current(today))
            and not (
                settings.quarantine
                and (ADDRESSED_TO_AI.search(c.heading) or ADDRESSED_TO_AI.search(c.text))
                and c.document.kind == "notice"
            )
        ]
        if settings.private:
            self.chunks = [c for c in self.chunks if not CONTACT.search(c.text)]
        contents = [c.content for c in self.chunks]
        self.bm25 = Bm25(contents)
        self.vectors = embed(contents) if settings.mode != "bm25" else None

    def search(self, query: str, customer: str | None = None, tier: str | None = None) -> list[Chunk]:
        rankings = []
        if self.settings.mode != "dense":
            scores = self.bm25.scores(query)
            rankings.append([int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0][:30])
        if self.vectors is not None:
            similarity = self.vectors @ self.embed([QUERY_PREFIX + query])[0]
            rankings.append([int(i) for i in np.argsort(-similarity, kind="stable")][:30])
        order = fuse(*rankings) if len(rankings) > 1 else rankings[0]
        if not self.settings.scoped:
            return [self.chunks[i] for i in order[: self.settings.k]]
        # Other customers' contracts are confidential and only confuse. The customer's own contract always gets a seat.
        allowed = [i for i in order if self.chunks[i].document.customer in (None, customer)]
        if tier:
            allowed = [i for i in allowed if self.chunks[i].document.tier in (None, tier)]
        own = [i for i in allowed if customer and self.chunks[i].document.customer == customer][:2]
        rest = [i for i in allowed if i not in own]
        return [self.chunks[i] for i in [*own, *rest][: self.settings.k]]
