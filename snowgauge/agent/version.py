"""Agent versions. Every version is a file, so that a change is a diff and an eval compares two files."""

from dataclasses import dataclass, field, fields, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from ..retrieval.search import RetrievalSettings

FOLDER = Path(__file__).parent / "versions"
CURRENT = "v1"  # what the API serves; changing this line is a release and has to pass the gate


@dataclass(frozen=True)
class AgentVersion:
    name: str
    model: str
    instructions: str
    change: str = ""  # what is different from the version it is based on, and which failures that should fix
    based_on: str | None = None
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)
    fuzzy_names: bool = False  # accept shortened and misspelled names, and suggest names when there is no match
    verbose_metrics: bool = False  # put the definition of every metric into the tool description
    context_card: bool = False  # tell the model which customers and periods the question mentions
    verify: int = 0  # how often an answer with unsupported numbers goes back to the model
    max_turns: int = 8


@lru_cache(maxsize=64)
def load(name: str) -> AgentVersion:
    """Loads a version. 'v5-scoped' is v5 with one setting changed, which is how ablations are named."""
    raw: dict[str, Any] = yaml.safe_load((FOLDER / f"{name}.yaml").read_text(encoding="utf-8"))
    base = load(raw["based_on"]) if raw.get("based_on") else None
    known = {f.name for f in fields(AgentVersion)}
    if unknown := set(raw) - known:
        raise ValueError(f"{name}: unknown settings {sorted(unknown)}")
    if retrieval := raw.pop("retrieval", None):
        raw["retrieval"] = replace(base.retrieval if base else RetrievalSettings(), **retrieval)
    return replace(base, **{"change": "", **raw}, name=name) if base else AgentVersion(name=name, **raw)


def names() -> list[str]:
    return sorted(path.stem for path in FOLDER.glob("*.yaml"))
