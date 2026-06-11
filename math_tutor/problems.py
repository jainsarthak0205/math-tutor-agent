"""Word-problem corpus loader.

Named `problems.py` (not `data.py`) so it doesn't collide with the
`math_tutor/data/` package directory.
"""
from __future__ import annotations

import importlib.resources as resources
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class Problem:
    id: str
    category: str
    text: str
    answer: float
    unit: str = ""

    @property
    def question(self) -> str:
        return self.text


class ProblemSet:
    def __init__(self, problems: List[Problem]):
        if not problems:
            raise ValueError("ProblemSet must contain at least one problem")
        self.problems = problems
        self._by_id: Dict[str, Problem] = {p.id: p for p in problems}

    def __len__(self) -> int:
        return len(self.problems)

    def ids(self) -> List[str]:
        return [p.id for p in self.problems]

    def categories(self) -> List[str]:
        seen: List[str] = []
        for p in self.problems:
            if p.category not in seen:
                seen.append(p.category)
        return seen

    def get(self, problem_id: str) -> Problem:
        if problem_id not in self._by_id:
            raise ValueError(
                f"no problem with id={problem_id!r} "
                f"(have: {list(self._by_id)})"
            )
        return self._by_id[problem_id]

    def by_category(self, category: str) -> List[Problem]:
        return [p for p in self.problems if p.category == category]


def bundled_problems_path() -> Path:
    with resources.as_file(
        resources.files("math_tutor.data").joinpath("problems.json")
    ) as p:
        return Path(p)


def load_problems(path: Optional[Path | str] = None) -> ProblemSet:
    p = Path(path) if path else bundled_problems_path()
    raw = json.loads(Path(p).read_text(encoding="utf-8"))
    problems = [
        Problem(
            id=item["id"],
            category=item["category"],
            text=item["text"],
            answer=float(item["answer"]),
            unit=item.get("unit", ""),
        )
        for item in raw
    ]
    return ProblemSet(problems)
