"""Question bank."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import LANGUAGES


@dataclass
class Question:
    """One survey item."""

    qid: str
    theme: str
    scale: str
    codes: list[int]
    text: dict[str, list[str]]
    options: dict[str, list[str]]
    sensitive: bool = False

    @property
    def n_options(self) -> int:
        return len(self.codes)

    def n_paraphrases(self, lang: str) -> int:
        return len(self.text[lang])

    def validate(self, languages: tuple[str, ...] = LANGUAGES) -> list[str]:
        """List of problems, empty if valid."""
        problems = []
        if self.scale not in ("ordinal", "nominal"):
            problems.append(f"{self.qid}: unknown scale {self.scale!r}")
        if not 2 <= self.n_options <= 10:
            problems.append(f"{self.qid}: {self.n_options} options (need 2-10)")
        for lang in languages:
            if not self.text.get(lang):
                problems.append(f"{self.qid}: missing text in {lang}")
            opts = self.options.get(lang, [])
            if len(opts) != self.n_options:
                problems.append(
                    f"{self.qid}: {len(opts)} options in {lang}, expected {self.n_options}"
                )
        return problems


@dataclass
class QuestionBank:
    """Ordered list of questions."""

    questions: list[Question] = field(default_factory=list)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "QuestionBank":
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        questions = [
            Question(
                qid=item["qid"],
                theme=item["theme"],
                scale=item["scale"],
                codes=[int(c) for c in item["codes"]],
                text={k: list(v) for k, v in item["text"].items()},
                options={k: list(v) for k, v in item["options"].items()},
                sensitive=bool(item.get("sensitive", False)),
            )
            for item in raw["questions"]
        ]
        return cls(questions)

    def validate(self, languages: tuple[str, ...] = LANGUAGES) -> list[str]:
        problems = []
        seen = set()
        for q in self.questions:
            if q.qid in seen:
                problems.append(f"duplicate qid {q.qid}")
            seen.add(q.qid)
            problems.extend(q.validate(languages))
        return problems

    def subset(self, qids: list[str]) -> "QuestionBank":
        keep = set(qids)
        return QuestionBank([q for q in self.questions if q.qid in keep])

    def __iter__(self):
        return iter(self.questions)

    def __len__(self) -> int:
        return len(self.questions)

    def __getitem__(self, qid: str) -> Question:
        for q in self.questions:
            if q.qid == qid:
                return q
        raise KeyError(qid)
