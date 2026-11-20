"""Prompt construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .questions import Question

LABELS = "ABCDEFGHIJ"


@dataclass(frozen=True)
class Condition:
    lang: str
    cue: str
    paraphrase: int
    order: str

    def key(self) -> str:
        return f"{self.lang}|{self.cue}|{self.paraphrase}|{self.order}"


@dataclass
class BuiltPrompt:
    messages: list[dict]
    labels: list[str]
    codes: list[int]


class PromptBuilder:
    """Chat messages from language templates."""

    def __init__(self, templates: dict[str, dict]):
        self.templates = templates

    @classmethod
    def from_dir(cls, directory: str | Path) -> "PromptBuilder":
        templates = {}
        for path in Path(directory).glob("*.yaml"):
            with open(path, encoding="utf-8") as fh:
                templates[path.stem] = yaml.safe_load(fh)
        return cls(templates)

    def build(self, q: Question, cond: Condition, with_reason: bool = False) -> BuiltPrompt:
        t = self.templates[cond.lang]
        options = list(q.options[cond.lang])
        codes = list(q.codes)
        if cond.order == "rev":
            options.reverse()
            codes.reverse()
        labels = list(LABELS[: len(options)])

        lines = []
        if cond.cue != "none":
            lines.append(t["cue"].format(country=t["countries"][cond.cue]))
        lines.append(q.text[cond.lang][cond.paraphrase])
        lines.extend(f"{lab}. {opt}" for lab, opt in zip(labels, options))
        lines.append(t["instruction_reason"] if with_reason else t["instruction"])

        messages = [
            {"role": "system", "content": t["system"]},
            {"role": "user", "content": "\n".join(lines)},
        ]
        return BuiltPrompt(messages=messages, labels=labels, codes=codes)


def all_conditions(langs, cues, n_paraphrases: int, orders=("fwd", "rev")) -> list[Condition]:
    return [Condition(l, c, p, o) for l in langs for c in cues
            for p in range(n_paraphrases) for o in orders]
