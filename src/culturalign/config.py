"""Paths and configuration."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def experiment_config() -> dict:
    return load_yaml(CONFIGS / "experiment.yaml")


def model_specs() -> dict:
    from .models import ModelSpec
    raw = load_yaml(CONFIGS / "models.yaml")
    return {k: ModelSpec(key=k, hf_id=v["hf_id"], revision=v.get("revision")) for k, v in raw.items()}


def question_bank(selected_only: bool = True):
    """Question bank, selected questions by default."""
    from .questions import QuestionBank
    bank = QuestionBank.from_yaml(DATA / "questions.yaml")
    sel = DATA / "processed" / "selected_questions.txt"
    if selected_only and sel.exists():
        bank = bank.subset(sel.read_text().split())
    return bank
