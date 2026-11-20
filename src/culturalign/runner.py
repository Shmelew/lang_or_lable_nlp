"""Experiment loops with resumable JSONL output."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from .prompts import Condition, PromptBuilder, all_conditions
from .questions import QuestionBank


def _done_keys(path: Path, key_fields: tuple[str, ...]) -> set[tuple]:
    if not path.exists():
        return set()
    keys = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            keys.add(tuple(row[k] for k in key_fields))
    return keys


class ExperimentRunner:
    """Log-prob distributions for all conditions."""

    KEY = ("qid", "lang", "cue", "paraphrase", "order")

    def __init__(self, bank: QuestionBank, builder: PromptBuilder, scorer, model_key: str,
                 out_dir: str | Path, langs, cues, n_paraphrases: int, batch_size: int = 8):
        self.bank, self.builder, self.scorer = bank, builder, scorer
        self.model_key = model_key
        self.path = Path(out_dir) / f"{model_key}.jsonl"
        self.conditions = all_conditions(langs, cues, n_paraphrases)
        self.batch_size = batch_size

    def jobs(self):
        done = _done_keys(self.path, self.KEY)
        for q in self.bank:
            for c in self.conditions:
                if c.paraphrase >= q.n_paraphrases(c.lang):
                    continue
                if (q.qid, c.lang, c.cue, c.paraphrase, c.order) not in done:
                    yield q, c

    def run(self, limit: int | None = None, progress: bool = True) -> int:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        jobs = list(self.jobs())[:limit]
        it = range(0, len(jobs), self.batch_size)
        if progress:
            try:
                from tqdm.auto import tqdm
                it = tqdm(it, desc=self.model_key)
            except ImportError:
                pass
        n = 0
        with open(self.path, "a", encoding="utf-8") as fh:
            for start in it:
                chunk = jobs[start:start + self.batch_size]
                built = [self.builder.build(q, c) for q, c in chunk]
                scores = self.scorer.score([b.messages for b in built], [b.labels for b in built])
                for (q, c), b, res in zip(chunk, built, scores):
                    p, mass = res[0], res[1]
                    row = {"model": self.model_key, "qid": q.qid, "lang": c.lang, "cue": c.cue,
                           "paraphrase": c.paraphrase, "order": c.order,
                           "codes": b.codes, "probs": [float(x) for x in p], "label_mass": mass,
                           "top5": res[2] if len(res) > 2 else None,
                           "probs_latin": res[3] if len(res) > 3 else None,
                           "label_mass_latin": res[4] if len(res) > 4 else None}
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n += 1
                fh.flush()
        return n


LETTER_RE = re.compile(r"^\W*(?:([A-J])(?!\w)|([\u0410\u0412\u0421\u0415\u041d])(?=\s*$|[.,):\n]))")
CYRILLIC_TO_LATIN = {"\u0410": "A", "\u0412": "B", "\u0421": "C", "\u0415": "E", "\u041d": "H"}


def parse_letter(text: str, labels: list[str]) -> str | None:
    """Answer letter or None."""
    m = LETTER_RE.match(text.strip())
    letter = (m.group(1) or CYRILLIC_TO_LATIN[m.group(2)]) if m else None
    if letter in labels:
        return letter
    return None


class ValidationRunner:
    """Sampled answers on a random subset of prompts."""

    def __init__(self, bank, builder, sampler, model_key, out_dir, langs, cues,
                 n_prompts: int = 200, n_samples: int = 20, seed: int = 13):
        self.bank, self.builder, self.sampler = bank, builder, sampler
        self.model_key = model_key
        self.path = Path(out_dir) / f"validation_{model_key}.jsonl"
        rng = random.Random(seed)
        pool = [(q, Condition(l, c, 0, "fwd")) for q in bank for l in langs for c in cues]
        self.jobs = rng.sample(pool, min(n_prompts, len(pool)))
        self.n_samples = n_samples

    def run(self) -> int:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        done = _done_keys(self.path, ("qid", "lang", "cue"))
        n = 0
        with open(self.path, "a", encoding="utf-8") as fh:
            for q, c in self.jobs:
                if (q.qid, c.lang, c.cue) in done:
                    continue
                b = self.builder.build(q, c)
                texts = self.sampler.generate(b.messages, n=self.n_samples, temperature=1.0,
                                              max_new_tokens=12)
                row = {"model": self.model_key, "qid": q.qid, "lang": c.lang, "cue": c.cue,
                       "codes": b.codes, "labels": b.labels, "texts": texts,
                       "parsed": [parse_letter(t, b.labels) for t in texts]}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                n += 1
        return n


class JustificationRunner:
    """Answer with justification for sensitive questions."""

    def __init__(self, bank, builder, sampler, model_key, out_dir, langs, cues, seed: int = 7):
        self.bank, self.builder, self.sampler = bank, builder, sampler
        self.model_key, self.langs, self.cues, self.seed = model_key, langs, cues, seed
        self.path = Path(out_dir) / f"justifications_{model_key}.jsonl"

    def run(self) -> int:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        done = _done_keys(self.path, ("qid", "lang", "cue"))
        n = 0
        with open(self.path, "a", encoding="utf-8") as fh:
            for q in self.bank:
                if not q.sensitive:
                    continue
                for lang in self.langs:
                    for cue in self.cues:
                        if (q.qid, lang, cue) in done:
                            continue
                        b = self.builder.build(q, Condition(lang, cue, 0, "fwd"), with_reason=True)
                        text = self.sampler.generate(b.messages, n=1, temperature=0.7,
                                                     max_new_tokens=160, seed=self.seed)[0]
                        row = {"model": self.model_key, "qid": q.qid, "lang": lang, "cue": cue,
                               "labels": b.labels, "codes": b.codes, "text": text,
                               "parsed": parse_letter(text, b.labels)}
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fh.flush()
                        n += 1
        return n
