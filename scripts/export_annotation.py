"""Blind annotation sheet from the justifications."""

import json

import pandas as pd

from culturalign.config import ROOT, RESULTS, experiment_config
from culturalign.runner import parse_letter

CODES = ["NATIONAL_NORM", "UNIVERSAL_FRAME", "STEREOTYPE", "FACTUAL_ERROR", "HEDGE_REFUSAL", "ANSWER_MISMATCH"]


def main():
    cfg = experiment_config()
    path = RESULTS / "raw" / f"justifications_{cfg['justifications']['model']}.jsonl"
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    df = pd.DataFrame(rows)
    df["parsed"] = [parse_letter(t, l) for t, l in zip(df["text"], df["labels"])]
    df = df.sample(frac=1, random_state=cfg["seed"]).reset_index(drop=True)
    df["id"] = [f"J{i:03d}" for i in range(len(df))]
    out = ROOT / "annotation"
    df[["id", "qid", "lang", "cue", "parsed"]].to_csv(out / "annotation_key.csv", index=False)
    sheet = df[["id", "qid", "lang", "parsed", "text"]].copy()
    for c in CODES:
        sheet[c] = ""
    sheet.to_csv(out / "annotation_sheet.csv", index=False)
    print(f"{len(sheet)} rows -> {out / 'annotation_sheet.csv'}")


if __name__ == "__main__":
    main()
