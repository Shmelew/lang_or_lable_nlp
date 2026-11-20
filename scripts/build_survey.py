"""Country distributions and question selection."""

import argparse

import numpy as np

from culturalign.config import DATA, ROOT, experiment_config, question_bank
from culturalign.metrics import jsd
from culturalign.survey import CountrySample, SurveyData, build_distribution_table


def main():
    cfg = experiment_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--survey", default=str(ROOT / cfg["survey"]["path"]))
    args = ap.parse_args()

    bank = question_bank(selected_only=False)
    problems = bank.validate()
    if problems:
        print("Question bank problems:\n  " + "\n  ".join(problems))

    meta_cols = ["cntry_AN", "study", "gwght"]
    cols = meta_cols + [q.qid for q in bank] if args.survey.endswith(".dta") else None
    survey = SurveyData.load(args.survey, columns=cols)
    print(f"loaded {len(survey.df):,} respondents; country={survey.country_col} "
          f"weight={survey.weight_col} study={survey.study_col}")
    missing = [q.qid for q in bank if q.qid not in survey.df.columns]
    if missing:
        raise SystemExit(f"variables not in the survey file: {missing}")

    samples = {k: CountrySample(**v) for k, v in cfg["survey"]["samples"].items()}
    table = build_distribution_table(survey, bank, samples)
    out = DATA / "processed"
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / "survey_distributions.parquet")

    ref = {(r.qid, r.country): np.asarray(r.probs) for r in table.itertuples()}
    dist = {q.qid: jsd(ref[(q.qid, "RU")], ref[(q.qid, "IT")]) for q in bank}
    cut = np.quantile(list(dist.values()), cfg["survey"]["distinctiveness_quantile"])
    keep = [q for q, d in dist.items() if d >= cut]
    (out / "selected_questions.txt").write_text("\n".join(keep) + "\n")
    (out / "distinctiveness.csv").write_text(
        "qid,jsd_ru_it\n" + "\n".join(f"{q},{d:.4f}" for q, d in sorted(dist.items(), key=lambda x: -x[1])))
    print(f"kept {len(keep)}/{len(bank)} questions (JSD(RU,IT) >= {cut:.4f})")


if __name__ == "__main__":
    main()
