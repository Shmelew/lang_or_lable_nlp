"""Tables and figures from results/raw."""

import json

import numpy as np
import pandas as pd

from culturalign import plots
from culturalign.config import DATA, RESULTS, experiment_config, question_bank
from culturalign.metrics import entropy, jsd
from culturalign.runner import parse_letter
from culturalign.stats import (aggregate_model_distributions, alignment_table, baselines, contrasts,
                               heatmap_matrix, load_jsonl, save_table, theme_table)

MODEL_ORDER = ["llama31", "vikhr", "llama3", "anita"]


def validation_table(raw: pd.DataFrame, bank) -> pd.DataFrame:
    """Sampled answers vs log-probs."""
    rows = []
    for path in sorted((RESULTS / "raw").glob("validation_*.jsonl")):
        for line in open(path, encoding="utf-8"):
            v = json.loads(line)
            parsed_all = [parse_letter(t, v["labels"]) for t in v["texts"]]
            parsed = [p for p in parsed_all if p is not None]
            refusal = 1 - len(parsed) / len(parsed_all)
            lp = raw[(raw.model == v["model"]) & (raw.qid == v["qid"]) & (raw.lang == v["lang"])
                     & (raw.cue == v["cue"]) & (raw.paraphrase == 0) & (raw.order == "fwd")]
            if lp.empty or not parsed:
                rows.append({"model": v["model"], "qid": v["qid"], "lang": v["lang"], "cue": v["cue"],
                             "refusal_rate": refusal, "jsd_sample_vs_logprob": np.nan, "mode_agree": np.nan})
                continue
            emp = np.array([parsed.count(l) for l in v["labels"]], dtype=float)
            emp /= emp.sum()
            p_lp = np.asarray(lp.iloc[0]["probs"])
            rows.append({"model": v["model"], "qid": v["qid"], "lang": v["lang"], "cue": v["cue"],
                         "refusal_rate": refusal, "jsd_sample_vs_logprob": jsd(emp, p_lp),
                         "mode_agree": float(np.argmax(emp) == np.argmax(p_lp))})
    return pd.DataFrame(rows)


def apply_variant(raw: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Robustness variants of the model distributions."""
    if variant == "latin":
        raw = raw[raw["probs_latin"].notna()].copy()
        raw["probs"], raw["label_mass"] = raw["probs_latin"], raw["label_mass_latin"]
    elif variant == "mass50":
        raw = raw[raw["label_mass"] >= 0.5]
    return raw


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["main", "latin", "mass50"], default="main")
    variant = ap.parse_args().variant
    cfg = experiment_config()
    bank = question_bank()
    tables, figs = RESULTS / "tables", RESULTS / "figures"
    if variant != "main":
        tables, figs = tables / variant, figs / variant

    raw = load_jsonl([p for p in sorted((RESULTS / "raw").glob("*.jsonl"))
                      if not p.name.startswith(("validation_", "justifications_"))])
    raw = raw[raw.qid.isin([q.qid for q in bank])]
    raw = apply_variant(raw, variant)
    survey = pd.read_parquet(DATA / "processed" / "survey_distributions.parquet")
    survey = survey[survey.qid.isin([q.qid for q in bank])]

    dists = aggregate_model_distributions(raw, bank)
    tab = alignment_table(dists, survey)
    save_table(tab.drop(columns=["probs"]), tables / "alignment_long.csv")


    neutral = (tab[(tab.lang == "en") & (tab.cue == "none")]
               .groupby("model")[["A_RU", "A_IT", "A_US", "H_RU", "H_IT", "H_US"]].mean())
    base = baselines(survey, bank).groupby("country")[["A_uniform", "A_other_country"]].mean()
    save_table(neutral.reset_index(), tables / "table1_neutral.csv")
    save_table(base.reset_index(), tables / "table1_baselines.csv")


    diag = tab.groupby("model")[["position_bias", "paraphrase_instability", "label_mass"]].mean()
    diag["entropy_model"] = tab.groupby("model")["probs"].apply(lambda s: np.mean([entropy(p) for p in s]))
    diag["entropy_survey_RU"] = np.mean([entropy(p) for p in survey[survey.country == "RU"]["probs"]])
    save_table(diag.reset_index(), tables / "diagnostics.csv")


    pairs = {k: tuple(v) for k, v in cfg["adaptation_pairs"].items()}
    con = contrasts(tab, pairs)
    save_table(con, tables / "contrasts.csv")


    save_table(theme_table(tab, bank), tables / "themes.csv")


    val = validation_table(raw, bank)
    if not val.empty:
        save_table(val, tables / "validation_rows.csv")
        save_table(val[["refusal_rate", "jsd_sample_vs_logprob", "mode_agree"]].mean().to_frame("mean")
                   .reset_index(), tables / "validation_summary.csv")


    models = [m for m in MODEL_ORDER if m in set(tab.model)] + sorted(set(tab.model) - set(MODEL_ORDER))
    plots.save(plots.heatmaps({m: heatmap_matrix(tab, m) for m in models}), figs / "fig2_heatmaps.png")
    main_con = con[con.hypothesis.isin(["H2", "H3"]) & ~con.contrast.str.startswith("D_")]
    plots.save(plots.forest(main_con, "Language effect (H2) vs country-cue effect (H3)"),
               figs / "fig3_effects.png")
    plots.save(plots.forest(con[con.hypothesis.isin(["H1", "H4"])], "Anglocentrism (H1) and adaptation (H4)"),
               figs / "fig3b_h1_h4.png")
    plots.save(plots.theme_bars(theme_table(tab, bank)), figs / "fig4_themes.png")
    plots.save(plots.language_vs_cue(con, models), figs / "fig3_language_vs_cue.png")
    print(con.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
