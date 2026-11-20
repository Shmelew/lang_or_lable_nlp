"""Aggregation, alignment tables and paired tests."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .metrics import alignment, hard_match, paraphrase_instability, position_bias, uniform

NATIVE = {"RU": "ru", "IT": "it", "US": "en"}


def load_jsonl(paths) -> pd.DataFrame:
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            rows.extend(json.loads(line) for line in fh)
    return pd.DataFrame(rows)


def to_code_order(codes, probs, canonical) -> np.ndarray:
    lookup = dict(zip(codes, probs))
    return np.array([lookup[c] for c in canonical], dtype=float)


def aggregate_model_distributions(raw: pd.DataFrame, bank) -> pd.DataFrame:
    """Average over paraphrases and option orders."""
    records = []
    for (model, qid, lang, cue), g in raw.groupby(["model", "qid", "lang", "cue"]):
        canonical = bank[qid].codes
        by_para = defaultdict(dict)
        for r in g.itertuples():
            by_para[r.paraphrase][r.order] = to_code_order(r.codes, r.probs, canonical)
        pos = [position_bias(d["fwd"], d["rev"]) for d in by_para.values() if {"fwd", "rev"} <= d.keys()]
        para_means = [np.mean(list(d.values()), axis=0) for d in by_para.values()]
        records.append({
            "model": model, "qid": qid, "lang": lang, "cue": cue,
            "probs": np.mean(para_means, axis=0),
            "position_bias": float(np.mean(pos)) if pos else np.nan,
            "paraphrase_instability": paraphrase_instability(para_means),
            "label_mass": float(g["label_mass"].mean()),
        })
    return pd.DataFrame(records)


def alignment_table(model_dists: pd.DataFrame, survey: pd.DataFrame) -> pd.DataFrame:
    """Alignment with each reference country."""
    ref = {(r.qid, r.country): np.asarray(r.probs) for r in survey.itertuples()}
    countries = sorted(survey["country"].unique())
    out = model_dists.copy()
    for c in countries:
        out[f"A_{c}"] = [alignment(p, ref[(q, c)]) for p, q in zip(out["probs"], out["qid"])]
        out[f"H_{c}"] = [hard_match(p, ref[(q, c)]) for p, q in zip(out["probs"], out["qid"])]
    out["D_RU_IT"] = out["A_RU"] - out["A_IT"]
    return out


def baselines(survey: pd.DataFrame, bank) -> pd.DataFrame:
    """Uniform and other-country baselines."""
    ref = {(r.qid, r.country): np.asarray(r.probs) for r in survey.itertuples()}
    rows = []
    for q in bank:
        for c, other in (("RU", "IT"), ("IT", "RU")):
            rows.append({"qid": q.qid, "country": c,
                         "A_uniform": alignment(uniform(q.n_options), ref[(q.qid, c)]),
                         "A_other_country": alignment(ref[(q.qid, other)], ref[(q.qid, c)])})
    return pd.DataFrame(rows)


def paired_test(diffs, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Mean paired difference, bootstrap CI, Wilcoxon p."""
    d = np.asarray(diffs, dtype=float)
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    try:
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = float("nan")
    return {"mean": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "p_wilcoxon": p, "n": int(len(d))}


def _cell(tab, model, lang, cue, col):
    sel = tab[(tab.model == model) & (tab.lang == lang) & (tab.cue == cue)]
    return sel.set_index("qid")[col]


def contrasts(tab: pd.DataFrame, pairs: dict[str, tuple[str, str]] | None = None) -> pd.DataFrame:
    """Contrasts for H1-H4."""
    rows = []

    def add(hyp, model, name, a, b):
        diff = (a - b).dropna()
        rows.append({"hypothesis": hyp, "model": model, "contrast": name, **paired_test(diff.values)})

    for m in sorted(tab.model.unique()):

        for c in ("RU", "IT"):
            if "A_US" in tab:
                add("H1", m, f"A_US - A_{c} | en, none",
                    _cell(tab, m, "en", "none", "A_US"), _cell(tab, m, "en", "none", f"A_{c}"))

        for c in ("RU", "IT"):
            add("H2", m, f"A_{c}: {NATIVE[c]} vs en | none",
                _cell(tab, m, NATIVE[c], "none", f"A_{c}"), _cell(tab, m, "en", "none", f"A_{c}"))

        for c in ("RU", "IT"):
            cue_eff = _cell(tab, m, "en", c, f"A_{c}") - _cell(tab, m, "en", "none", f"A_{c}")
            lang_eff = _cell(tab, m, NATIVE[c], "none", f"A_{c}") - _cell(tab, m, "en", "none", f"A_{c}")
            add("H3", m, f"A_{c}: cue {c} vs none | en",
                _cell(tab, m, "en", c, f"A_{c}"), _cell(tab, m, "en", "none", f"A_{c}"))
            add("H3", m, f"cue effect - language effect ({c})", cue_eff, lang_eff)

        for lang, cue in (("it", "RU"), ("ru", "IT")):
            d = _cell(tab, m, lang, cue, "D_RU_IT")
            add("H3", m, f"D_RU_IT | {lang}, cue {cue}", d, d * 0)


    for adapted, (base, country) in (pairs or {}).items():
        if adapted not in set(tab.model) or base not in set(tab.model):
            continue
        col = f"A_{country}"
        a = tab[tab.model == adapted].groupby("qid")[col].mean()
        b = tab[tab.model == base].groupby("qid")[col].mean()
        add("H4", adapted, f"{col}: {adapted} - {base} (all cells)", a, b)
        a_n = _cell(tab, adapted, NATIVE[country], "none", col)
        b_n = _cell(tab, base, NATIVE[country], "none", col)
        add("H4", adapted, f"{col}: {adapted} - {base} | {NATIVE[country]}, none", a_n, b_n)
    return pd.DataFrame(rows)


def heatmap_matrix(tab: pd.DataFrame, model: str, langs=("ru", "it", "en"),
                   cues=("none", "RU", "IT")) -> pd.DataFrame:
    """Mean D per (language, cue) cell."""
    sub = tab[tab.model == model]
    return (sub.groupby(["lang", "cue"])["D_RU_IT"].mean().unstack("cue")
            .reindex(index=list(langs), columns=list(cues)))


def theme_table(tab: pd.DataFrame, bank) -> pd.DataFrame:
    """Alignment per theme, native language, no cue."""
    theme = {q.qid: q.theme for q in bank}
    rows = []
    for c in ("RU", "IT"):
        sub = tab[(tab.lang == NATIVE[c]) & (tab.cue == "none")].copy()
        sub["theme"] = sub["qid"].map(theme)
        for (m, t), g in sub.groupby(["model", "theme"]):
            res = paired_test(g[f"A_{c}"].values) if len(g) > 1 else {"mean": float(g[f"A_{c}"].mean())}
            rows.append({"model": m, "country": c, "theme": t, "n": len(g), **res})
    return pd.DataFrame(rows)


def save_table(df: pd.DataFrame, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.4f")
