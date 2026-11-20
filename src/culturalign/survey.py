"""Weighted answer distributions from the Joint EVS/WVS file."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


COUNTRY_CANDIDATES = ("cntry_AN", "cntry_an", "B_COUNTRY_ALPHA", "country_AN")
WEIGHT_CANDIDATES = ("gwght", "gweight", "W_WEIGHT", "pwght")
STUDY_CANDIDATES = ("study", "STUDY")


def _first_present(columns, candidates, what: str) -> str:
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    raise KeyError(f"no {what} column found; tried {candidates}")


@dataclass
class CountrySample:
    """Reference population."""

    country: str
    study: int | None = None


class SurveyData:
    """Joint EVS/WVS microdata."""

    def __init__(self, df: pd.DataFrame, country_col: str | None = None,
                 weight_col: str | None = None, study_col: str | None = None):
        self.df = df
        self.country_col = country_col or _first_present(df.columns, COUNTRY_CANDIDATES, "country")
        try:
            self.weight_col = weight_col or _first_present(df.columns, WEIGHT_CANDIDATES, "weight")
        except KeyError:
            self.weight_col = None
        try:
            self.study_col = study_col or _first_present(df.columns, STUDY_CANDIDATES, "study")
        except KeyError:
            self.study_col = None

    @classmethod
    def load(cls, path: str | Path, columns: list[str] | None = None, **kwargs) -> "SurveyData":
        """Read .dta, .sav, .csv or .parquet."""
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix in (".dta", ".sav"):
            import pyreadstat
            reader = pyreadstat.read_dta if suffix == ".dta" else pyreadstat.read_sav

            df, _meta = reader(str(path), usecols=columns, apply_value_formats=False, encoding="latin1")
        elif suffix == ".parquet":
            df = pd.read_parquet(path, columns=columns)
        else:
            df = pd.read_csv(path, usecols=columns)
        return cls(df, **kwargs)

    def _rows(self, sample: CountrySample) -> pd.DataFrame:
        mask = self.df[self.country_col].astype(str).str.upper() == sample.country.upper()
        if sample.study is not None and self.study_col is not None:
            mask &= self.df[self.study_col] == sample.study
        rows = self.df[mask]
        if rows.empty:
            raise ValueError(f"no respondents for {sample}")
        return rows

    def distribution(self, qid: str, sample: CountrySample, codes: list[int]) -> tuple[np.ndarray, dict]:
        """Weighted answer distribution and diagnostics."""
        rows = self._rows(sample)
        values = pd.to_numeric(rows[qid], errors="coerce")
        weights = (pd.to_numeric(rows[self.weight_col], errors="coerce").fillna(1.0)
                   if self.weight_col else pd.Series(1.0, index=rows.index))
        valid = values.isin(codes)
        counts = np.array([weights[values == c].sum() for c in codes], dtype=float)
        total = counts.sum()
        if total == 0:
            raise ValueError(f"{qid}: no valid answers for {sample}")
        info = {
            "n_valid": int(valid.sum()),
            "n_total": int(len(values)),
            "share_missing": float(1 - valid.mean()),
        }
        return counts / total, info

    def pooled_distribution(self, qid: str, codes: list[int]) -> np.ndarray:
        """Mean distribution over all countries."""
        dists = []
        for country in self.df[self.country_col].dropna().unique():
            try:
                p, _ = self.distribution(qid, CountrySample(str(country)), codes)
                dists.append(p)
            except (ValueError, KeyError):
                continue
        return np.mean(dists, axis=0)


def build_distribution_table(survey: SurveyData, bank, samples: dict[str, CountrySample]) -> pd.DataFrame:
    """Distributions per question and country."""
    records = []
    for q in bank:
        for name, sample in samples.items():
            p, info = survey.distribution(q.qid, sample, q.codes)
            records.append({"qid": q.qid, "theme": q.theme, "country": name,
                            "codes": list(q.codes), "probs": p.tolist(), **info})
    return pd.DataFrame.from_records(records)
