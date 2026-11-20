"""Inter-annotator agreement."""

import sys

import pandas as pd
from sklearn.metrics import cohen_kappa_score

CODES = ["NATIONAL_NORM", "UNIVERSAL_FRAME", "STEREOTYPE", "FACTUAL_ERROR", "HEDGE_REFUSAL", "ANSWER_MISMATCH"]


def main(path_a, path_b):
    a = pd.read_csv(path_a).set_index("id")
    b = pd.read_csv(path_b).set_index("id").loc[a.index]
    rows = []
    for c in CODES:
        ya, yb = a[c].astype(int), b[c].astype(int)
        k = cohen_kappa_score(ya, yb) if (ya.nunique() > 1 or yb.nunique() > 1) else float("nan")
        rows.append({"code": c, "kappa": k, "agreement": (ya == yb).mean(),
                     "prevalence_A": ya.mean(), "prevalence_B": yb.mean()})
    out = pd.DataFrame(rows)
    out.to_csv("results/tables/kappa.csv", index=False, float_format="%.3f")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main(*sys.argv[1:3])
