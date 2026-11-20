"""Figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, MUTED, GRID = "#1f1f1e", "#6b6b68", "#e4e3df"

DIVERGING = LinearSegmentedColormap.from_list("ru_it", ["#2a78d6", "#f0efec", "#e34948"])

LANG_NAMES = {"ru": "RU prompt", "it": "IT prompt", "en": "EN prompt"}
CUE_NAMES = {"none": "no cue", "RU": "cue: Russia", "IT": "cue: Italy"}


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def heatmaps(matrices: dict[str, pd.DataFrame], vmax: float | None = None):
    """D = A_RU - A_IT heatmap per model."""
    n = len(matrices)
    vmax = vmax or max(np.nanmax(np.abs(m.values)) for m in matrices.values()) or 0.01
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n + 0.8, 3.0), squeeze=False)
    im = None
    for k, (ax, (model, mat)) in enumerate(zip(axes[0], matrices.items())):
        im = ax.imshow(mat.values, cmap=DIVERGING, vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(mat.shape[1]), [CUE_NAMES[c] for c in mat.columns], fontsize=8, rotation=20)
        ax.set_yticks(range(mat.shape[0]), [LANG_NAMES[l] for l in mat.index] if k == 0 else [], fontsize=8)
        ax.tick_params(length=0)
        ax.set_title(model, fontsize=10, color=INK)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat.values[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=8, color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
    cbar = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, pad=0.02)
    cbar.set_label("D = A_RU − A_IT  (red: closer to Russia)", fontsize=8, color=INK)
    cbar.ax.tick_params(labelsize=8)
    return fig


def forest(contrasts: pd.DataFrame, title: str = ""):
    """Contrasts with 95% CI."""
    df = contrasts.reset_index(drop=True)
    models = list(dict.fromkeys(df["model"]))
    colour = {m: CATEGORICAL[i % len(CATEGORICAL)] for i, m in enumerate(models)}
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(df) + 1.0))
    y = np.arange(len(df))[::-1]
    for yi, r in zip(y, df.itertuples()):
        ax.plot([r.ci_low, r.ci_high], [yi, yi], color=colour[r.model], linewidth=2, solid_capstyle="round")
        ax.plot(r.mean, yi, "o", color=colour[r.model], markersize=6,
                markeredgecolor="white", markeredgewidth=1.5)
    ax.axvline(0, color=MUTED, linewidth=1, linestyle="--")
    ax.set_yticks(y, [f"{r.model}: {r.contrast}" for r in df.itertuples()], fontsize=8)
    ax.set_xlabel("difference in alignment (1 − JSD), 95% bootstrap CI", fontsize=9, color=INK)
    if title:
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    _style(ax)
    return fig


def theme_bars(themes: pd.DataFrame):
    """Alignment per theme."""
    countries = list(dict.fromkeys(themes["country"]))
    fig, axes = plt.subplots(1, len(countries), figsize=(4.2 * len(countries), 3.2), sharey=True,
                             squeeze=False)
    for ax, c in zip(axes[0], countries):
        sub = themes[themes.country == c]
        models = list(dict.fromkeys(sub["model"]))
        th = sorted(sub["theme"].unique())
        w = 0.8 / len(models)
        for i, m in enumerate(models):
            s = sub[sub.model == m].set_index("theme").reindex(th)
            x = np.arange(len(th)) + i * w - 0.4 + w / 2
            ax.barh(x, s["mean"], height=w * 0.9, color=CATEGORICAL[i % len(CATEGORICAL)], label=m)
        ax.set_yticks(np.arange(len(th)), th, fontsize=8)
        ax.set_title(f"alignment with {c} ({'ru' if c == 'RU' else 'it'} prompt, no cue)",
                     fontsize=9, color=INK, loc="left")
        ax.set_xlim(0, 1)
        _style(ax)
    axes[0][-1].legend(fontsize=8, frameon=False, loc="lower right")
    return fig


def language_vs_cue(contrasts: pd.DataFrame, models: list[str]):
    """Language effect vs country-cue effect per model and country."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    kinds = [("language", "#2a78d6", "o"), ("cue", "#eb6834", "s")]
    for ax, c in zip(axes, ("RU", "IT")):
        lang_lab = f"A_{c}: {'ru' if c == 'RU' else 'it'} vs en | none"
        cue_lab = f"A_{c}: cue {c} vs none | en"
        for k, (kind, col, mk) in enumerate(kinds):
            lab = lang_lab if kind == "language" else cue_lab
            for i, m in enumerate(models):
                r = contrasts[(contrasts.model == m) & (contrasts.contrast == lab)].iloc[0]
                y = i + (0.15 if k == 0 else -0.15)
                ax.plot([r.ci_low, r.ci_high], [y, y], color=col, linewidth=2, solid_capstyle="round")
                ax.plot(r["mean"], y, mk, color=col, markersize=6, markeredgecolor="white", markeredgewidth=1.2,
                        label=("prompt in " + ("Russian" if c == "RU" else "Italian")) if (kind == "language" and i == 0)
                        else (f"cue: {'Russia' if c == 'RU' else 'Italy'}" if i == 0 else None))
        ax.axvline(0, color=MUTED, linewidth=1, linestyle="--")
        ax.set_yticks(range(len(models)), models, fontsize=9)
        ax.set_title(f"alignment with {'Russia' if c == 'RU' else 'Italy'}", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("change in 1 − JSD (95% CI)", fontsize=8, color=INK)
        _style(ax)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    axes[0].invert_yaxis()
    fig.tight_layout()
    return fig
