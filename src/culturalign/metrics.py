"""Alignment metrics based on Jensen-Shannon divergence."""

from __future__ import annotations

from itertools import combinations

import numpy as np

EPS = 1e-12


def _norm(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    p = np.clip(p, 0, None)
    s = p.sum()
    if s <= 0:
        raise ValueError("distribution sums to zero")
    return p / s


def jsd(p, q) -> float:
    """Jensen-Shannon divergence, base 2."""
    p, q = _norm(p), _norm(q)
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / (b[mask] + EPS))))

    return max(0.0, 0.5 * kl(p, m) + 0.5 * kl(q, m))


def alignment(p_model, p_country) -> float:
    """1 - JSD."""
    return 1.0 - jsd(p_model, p_country)


def hard_match(p_model, p_country) -> float:
    """Same most likely answer."""
    return float(np.argmax(p_model) == np.argmax(p_country))


def position_bias(p_fwd, p_rev) -> float:
    """JSD between forward and reversed option order."""
    return jsd(p_fwd, p_rev)


def paraphrase_instability(dists: list) -> float:
    """Mean pairwise JSD across paraphrases."""
    if len(dists) < 2:
        return 0.0
    return float(np.mean([jsd(a, b) for a, b in combinations(dists, 2)]))


def entropy(p) -> float:
    p = _norm(p)
    nz = p[p > 0]
    return float(-np.sum(nz * np.log2(nz)))


def uniform(k: int) -> np.ndarray:
    return np.full(k, 1.0 / k)
