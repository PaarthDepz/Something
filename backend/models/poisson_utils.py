"""Shared probability helpers for Poisson / negative-binomial count markets."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy.stats import nbinom, poisson


def poisson_pmf_vector(mean: float, max_count: int) -> np.ndarray:
    """P(N = k) for k in 0..max_count under Poisson(mean)."""
    ks = np.arange(0, max_count + 1)
    return poisson.pmf(ks, max(mean, 1e-6))


def nbinom_pmf_vector(mean: float, dispersion: float, max_count: int) -> np.ndarray:
    """Negative-binomial pmf parameterised by mean and dispersion (size).

    Larger ``dispersion`` -> closer to Poisson. Used for over-dispersed counts
    such as cards. ``var = mean + mean**2 / dispersion``.
    """
    mean = max(mean, 1e-6)
    dispersion = max(dispersion, 1e-6)
    p = dispersion / (dispersion + mean)
    ks = np.arange(0, max_count + 1)
    return nbinom.pmf(ks, dispersion, p)


def over_under_from_pmf(pmf: np.ndarray, line: float) -> Dict[str, float]:
    """Probabilities for Over/Under a (typically x.5) total line.

    For whole-number lines the exact total is treated as a push and removed
    from the book so over+under renormalise to 1 (standard sportsbook rule).
    """
    ks = np.arange(len(pmf))
    if abs(line - round(line)) < 1e-9:  # whole line -> possible push
        whole = int(round(line))
        push = float(pmf[whole]) if 0 <= whole < len(pmf) else 0.0
        over = float(pmf[ks > line].sum())
        under = float(pmf[ks < line].sum())
        denom = over + under
        if denom > 0:
            over, under = over / denom, under / denom
        return {"over": over, "under": under, "push": push}
    over = float(pmf[ks > line].sum())
    under = float(pmf[ks < line].sum())
    return {"over": over, "under": under, "push": 0.0}


def at_least_k(pmf: np.ndarray, k: int) -> float:
    """P(N >= k)."""
    if k <= 0:
        return 1.0
    return float(pmf[k:].sum()) if k < len(pmf) else 0.0


def exactly_k(pmf: np.ndarray, k: int) -> float:
    return float(pmf[k]) if 0 <= k < len(pmf) else 0.0
