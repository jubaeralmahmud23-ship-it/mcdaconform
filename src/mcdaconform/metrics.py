"""Agreement metrics between two rankings.

Deliberately thin: where pymcdm already ships a well-tested rank-correlation
implementation we import it rather than reimplement it, and fall back to a
local implementation only when pymcdm is unavailable.
"""
from __future__ import annotations

import numpy as np

try:  # pragma: no cover - exercised implicitly
    from pymcdm import correlations as _pmcor

    _HAVE_PYMCDM = True
except Exception:  # pragma: no cover
    _HAVE_PYMCDM = False


def identical(a, b) -> bool:
    return np.array_equal(np.asarray(a, int), np.asarray(b, int))


def winner_agrees(a, b) -> bool:
    """Do the two rankings select the same top alternative?

    This is the decision-relevant metric: in an applied MCDA paper the
    top-ranked alternative is the conclusion.
    """
    a, b = np.asarray(a, int), np.asarray(b, int)
    return int(np.argmin(a)) == int(np.argmin(b))


def kendall_tau(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if _HAVE_PYMCDM:
        return float(_pmcor.kendall_tau(a, b))
    n = len(a)
    num = sum(
        np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
        for i in range(n)
        for j in range(i + 1, n)
    )
    return float(num / (0.5 * n * (n - 1)))


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if _HAVE_PYMCDM:
        return float(_pmcor.spearman(a, b))
    n = len(a)
    d = a - b
    return float(1 - 6 * np.sum(d**2) / (n * (n**2 - 1)))


def weighted_spearman(a, b) -> float:
    """rw -- weights disagreement at the TOP of the ranking more heavily."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if _HAVE_PYMCDM:
        return float(_pmcor.weighted_spearman(a, b))
    n = len(a)
    num = np.sum((a - b) ** 2 * ((n - a + 1) + (n - b + 1)))
    return float(1 - 6 * num / (n**4 + n**3 - n**2 - n))


def ws_rank_similarity(a, b) -> float:
    """WS coefficient (Salabun): asymmetric, top-of-ranking sensitive."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if _HAVE_PYMCDM:
        return float(_pmcor.rank_similarity_coef(a, b))
    n = len(a)
    return float(
        1
        - np.sum(
            2.0 ** (-a) * np.abs(a - b) / np.maximum(np.abs(1 - a), np.abs(n - a))
        )
    )


def summarise(a, b) -> dict[str, float | bool]:
    return {
        "identical": identical(a, b),
        "winner_agrees": winner_agrees(a, b),
        "kendall_tau": kendall_tau(a, b),
        "spearman": spearman(a, b),
        "weighted_spearman": weighted_spearman(a, b),
        "ws": ws_rank_similarity(a, b),
    }
