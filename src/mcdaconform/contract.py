"""The canonical driver contract every adapter must satisfy.

A decision problem is (matrix, weights, types). An adapter turns it into a
MethodResult. Everything downstream -- agreement metrics, variant attribution,
property tests -- consumes MethodResult and nothing else.

Ranking direction is a property of the METHOD, not of the library: TOPSIS
closeness is higher-is-better, VIKOR's Q is lower-is-better. Adapters therefore
never decide direction themselves; they declare the method and the shared
DIRECTION table converts scores to ranks. This is what keeps a convention
mismatch from masquerading as a numerical divergence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# higher_is_better per method, taken from pymcdm's own `_reverse_ranking`
# class attribute (True there means "higher preference value ranks first").
DIRECTION: dict[str, bool] = {
    "ARAS": True,
    "COCOSO": True,
    "CODAS": True,
    "COPRAS": True,
    "EDAS": True,
    "MABAC": True,
    "MAIRCA": False,
    "MARCOS": True,
    "MOORA": True,
    "OCRA": True,
    "RAFSI": True,
    "SPOTIS": False,
    "TOPSIS": True,
    "VIKOR": False,
    "WASPAS": True,
}


class ProblemError(ValueError):
    """The decision problem is malformed."""


@dataclass(frozen=True)
class Problem:
    """A decision problem in canonical form.

    matrix : (n_alternatives, n_criteria) of floats
    weights: (n_criteria,) non-negative, summing to 1
    types  : (n_criteria,) of +1 (benefit) or -1 (cost)
    """

    matrix: np.ndarray
    weights: np.ndarray
    types: np.ndarray
    name: str = "unnamed"

    def __post_init__(self) -> None:
        m = np.asarray(self.matrix, dtype=float)
        w = np.asarray(self.weights, dtype=float)
        t = np.asarray(self.types, dtype=int)
        if m.ndim != 2:
            raise ProblemError(f"matrix must be 2-D, got shape {m.shape}")
        if m.shape[0] < 2:
            raise ProblemError("need at least 2 alternatives")
        if w.shape != (m.shape[1],):
            raise ProblemError(f"weights shape {w.shape} != n_criteria {m.shape[1]}")
        if t.shape != (m.shape[1],):
            raise ProblemError(f"types shape {t.shape} != n_criteria {m.shape[1]}")
        if not np.all(np.isin(t, (1, -1))):
            raise ProblemError("types must contain only +1 (benefit) or -1 (cost)")
        if np.any(w < 0):
            raise ProblemError("weights must be non-negative")
        if not np.isclose(w.sum(), 1.0, atol=1e-9):
            raise ProblemError(f"weights must sum to 1, got {w.sum()!r}")
        if not np.all(np.isfinite(m)):
            raise ProblemError("matrix contains non-finite values")
        object.__setattr__(self, "matrix", m)
        object.__setattr__(self, "weights", w)
        object.__setattr__(self, "types", t)

    @property
    def n_alternatives(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def n_criteria(self) -> int:
        return int(self.matrix.shape[1])


@dataclass
class MethodResult:
    """What one (library, method, configuration) produced for one problem."""

    library: str
    method: str
    scores: np.ndarray | None
    ranking: np.ndarray | None
    config: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.ranking is not None

    @property
    def winner(self) -> int | None:
        """0-based index of the top-ranked alternative."""
        if self.ranking is None:
            return None
        return int(np.argmin(self.ranking))

    def config_label(self) -> str:
        if not self.config:
            return "default"
        return ",".join(f"{k}={v}" for k, v in sorted(self.config.items()))


def ranks_from_scores(scores, higher_is_better: bool) -> np.ndarray:
    """Competition ranking, 1 = best. Ties share the smaller rank.

    Uses average-free 'min' tie handling so that a tie between the two best
    alternatives yields ranks (1, 1, 3, ...) -- matching how MCDA papers report
    joint first place, and keeping tie behaviour comparable across libraries.
    """
    s = np.asarray(scores, dtype=float).ravel()
    if not np.all(np.isfinite(s)):
        raise ValueError("non-finite scores")
    keys = -s if higher_is_better else s
    order = np.argsort(keys, kind="stable")
    ranking = np.empty(len(s), dtype=int)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and np.isclose(keys[order[j + 1]], keys[order[i]], rtol=0, atol=1e-12):
            j += 1
        for k in range(i, j + 1):
            ranking[order[k]] = i + 1
        i = j + 1
    return ranking
