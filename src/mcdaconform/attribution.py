"""Variant attribution: explain a divergence, or refuse to.

A bag of pairwise disagreements is not a result. The question a user actually
has is *why* two libraries disagree, and whether the disagreement is a
legitimate modelling choice or a bug. This module answers that mechanically.

Given a divergence between library A and library B on method M, we search the
DOCUMENTED configuration space of A (its published normalisation functions, its
method parameters) for a configuration that reproduces B's ranking. The outcome
is one of:

    DEFECT              A violates a property every correct implementation must
                        satisfy (currently: dominance). Not a matter of taste.
    SEMANTIC_LIMITATION A cannot express the problem -- e.g. it silently ignores
                        the supplied weights. Comparing numbers is meaningless.
    EXPLAINED_VARIANT   Some documented configuration of A reproduces B, so the
                        divergence is a default-setting difference, not an error.
    UNEXPLAINED         No documented configuration reproduces B. This is the
                        set that warrants an upstream bug report.

The distinction matters practically: EXPLAINED_VARIANT findings are addressed by
documentation and by reporting your configuration; UNEXPLAINED and DEFECT
findings are addressed by patching code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .contract import Problem
from .metrics import identical, winner_agrees

DEFECT = "DEFECT"
SEMANTIC_LIMITATION = "SEMANTIC_LIMITATION"
REPORTING_CONVENTION = "REPORTING_CONVENTION"
EXPLAINED_VARIANT = "EXPLAINED_VARIANT"
UNEXPLAINED = "UNEXPLAINED"
AGREE = "AGREE"


def scores_equivalent(a, b, atol: float = 1e-9) -> bool:
    """Do two score vectors carry the same preference information?

    Compared after an affine rescale to [0, 1], so a library reporting a utility
    on 0-100 is recognised as equivalent to one reporting 0-1. If the scores are
    equivalent but the rankings differ, the two libraries computed the same
    thing and disagree only about how to turn it into a ranking.
    """
    if a is None or b is None:
        return False
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.shape != b.shape or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return False

    def unit(x):
        rng = x.max() - x.min()
        return np.zeros_like(x) if rng < 1e-15 else (x - x.min()) / rng

    return bool(np.allclose(unit(a), unit(b), atol=atol))


@dataclass
class Attribution:
    method: str
    library_a: str
    library_b: str
    verdict: str
    explanation: str = ""
    matching_config: dict[str, Any] | None = None
    ranking_a: list[int] = field(default_factory=list)
    ranking_b: list[int] = field(default_factory=list)
    winner_differs: bool = False


#: documented configuration axes searched when explaining a divergence
PYMCDM_NORMALIZATIONS = (
    "minmax_normalization",
    "vector_normalization",
    "sum_normalization",
    "max_normalization",
    "linear_normalization",
    "logarithmic_normalization",
    "enhanced_accuracy_normalization",
    "zavadskas_turskis_normalization",
)

SKC_PIPELINES = (
    {"skc_invert": False, "skc_scaling": "sum"},
    {"skc_invert": False, "skc_scaling": "vector"},
    {"skc_invert": False, "skc_scaling": None},
    {"skc_invert": True, "skc_scaling": "sum"},
    {"skc_invert": True, "skc_scaling": "vector"},
    {"skc_invert": True, "skc_scaling": "minmax"},
)

V_VALUES = (0.0, 0.25, 0.5, 0.75, 1.0)


def _candidate_configs(adapter, method: str) -> list[dict[str, Any]]:
    """Documented configurations of `adapter` worth trying for `method`."""
    lib = adapter.library
    out: list[dict[str, Any]] = [{}]
    if lib == "pymcdm":
        out += [{"normalization": n} for n in PYMCDM_NORMALIZATIONS]
        if method == "VIKOR":
            out += [{"v": v} for v in V_VALUES]
    elif lib == "scikit-criteria":
        out += [dict(p) for p in SKC_PIPELINES]
        if method == "VIKOR":
            out += [{"v": v} for v in V_VALUES]
    elif lib == "pyDecision":
        if method == "VIKOR":
            out += [{"v": v} for v in V_VALUES]
        if method == "WASPAS":
            out += [{"lambda_value": x} for x in (0.0, 0.25, 0.5, 0.75, 1.0)]
        if method == "COCOSO":
            out += [{"L": x} for x in (0.25, 0.5, 0.75)]
    return out


def attribute(adapter_a, adapter_b, method: str, problem: Problem,
              dominance_a: bool | None = None) -> Attribution:
    """Explain (or refuse to explain) the divergence between two libraries."""
    ra = adapter_a.run(problem, method)
    rb = adapter_b.run(problem, method)
    base = Attribution(
        method=method,
        library_a=adapter_a.library,
        library_b=adapter_b.library,
        verdict=UNEXPLAINED,
        ranking_a=[int(x) for x in ra.ranking] if ra.ok else [],
        ranking_b=[int(x) for x in rb.ranking] if rb.ok else [],
    )
    if not (ra.ok and rb.ok):
        base.verdict = SEMANTIC_LIMITATION
        base.explanation = f"unavailable: a={ra.error or 'ok'} b={rb.error or 'ok'}"
        return base

    base.winner_differs = not winner_agrees(ra.ranking, rb.ranking)

    if identical(ra.ranking, rb.ranking):
        base.verdict = AGREE
        return base

    # a library that cannot honour the weights is not comparable on weighted problems
    for res, lib in ((ra, adapter_a.library), (rb, adapter_b.library)):
        if res.config.get("weights_ignored"):
            base.verdict = SEMANTIC_LIMITATION
            base.explanation = (
                f"{lib} does not accept user weights for {method}; "
                "its result cannot be compared numerically on a weighted problem"
            )
            return base

    if dominance_a is False:
        base.verdict = DEFECT
        base.explanation = (
            f"{adapter_a.library} violates the dominance property for {method}: "
            "a strictly dominant alternative is not ranked first"
        )
        return base

    # identical underlying scores but different rankings: the libraries agree on
    # the computation and differ only in how they convert scores to a ranking
    # (e.g. scikit-criteria applies VIKOR's compromise-set adjustment, assigning
    # joint ranks, where pymcdm and pyDecision report the raw Q ordering).
    if scores_equivalent(ra.scores, rb.scores):
        base.verdict = REPORTING_CONVENTION
        base.explanation = (
            f"{adapter_a.library} and {adapter_b.library} produce numerically "
            f"equivalent {method} scores but different rankings; the difference is "
            "in the score-to-ranking convention (tie policy or compromise-set "
            "adjustment), not in the computation"
        )
        return base

    # search the documented configuration space of A for a match to B
    for cfg in _candidate_configs(adapter_a, method):
        if not cfg:
            continue
        trial = adapter_a.run(problem, method, **cfg)
        if trial.ok and identical(trial.ranking, rb.ranking):
            base.verdict = EXPLAINED_VARIANT
            base.matching_config = cfg
            base.explanation = (
                f"{adapter_a.library} reproduces {adapter_b.library} under "
                f"{', '.join(f'{k}={v}' for k, v in cfg.items())}; "
                "the divergence is a default-setting difference"
            )
            return base

    # and B's space for a match to A, so attribution is symmetric
    for cfg in _candidate_configs(adapter_b, method):
        if not cfg:
            continue
        trial = adapter_b.run(problem, method, **cfg)
        if trial.ok and identical(trial.ranking, ra.ranking):
            base.verdict = EXPLAINED_VARIANT
            base.matching_config = cfg
            base.explanation = (
                f"{adapter_b.library} reproduces {adapter_a.library} under "
                f"{', '.join(f'{k}={v}' for k, v in cfg.items())}; "
                "the divergence is a default-setting difference"
            )
            return base

    base.explanation = (
        "no documented configuration of either library reproduces the other; "
        "candidate defect warranting an upstream report"
    )
    return base
