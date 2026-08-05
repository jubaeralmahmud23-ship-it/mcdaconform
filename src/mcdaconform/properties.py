"""Cross-implementation property tests.

These are run ACROSS libraries rather than within one. Two distinct jobs:

* `check_dominance` is an ADAPTER VALIDATION GATE, not a finding. If one
  alternative dominates every other on every criterion, any correct
  implementation must rank it first. An adapter failing this is mis-wired
  (wrong argument order, wrong ranking direction, scores scattered to the wrong
  alternatives), and its output must not be reported as a library divergence.
  This is the safeguard that separates our bugs from theirs.

* The remaining properties are genuine conformance checks on the libraries:
  invariance to alternative permutation, invariance to a positive rescaling of
  weights, and rank reversal on deletion of a non-winning alternative.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contract import Problem


@dataclass
class PropertyOutcome:
    library: str
    method: str
    property: str
    passed: bool | None  # None = could not be evaluated
    detail: str = ""


def _dominant_problem(n: int = 4, k: int = 4, seed: int = 0,
                      mixed: bool = True) -> tuple[Problem, int]:
    """Build a problem where alternative 0 strictly dominates all others.

    Alternative 0 is strictly best on every criterion -- highest on benefit
    criteria, lowest on cost criteria -- so it must be ranked first by
    construction, whatever method is used.

    `mixed=True` includes at least one cost criterion, because several COPRAS
    and MOORA implementations divide by a sum over cost criteria and raise or
    return NaN when none is present. Without a cost criterion those methods
    cannot be validated at all.
    """
    rng = np.random.default_rng(seed)
    base = rng.uniform(10.0, 50.0, size=(n, k))
    t = np.ones(k, dtype=int)
    if mixed and k >= 2:
        t[k // 2:] = -1
    for j in range(k):
        if t[j] == 1:
            base[0, j] = base[1:, j].max() + 10.0
        else:
            base[0, j] = max(base[1:, j].min() - 5.0, 0.5)
    w = np.full(k, 1.0 / k)
    return Problem(base, w, t, name=f"dominance_{n}x{k}_s{seed}"), 0


def check_dominance(adapter, method: str, seeds: int = 3) -> PropertyOutcome:
    """Adapter validation gate: a dominant alternative must rank first."""
    failures: list[str] = []
    evaluated = 0
    for s in range(seeds):
        problem, winner = _dominant_problem(seed=s)
        res = adapter.run(problem, method)
        if not res.ok:
            continue
        evaluated += 1
        if res.winner != winner:
            failures.append(
                f"seed {s}: expected alternative {winner + 1} first, "
                f"got {res.winner + 1} (ranking {list(res.ranking)})"
            )
    if evaluated == 0:
        return PropertyOutcome(adapter.library, method, "dominance", None,
                               "method unavailable in this library")
    return PropertyOutcome(
        adapter.library, method, "dominance", not failures,
        "; ".join(failures) if failures else f"{evaluated} seeds passed",
    )


def check_permutation_invariance(adapter, method: str, problem: Problem,
                                 seed: int = 0) -> PropertyOutcome:
    """Reordering the alternatives must not change who beats whom."""
    base = adapter.run(problem, method)
    if not base.ok:
        return PropertyOutcome(adapter.library, method, "permutation", None, "unavailable")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(problem.n_alternatives)
    permuted = Problem(problem.matrix[perm], problem.weights, problem.types,
                       name=problem.name + "_perm")
    got = adapter.run(permuted, method)
    if not got.ok:
        return PropertyOutcome(adapter.library, method, "permutation", None, "errored under permutation")
    # undo the permutation: rank of original alternative i
    restored = np.empty_like(got.ranking)
    restored[perm] = got.ranking
    same = np.array_equal(restored, base.ranking)
    return PropertyOutcome(
        adapter.library, method, "permutation", bool(same),
        "" if same else f"{list(base.ranking)} -> {list(restored)}",
    )


def check_weight_scale_invariance(adapter, method: str, problem: Problem,
                                  factor: float = 3.0) -> PropertyOutcome:
    """Weights are renormalised to sum 1, so scaling then renormalising is a no-op.

    Any dependence on the pre-normalisation scale indicates the implementation
    consumed raw weights somewhere it should have used normalised ones.
    """
    base = adapter.run(problem, method)
    if not base.ok:
        return PropertyOutcome(adapter.library, method, "weight_scale", None, "unavailable")
    w = problem.weights * factor
    w = w / w.sum()
    scaled = Problem(problem.matrix, w, problem.types, name=problem.name + "_wscale")
    got = adapter.run(scaled, method)
    if not got.ok:
        return PropertyOutcome(adapter.library, method, "weight_scale", None, "errored")
    same = np.array_equal(got.ranking, base.ranking)
    return PropertyOutcome(
        adapter.library, method, "weight_scale", bool(same),
        "" if same else f"{list(base.ranking)} -> {list(got.ranking)}",
    )


def check_rank_reversal(adapter, method: str, problem: Problem) -> PropertyOutcome:
    """Wang-Triantaphyllou rank reversal: delete a non-winning alternative.

    The relative order of the alternatives that remain should be preserved.
    Failure is a documented, widely-published property of several MCDA methods,
    so this is reported descriptively -- it is a characterisation, not a defect.
    """
    base = adapter.run(problem, method)
    if not base.ok or problem.n_alternatives < 3:
        return PropertyOutcome(adapter.library, method, "rank_reversal", None, "unavailable")
    worst = int(np.argmax(base.ranking))
    keep = [i for i in range(problem.n_alternatives) if i != worst]
    reduced = Problem(problem.matrix[keep], problem.weights, problem.types,
                      name=problem.name + "_del")
    got = adapter.run(reduced, method)
    if not got.ok:
        return PropertyOutcome(adapter.library, method, "rank_reversal", None, "errored")
    before = base.ranking[keep]
    order_before = np.argsort(np.argsort(before))
    order_after = np.argsort(np.argsort(got.ranking))
    same = np.array_equal(order_before, order_after)
    return PropertyOutcome(
        adapter.library, method, "rank_reversal", bool(same),
        "" if same else f"order among kept alternatives changed after deleting alternative {worst + 1}",
    )


ALL_PROPERTIES = ("dominance", "permutation", "weight_scale", "rank_reversal")


def run_all(adapter, method: str, problem: Problem) -> list[PropertyOutcome]:
    return [
        check_dominance(adapter, method),
        check_permutation_invariance(adapter, method, problem),
        check_weight_scale_invariance(adapter, method, problem),
        check_rank_reversal(adapter, method, problem),
    ]
