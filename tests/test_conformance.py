"""Tests for the harness itself.

The harness makes claims about other people's software, so its own correctness
has to be established first. These tests cover the contract, the ranking
direction handling, the score-equivalence rule, and the two headline findings.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mcdaconform.attribution import scores_equivalent  # noqa: E402
from mcdaconform.contract import (  # noqa: E402
    DIRECTION,
    Problem,
    ProblemError,
    ranks_from_scores,
)
from mcdaconform.corpus import synthetic_cases, textbook_cases  # noqa: E402
from mcdaconform.metrics import kendall_tau, winner_agrees  # noqa: E402
from mcdaconform.properties import _dominant_problem, check_dominance  # noqa: E402

CANON = Problem(
    np.array([[250.0, 16, 12, 5], [200, 16, 8, 3], [300, 32, 16, 4], [275, 32, 8, 2]]),
    np.array([0.25, 0.25, 0.25, 0.25]),
    np.array([1, -1, 1, 1]),
    name="canonical",
)


# --------------------------------------------------------------- contract --
def test_problem_rejects_unnormalised_weights():
    with pytest.raises(ProblemError):
        Problem(np.ones((3, 2)), np.array([1.0, 1.0]), np.array([1, -1]))


def test_problem_rejects_bad_types():
    with pytest.raises(ProblemError):
        Problem(np.ones((3, 2)), np.array([0.5, 0.5]), np.array([1, 0]))


def test_problem_rejects_nonfinite():
    m = np.ones((3, 2))
    m[0, 0] = np.nan
    with pytest.raises(ProblemError):
        Problem(m, np.array([0.5, 0.5]), np.array([1, -1]))


# ---------------------------------------------------------- rank direction --
def test_ranks_higher_is_better():
    assert list(ranks_from_scores([0.1, 0.9, 0.5], True)) == [3, 1, 2]


def test_ranks_lower_is_better():
    assert list(ranks_from_scores([0.1, 0.9, 0.5], False)) == [1, 3, 2]


def test_ties_share_the_smaller_rank():
    assert list(ranks_from_scores([0.9, 0.9, 0.1], True)) == [1, 1, 3]


def test_vikor_is_lower_is_better():
    """Direction is a property of the method. VIKOR's Q must invert."""
    assert DIRECTION["VIKOR"] is False
    assert DIRECTION["TOPSIS"] is True


# ----------------------------------------------------------------- metrics --
def test_kendall_tau_identical_is_one():
    assert kendall_tau([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)


def test_winner_agrees():
    assert winner_agrees([1, 2, 3], [1, 3, 2])
    assert not winner_agrees([1, 2, 3], [2, 1, 3])


# ------------------------------------------------------ score equivalence --
def test_scores_equivalent_under_affine_rescale():
    a = np.array([0.1, 0.5, 0.9])
    assert scores_equivalent(a, a * 100.0)
    assert scores_equivalent(a, a + 7.0)


def test_scores_not_equivalent_when_order_changes():
    assert not scores_equivalent([0.1, 0.5, 0.9], [0.9, 0.5, 0.1])


# --------------------------------------------------------------- generators --
def test_dominant_problem_really_dominates():
    p, winner = _dominant_problem(seed=3)
    for j in range(p.n_criteria):
        col = p.matrix[:, j]
        if p.types[j] == 1:
            assert col[winner] > np.max(np.delete(col, winner))
        else:
            assert col[winner] < np.min(np.delete(col, winner))


def test_synthetic_cases_are_reproducible():
    a = synthetic_cases(20, seed=123)
    b = synthetic_cases(20, seed=123)
    for x, y in zip(a, b):
        assert np.allclose(x.problem.matrix, y.problem.matrix)


def test_synthetic_cases_always_have_a_cost_criterion():
    for c in synthetic_cases(100, seed=5):
        assert np.any(c.problem.types == -1)
        assert np.any(c.problem.types == 1)


def test_textbook_cases_are_marked_unverified():
    """We must never present an unverified case as ground truth."""
    for c in textbook_cases():
        assert c.oracle is None
        assert c.oracle_completeness == "unverified"


# ------------------------------------------------------- adapter behaviour --
adapters = pytest.importorskip("mcdaconform.adapters").available_adapters()


@pytest.mark.parametrize("adapter", adapters, ids=lambda a: a.library)
def test_adapter_reports_a_version(adapter):
    assert adapter.version and adapter.version != "0"


@pytest.mark.parametrize("adapter", adapters, ids=lambda a: a.library)
def test_adapter_never_raises(adapter):
    """An adapter must return a MethodResult, never propagate an exception."""
    for m in DIRECTION:
        res = adapter.run(CANON, m)
        assert res.ok or res.error


@pytest.mark.parametrize("adapter", adapters, ids=lambda a: a.library)
def test_ranking_is_a_valid_ranking(adapter):
    for m in DIRECTION:
        res = adapter.run(CANON, m)
        if not res.ok:
            continue
        r = np.asarray(res.ranking)
        assert r.min() >= 1
        assert r.max() <= CANON.n_alternatives
        assert len(r) == CANON.n_alternatives


# ------------------------------------------------- the two headline findings --
def _pymcdm_version():
    """(major, minor, patch) of the installed pymcdm, or None."""
    import importlib.metadata as md
    try:
        return tuple(int(x) for x in md.version("pymcdm").split(".")[:3])
    except Exception:
        return None


# The defect this paper reports was fixed upstream in pymcdm 1.4.1 (issue #7).
# These tests are version-gated so the paper's historical claim stays testable
# against 1.4.0, while 1.4.1+ is asserted to match the published formula.
COPRAS_FIXED_IN = (1, 4, 1)


def test_pymcdm_copras_dominance_matches_version():
    """Regression test for the defect reported in the paper.

    pymcdm <= 1.4.0 computes Q = S+ + S-, so a strictly dominant alternative
    is not ranked first; 1.4.1 restores the published formula and passes.
    """
    pym = [a for a in adapters if a.library == "pymcdm"]
    if not pym:
        pytest.skip("pymcdm not installed")
    ver = _pymcdm_version()
    if ver is None:
        pytest.skip("cannot determine pymcdm version")
    outcome = check_dominance(pym[0], "COPRAS")
    if ver < COPRAS_FIXED_IN:
        assert outcome.passed is False, (
            f"pymcdm {ver} COPRAS passes dominance -- expected the pre-1.4.1 defect"
        )
    else:
        assert outcome.passed is True, (
            f"pymcdm {ver} COPRAS fails dominance -- the 1.4.1 fix appears regressed"
        )


def test_pymcdm_copras_formula_matches_version():
    """The algebraic characterisation of the defect, and of the fix.

    <= 1.4.0 collapses to Q = S+ + S-; 1.4.1 implements the published
    Zavadskas-Kaklauskas formula with both summation terms restored.
    """
    pymcdm_methods = pytest.importorskip("pymcdm.methods")
    ver = _pymcdm_version()
    if ver is None:
        pytest.skip("cannot determine pymcdm version")
    rng = np.random.default_rng(0)
    for _ in range(50):
        n, k = 5, 4
        m = rng.uniform(1, 100, size=(n, k))
        w = rng.dirichlet(np.ones(k))
        t = np.array([1, 1, -1, -1])
        nm = m / m.sum(axis=0)
        d = nm * w
        sp = d[:, t == 1].sum(axis=1)
        sm = d[:, t == -1].sum(axis=1)
        if ver < COPRAS_FIXED_IN:
            expected = sp + sm                                   # the collapse
        else:
            expected = sp + (sm.min() * sm.sum()) / (
                sm * (sm.min() / sm).sum()
            )                                                    # published eq.
        expected = expected / expected.max()
        got = np.asarray(pymcdm_methods.COPRAS()(m, w, t), dtype=float)
        got = got / got.max()
        assert np.allclose(got, expected, atol=1e-12)


def test_all_libraries_agree_on_the_easy_methods():
    """Methods where every implementation matched, as a regression guard."""
    stable = ["EDAS", "MOORA", "OCRA", "SPOTIS"]
    for m in stable:
        rankings = []
        for a in adapters:
            res = a.run(CANON, m)
            if res.ok:
                rankings.append(tuple(int(x) for x in res.ranking))
        if len(rankings) > 1:
            assert len(set(rankings)) == 1, f"{m} diverged: {rankings}"
