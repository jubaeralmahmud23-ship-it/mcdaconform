"""Regression tests for the COPRAS relative-significance formula.

These accompany the fix restoring the two summations in Q:

    Q = S+ + ( min(S-) * sum(S-) ) / ( S- * sum( min(S-) / S- ) )

which is the canonical Zavadskas, Kaklauskas & Sarka (1994) formula and
Equation (5) of Zavadskas et al. (2007). Before the fix the summations were
missing and the expression collapsed to Q = S+ + S-, which rewards cost.

Drop this into pymcdm's test suite. It only uses the public COPRAS API.
"""
import numpy as np
import pytest

from pymcdm.methods import COPRAS


def _ranks(scores):
    """1 = best; COPRAS preference is higher-is-better."""
    return np.argsort(np.argsort(-np.asarray(scores, dtype=float))) + 1


def _copras_eq5(matrix, weights, types):
    """Closed form of COPRAS Eq. (5), computed directly for comparison.

    Uses the same sum-normalisation pymcdm applies (column sums, no inversion),
    so this is a formula check, not a re-implementation of normalisation.
    """
    N = matrix / matrix.sum(axis=0)
    D = N * weights
    Sp = D[:, types == 1].sum(axis=1)
    Sm = D[:, types == -1].sum(axis=1)
    smin = Sm.min()
    return Sp + (smin * Sm.sum()) / (Sm * np.sum(smin / Sm))


def test_copras_dominance():
    """A strictly dominant alternative must rank first.

    A1 is highest on the benefit criterion and lowest on the cost criterion,
    so no correct method may rank anything above it. Q = S+ + S- fails this.
    """
    M = np.array([[90.0, 1.0], [50.0, 9.0], [40.0, 8.0], [30.0, 7.0]])
    w = np.array([0.5, 0.5])
    t = np.array([1, -1])
    scores = np.asarray(COPRAS()(M, w, t), dtype=float)
    assert int(np.argmax(scores)) == 0, (
        f"dominant alternative A1 not ranked first; scores={scores}"
    )


def test_copras_canonical_formula():
    """COPRAS output must equal the closed-form Eq. (5) on random problems."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        n, k = 5, 4
        M = rng.uniform(1.0, 100.0, size=(n, k))
        w = rng.dirichlet(np.ones(k))
        t = np.array([1, 1, -1, -1])
        got = np.asarray(COPRAS()(M, w, t), dtype=float)
        expected = _copras_eq5(M, w, t)
        # compare after a common scaling: preference is defined up to the
        # method's own normalisation, only the ordering/ratios are meaningful
        assert np.allclose(got / got.max(), expected / expected.max(), atol=1e-9), (
            f"COPRAS != Eq.(5)\n got={got}\n exp={expected}"
        )


# --- Zavadskas et al. (2007) road-design example -------------------------- #
# Table 1 decision matrix: x1 benefit (longevity), x2..x5 cost.
_M_2007 = np.array([
    [30, 12.487, 6.261, 10.880, 7.610],
    [20, 12.372, 5.961, 10.880, 7.460],
    [27, 11.096, 6.262,  9.920, 6.690],
    [18, 10.982, 5.962,  9.920, 6.540],
    [24, 11.017, 6.283,  9.980, 7.000],
    [16, 10.903, 5.983,  9.980, 6.850],
])
_T_2007 = np.array([1, -1, -1, -1, -1])
_W_A = np.array([0.53, 0.1175, 0.1175, 0.1175, 0.1175])   # longevity-weighted
_W_B = np.array([0.075, 0.700, 0.075, 0.075, 0.075])       # price-weighted


def test_copras_reproduces_2007_eq5():
    """Under the fixed formula, COPRAS matches the paper's Equation (5).

    Note: the paper's *printed Table 2* used the collapsed form Q = S+ + S-,
    so it does NOT match Eq. (5) under W_B (it ranks a1 first; Eq. (5) ranks
    a3 first, a1 fifth). This test asserts the method reproduces the equation,
    which is the correct target.
    """
    for w in (_W_A, _W_B):
        got = np.asarray(COPRAS()(_M_2007, w, _T_2007), dtype=float)
        expected = _copras_eq5(_M_2007, w, _T_2007)
        assert np.array_equal(_ranks(got), _ranks(expected))

    # W_B is the discriminating case: Eq. (5) must NOT reproduce Table 2's
    # printed ranking (a1 first), because that ranking came from Q = S+ + S-.
    got_b = np.asarray(COPRAS()(_M_2007, _W_B, _T_2007), dtype=float)
    printed_table2_ranking = np.array([1, 2, 3, 5, 4, 6])   # a1 first, as printed
    assert not np.array_equal(_ranks(got_b), printed_table2_ranking)
    assert int(np.argmax(got_b)) == 2, "under Eq.(5), a3 should rank first for W_B"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
