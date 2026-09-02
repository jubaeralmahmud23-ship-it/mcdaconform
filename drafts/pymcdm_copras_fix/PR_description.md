# Fix COPRAS: restore the two summations in the relative-significance formula

## Summary

`COPRAS` currently computes the relative-significance value as

```python
Q = Sp + ((np.min(Sm) * Sm) / (Sm * (np.min(Sm) / Sm)))
```

The two `np.sum(...)` reductions over alternatives are missing from the numerator and the denominator. Because the surviving expression is element-wise, `(min(Sm) * Sm) / (Sm * (min(Sm) / Sm))` cancels exactly to `Sm`, so the method reduces to

```
Q = S₊ + S₋
```

i.e. the cost sum `S₋` is **added** rather than penalised. Higher cost therefore *raises* the score. This PR restores the canonical formula.

## Why this is a bug, not a modelling choice

**It fails dominance.** If one alternative is best on every criterion (highest on every benefit, lowest on every cost) it must rank first under any correct method. With `Q = S₊ + S₋` it need not:

```python
import numpy as np
from pymcdm.methods import COPRAS
M = np.array([[90., 1.],[50., 9.],[40., 8.],[30., 7.]])  # A1 best on both criteria
w = np.array([0.5, 0.5]); t = np.array([1, -1])
COPRAS()(M, w, t)   # A1 is not ranked first
```

This holds independently of any reference, because it follows from the sign of the cost term.

## On the Zavadskas et al. (2007) validation example

COPRAS was validated here against Table 2 of Zavadskas et al. (2007), *Baltic Journal of Road and Bridge Engineering* 2(4):195–203. The current implementation does reproduce Table 2 — but Table 2 is internally inconsistent with the paper's own **Equation (5)**, which is the canonical inverse-proportional form. The paper runs the example under two weight vectors:

- **W_a** (longevity-weighted): the canonical formula and `S₊ + S₋` give the *same ranking*, so this variant cannot distinguish them.
- **W_b** (price-weighted): the two diverge sharply. Table 2's printed `Q` matches `S₊ + S₋` to four decimals, but the paper's Eq. (5) would rank **a3 first and a1 fifth**, not a1 first as printed.

So Table 2 was computed with `S₊ + S₋`; reproducing it reproduces a transcription error, not Equation (5). The fix reproduces Equation (5).

| Under W_b | a1 | a2 | a3 | a4 | a5 | a6 | ranking |
|---|---|---|---|---|---|---|---|
| Table 2 as printed (`S₊ + S₋`) | 0.1832 | 0.1756 | 0.1646 | 0.1575 | 0.1628 | 0.1563 | a1 first |
| Paper's Eq. (5) (canonical) | 0.1590 | 0.1552 | 0.1734 | 0.1707 | 0.1719 | 0.1697 | a3 first, a1 fifth |

## The fix

```diff
- Q = Sp + ((np.min(Sm) * Sm) / (Sm * (np.min(Sm) / Sm)))
+ Q = Sp + ((np.min(Sm) * np.sum(Sm)) / (Sm * np.sum(np.min(Sm) / Sm)))
```

This is the formula from Zavadskas, Kaklauskas & Šarka (1994) — the reference already cited in the COPRAS docstring — and Eq. (5) of the 2007 paper.

## Tests added

- `test_copras_dominance` — a strictly dominant alternative must rank first.
- `test_copras_canonical_formula` — output equals the closed-form Eq. (5) on random problems.
- `test_copras_reproduces_2007_eq5` — reproduces the 2007 road example under Eq. (5), and documents that Table 2 as printed used `S₊ + S₋`.

## References

- Zavadskas, Kaklauskas & Šarka (1994), *Technological and Economic Development of Economy* 1(3):131–139.
- Zavadskas, Kaklauskas, Peldschus & Turskis (2007), *Baltic J. Road & Bridge Eng.* 2(4):195–203, Eq. (5).
- Review chapter arXiv:2509.06388, Eq. (8.22) ("a smaller Sᵢ⁻ leads to a higher Pᵢ value").
