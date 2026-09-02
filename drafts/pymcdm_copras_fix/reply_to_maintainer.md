Thank you for the detailed and generous reply — and for digging into the history of the implementation. Your account of *why* the formula was changed is really helpful, and I think it actually lets us close this out cleanly, because the resolution turns out to live entirely inside the reference you already trust.

**Short version:** the 2007 road-design paper is authoritative — it is by the method's originators — and I agree the implementation should reproduce it. But the paper is internally inconsistent: its **Equation (5)** is the canonical inverse-proportional formula, while the numbers printed in its **Table 2** were computed with the collapsed form `Q = S₊ + S₋`. pymcdm reproduces Table 2 because pymcdm also collapses to `Q = S₊ + S₋` — so "reproduces Table 2" and "reproduces the paper's Equation (5)" are, unfortunately, two different things here.

### The paper's own Equation (5) cannot reproduce its own Table 2

The road example is run under two weight vectors. Under **W_a** (longevity-weighted, w₁ = 0.53) both formulas give the *same ranking*, so W_a can't distinguish them — this is the case that looks like it validates the collapsed form. The **W_b** variant (price-weighted, w₂ = 0.70) is the discriminating one. Recomputing `Q` from the paper's own weighted-normalised values:

| Under W_b | a1 | a2 | a3 | a4 | a5 | a6 | ranking |
|---|---|---|---|---|---|---|---|
| Table 2 as printed (= `S₊ + S₋`) | 0.1832 | 0.1756 | 0.1646 | 0.1575 | 0.1628 | 0.1563 | **a1 → 1st** |
| The paper's **Eq. (5)** | 0.1590 | 0.1552 | 0.1734 | 0.1707 | 0.1719 | 0.1697 | **a1 → 5th, a3 → 1st** |

The printed Q equals `S₊ + S₋` to four decimals for all six alternatives, but the paper's Eq. (5) would drop a1 — the declared winner — from 1st to 5th. The table and the equation two lines above it disagree. So the value pymcdm reproduces is a transcription error in Table 2, not the output of Equation (5). (I'm happy to share the recompute script; it reads the S₊/S₋ straight out of Table 2.)

### A check that needs no reference at all

Independently of which paper is right: the collapsed form *adds* the cost sum, so higher cost raises Q. That fails a property every ranking method must satisfy — a strictly dominant alternative (best on every criterion) must rank first. Minimal example, one benefit + one cost, alternative A1 best on both:

```python
import numpy as np
from pymcdm.methods import COPRAS
M = np.array([[90., 1.],[50., 9.],[40., 8.],[30., 7.]])   # A1 highest benefit, lowest cost
w = np.array([0.5, 0.5]); t = np.array([1, -1])
print(COPRAS()(M, w, t))   # A1 does NOT get the top score
```

A1 dominates on every criterion yet is not ranked first. No convention or reference makes that acceptable, which is what convinced me this is a code bug rather than a modelling choice.

### The fix and references

The two `np.sum(...)` reductions over alternatives are missing from the numerator and denominator; without them the term cancels element-wise to `S₋`, giving `Q = S₊ + S₋`. Restoring them recovers Equation (5) / the 1994 formula:

```python
# current
Q = Sp + ((np.min(Sm) * Sm) / (Sm * (np.min(Sm) / Sm)))
# fixed  (canonical Zavadskas et al. 1994; = Eq. (5) of the 2007 paper)
Q = Sp + ((np.min(Sm) * np.sum(Sm)) / (Sm * np.sum(np.min(Sm) / Sm)))
```

Authoritative statements of the inverse-proportional `Q` (cost penalised):

- **Zavadskas, Kaklauskas & Šarka (1994)**, *Technological and Economic Development of Economy* 1(3):131–139 — the origin of the method, and the reference already cited in pymcdm's COPRAS docstring.
- **Zavadskas et al. (2007)**, *Baltic J. Road & Bridge Eng.* 2(4):195–203 — **Eq. (5)**; the paper also states "the lower the value of minimising indexes, the better."
- Modern restatements, both explicit that a smaller S₋ᵢ gives a larger Q: review chapter arXiv:2509.06388 (Eq. 8.22); extended-COPRAS, DOI 10.1080/1331677X.2018.1543054.

I'll open a PR with the one-line fix, a dominance regression test, and a test that reproduces the 2007 example under Eq. (5) with a comment recording that Table 2 as printed used `S₊ + S₋`. Thanks again for being so open to this — happy to adjust anything if you read Table 2 differently.
