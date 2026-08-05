# mcdaconform

**Cross-implementation conformance testing and divergence attribution for multi-criteria decision analysis (MCDA) software.**

More than thirty open-source MCDA libraries have been published, many of them in the same journals. Nobody has published whether they agree. `mcdaconform` runs the same decision problem through several independent implementations, measures whether they produce the same ranking, and — the part that matters — **automatically attributes each disagreement to a cause**.

A list of disagreements is not a result. The question a practitioner actually has is *why* two libraries differ, and whether that difference is a legitimate modelling choice or a bug. This tool answers that mechanically.

## What it found

Running 15 methods across `pymcdm`, `pyDecision` and `scikit-criteria` over 463 decision problems (18,021 pairwise comparisons):

- **74.0%** of comparisons produced identical rankings; **88.4%** selected the same top alternative.
- Of the 4,677 divergences, **82.4% were automatically attributed** to a documented cause.
- **A defect in `pymcdm` 1.4.0's COPRAS.** It computes `Q = S₊ + S₋` instead of the published formula, because two `np.sum()` calls are missing and the remaining expression algebraically collapses. Cost criteria are therefore *rewarded* rather than penalised: a strictly dominant alternative is not ranked first, and against the published formula the ranking differs on 87.9% of random problems and the winner on 72.5%.
- **VIKOR's apparent disagreement is not numerical.** All three libraries compute bit-identical Q values; `scikit-criteria` additionally applies VIKOR's compromise-set adjustment (conditions C1/C2) and reports joint ranks. Different convention, same computation.
- **`pyDecision`'s MABAC silently ignores user weights** — the function takes no `weights` argument.
- **TOPSIS divergence is a default-setting difference.** `pymcdm` defaults to min–max normalisation; the others use vector normalisation, as in the original Hwang & Yoon formulation. Force `vector_normalization` and all three agree to 1e-16.

## Install

```bash
pip install -e ".[adapters,dev]"
```

## Use

```bash
mcdaconform validate                # adapter validation gate: does any library
                                    # fail a property every correct one must satisfy?
mcdaconform run --synthetic 300     # full differential run
mcdaconform certify pymcdm          # single-library conformance report
```

```python
import numpy as np
from mcdaconform.contract import Problem
from mcdaconform.adapters import available_adapters
from mcdaconform.attribution import attribute

problem = Problem(
    matrix=np.array([[250., 16, 12, 5], [200, 16, 8, 3],
                     [300, 32, 16, 4], [275, 32, 8, 2]]),
    weights=np.array([0.25, 0.25, 0.25, 0.25]),
    types=np.array([1, -1, 1, 1]),        # +1 benefit, -1 cost
)

a, b = available_adapters()[:2]
result = attribute(a, b, "TOPSIS", problem)
print(result.verdict)       # EXPLAINED_VARIANT
print(result.explanation)   # ...reproduces ... under normalization=vector_normalization
```

## How it decides

Every divergence is classified as exactly one of:

| Verdict | Meaning | Fix |
|---|---|---|
| `AGREE` | identical rankings | — |
| `EXPLAINED_VARIANT` | a documented configuration of one library reproduces the other | report your configuration |
| `REPORTING_CONVENTION` | numerically equivalent scores, different score-to-ranking rule | documentation |
| `SEMANTIC_LIMITATION` | one library cannot express the problem (e.g. ignores weights) | do not compare |
| `DEFECT` | violates a property every correct implementation must satisfy | patch the code |
| `UNEXPLAINED` | no documented configuration reproduces the other | file upstream |

## Correctness of the harness itself

This tool makes claims about other people's software, so it is built to be wrong-proof in three specific ways.

1. **Ranking direction is a property of the method, not the library.** TOPSIS closeness is higher-is-better; VIKOR's *Q* is lower-is-better. Adapters never decide direction — a single shared table does. Getting this wrong would manufacture fake divergences.
2. **Adapters are validated before they are believed.** If one alternative dominates every other on every criterion, any correct implementation must rank it first. An adapter failing that gate is mis-wired, and the engine refuses to report its output as a library divergence. This is what separates our bugs from theirs — and it is how the COPRAS defect was found.
3. **Library calling conventions are handled explicitly.** `pyDecision`'s positional argument order is inconsistent across methods (`topsis_method(dataset, weights, criterion_type)` but `cocoso_method(dataset, criterion_type, weights)`), and its return conventions differ too — `vikor_method` returns rows *sorted by value* with the alternative index in column 0, so reading column 1 positionally assigns scores to the wrong alternatives. Every call is made by keyword and every return is checked for an index column.

`pytest` covers the contract, direction handling, generators, adapter robustness, and both headline findings as regression tests.

## Reproducing the paper

```bash
python experiments/run_experiment.py --synthetic 300   # -> results/
python experiments/make_figures.py                     # -> figures/
```

Everything is seeded. `results/results.json` records library versions, platform and corpus composition alongside the numbers.

## Scope and honest limits

- Divergence *rates* are a property of the sampling distribution, which is stated in `corpus.py` — they are not universal constants.
- The textbook cases carry `oracle=None` and `oracle_completeness="unverified"`. They are used only for cross-implementation comparison, never as ground truth. Building a corpus with verified published rankings is the main planned extension.
- The COPRAS finding does not depend on any oracle: dominance violation is self-evidently wrong, and the algebraic collapse is proved directly against the published formula.
- Three libraries and 15 methods. `pyDecision` and `scikit-criteria` agree bit-for-bit on several methods; whether they share lineage has not been established, so three-way agreement should not be read as three independent confirmations.

## Licence

MIT.
