"""The reference corpus: problems the conformance harness is run over.

Three families, deliberately kept distinct because they license different
claims:

* `textbook`      -- small matrices in the form used throughout the MCDA
                     literature. Where no published ranking has been verified
                     the case carries ``oracle=None`` and
                     ``oracle_completeness="unverified"``. We never treat an
                     unverified case as ground truth; it is used only for
                     cross-implementation comparison.
* `synthetic`     -- seeded random problems. Reproducible, and the only family
                     from which we quote divergence RATES, because the sampling
                     distribution is known and stated.
* `structured`    -- adversarial shapes (correlated criteria, wide scale
                     ranges, near-ties, single dominant alternative) that probe
                     where implementations part company.

A divergence rate is a property of the sampling distribution, not a universal
constant. Reporting the generator alongside the number is therefore mandatory,
and every generator here is seeded.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np

from .contract import Problem


@dataclass
class Case:
    problem: Problem
    family: str
    oracle: list[int] | None = None
    oracle_completeness: str = "unverified"
    source: str = ""

    @property
    def name(self) -> str:
        return self.problem.name


# --------------------------------------------------------------------------- #
# textbook matrices
# --------------------------------------------------------------------------- #
_TEXTBOOK: list[dict[str, Any]] = [
    {
        "name": "tb_car4x4",
        "matrix": [[250, 16, 12, 5], [200, 16, 8, 3], [300, 32, 16, 4], [275, 32, 8, 2]],
        "weights": [0.25, 0.25, 0.25, 0.25],
        "types": [1, -1, 1, 1],
        "source": "classic 4x4 selection matrix used throughout MCDA teaching material",
    },
    {
        "name": "tb_supplier5x4",
        "matrix": [
            [80, 2.5, 7, 120],
            [65, 1.8, 9, 95],
            [90, 3.2, 6, 140],
            [72, 2.1, 8, 110],
            [85, 2.9, 5, 130],
        ],
        "weights": [0.35, 0.20, 0.25, 0.20],
        "types": [1, -1, 1, -1],
        "source": "supplier-selection shape (benefit/cost mix, unequal weights)",
    },
    {
        "name": "tb_site6x5",
        "matrix": [
            [7, 9, 9, 8, 6],
            [8, 7, 8, 7, 8],
            [9, 6, 8, 9, 7],
            [6, 8, 7, 6, 9],
            [7, 7, 9, 8, 7],
            [8, 8, 6, 7, 8],
        ],
        "weights": [0.30, 0.15, 0.20, 0.20, 0.15],
        "types": [1, 1, -1, 1, -1],
        "source": "site-selection shape (ordinal 1-9 scores, mixed types)",
    },
]


def textbook_cases() -> list[Case]:
    out = []
    for spec in _TEXTBOOK:
        p = Problem(
            np.asarray(spec["matrix"], dtype=float),
            np.asarray(spec["weights"], dtype=float),
            np.asarray(spec["types"], dtype=int),
            name=spec["name"],
        )
        out.append(Case(p, family="textbook", oracle=None,
                        oracle_completeness="unverified", source=spec["source"]))
    return out


# --------------------------------------------------------------------------- #
# synthetic generators
# --------------------------------------------------------------------------- #
def synthetic_cases(n_cases: int = 500, seed: int = 20260725,
                    min_alt: int = 3, max_alt: int = 8,
                    min_crit: int = 2, max_crit: int = 7) -> list[Case]:
    """Uniform random matrices with Dirichlet weights and mixed criterion types.

    Stated sampling distribution: entries ~ U(1, 100); weights ~ Dirichlet(1);
    types drawn i.i.d. from {+1, -1} conditioned on at least one of each, which
    is required by COPRAS and by several MOORA variants.
    """
    rng = np.random.default_rng(seed)
    out: list[Case] = []
    for i in range(n_cases):
        n = int(rng.integers(min_alt, max_alt + 1))
        k = int(rng.integers(min_crit, max_crit + 1))
        m = rng.uniform(1.0, 100.0, size=(n, k))
        w = rng.dirichlet(np.ones(k))
        t = rng.choice([1, -1], size=k)
        if np.all(t == 1):
            t[rng.integers(k)] = -1
        if np.all(t == -1):
            t[rng.integers(k)] = 1
        p = Problem(m, w, t, name=f"syn_{i:04d}")
        out.append(Case(p, family="synthetic", source=f"uniform(1,100), seed={seed}"))
    return out


def structured_cases(n_each: int = 40, seed: int = 7) -> list[Case]:
    """Adversarial shapes that probe where implementations part company."""
    rng = np.random.default_rng(seed)
    out: list[Case] = []

    for i in range(n_each):  # wide scale range across criteria
        n, k = 5, 4
        scales = 10.0 ** rng.integers(0, 5, size=k)
        m = rng.uniform(1, 10, size=(n, k)) * scales
        w = rng.dirichlet(np.ones(k))
        t = np.array([1, -1, 1, -1])
        out.append(Case(Problem(m, w, t, name=f"str_scale_{i:03d}"),
                        family="structured", source="criteria differing by up to 1e4 in scale"))

    for i in range(n_each):  # near-ties between top alternatives
        n, k = 5, 4
        m = rng.uniform(40, 60, size=(n, k))
        m[1] = m[0] + rng.normal(0, 0.01, size=k)
        w = rng.dirichlet(np.ones(k))
        t = np.array([1, -1, 1, 1])
        out.append(Case(Problem(m, w, t, name=f"str_neartie_{i:03d}"),
                        family="structured", source="two alternatives within 0.01"))

    for i in range(n_each):  # highly correlated criteria
        n, k = 6, 4
        base = rng.uniform(10, 90, size=(n, 1))
        m = base + rng.normal(0, 3, size=(n, k))
        m = np.clip(m, 1, None)
        w = rng.dirichlet(np.ones(k))
        t = np.array([1, 1, -1, 1])
        out.append(Case(Problem(m, w, t, name=f"str_corr_{i:03d}"),
                        family="structured", source="criteria correlated ~0.95"))

    for i in range(n_each):  # one strongly dominant alternative
        n, k = 5, 4
        m = rng.uniform(10, 50, size=(n, k))
        t = np.array([1, 1, -1, -1])
        for j in range(k):
            if t[j] == 1:
                m[0, j] = m[1:, j].max() + 10
            else:
                m[0, j] = max(m[1:, j].min() - 5, 0.5)
        w = rng.dirichlet(np.ones(k))
        out.append(Case(Problem(m, w, t, name=f"str_dominant_{i:03d}"),
                        family="structured", source="alternative 1 strictly dominates"))

    return out


def default_corpus(n_synthetic: int = 500) -> list[Case]:
    return textbook_cases() + synthetic_cases(n_synthetic) + structured_cases()


def problems(cases: list[Case]) -> list[Problem]:
    return [c.problem for c in cases]
