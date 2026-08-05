"""The differential engine: run a corpus through every adapter and compare.

Order of operations matters. Adapters are validated against the dominance gate
FIRST, and an adapter that fails it for a given method is recorded as defective
for that method rather than being compared numerically -- otherwise a broken
implementation contaminates every agreement statistic it participates in.
"""
from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

import numpy as np

from .adapters import Adapter, available_adapters
from .attribution import AGREE, DEFECT, Attribution, attribute
from .contract import DIRECTION, Problem
from .metrics import summarise
from .properties import check_dominance, run_all


@dataclass
class PairOutcome:
    case: str
    method: str
    library_a: str
    library_b: str
    identical: bool
    winner_agrees: bool
    kendall_tau: float
    ws: float
    verdict: str
    explanation: str
    matching_config: dict[str, Any] | None
    ranking_a: list[int]
    ranking_b: list[int]


@dataclass
class EngineReport:
    adapters: dict[str, str]
    dominance: dict[str, dict[str, bool | None]] = field(default_factory=dict)
    outcomes: list[PairOutcome] = field(default_factory=list)
    properties: list[dict[str, Any]] = field(default_factory=list)
    coverage: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapters": self.adapters,
            "dominance": self.dominance,
            "coverage": self.coverage,
            "outcomes": [asdict(o) for o in self.outcomes],
            "properties": self.properties,
        }


class Engine:
    def __init__(self, adapters: list[Adapter] | None = None,
                 methods: Iterable[str] | None = None) -> None:
        self.adapters = adapters if adapters is not None else available_adapters()
        self.methods = list(methods) if methods else list(DIRECTION)

    # -- validation ------------------------------------------------------- #
    def validate(self) -> dict[str, dict[str, bool | None]]:
        """Run the dominance gate for every (library, method)."""
        table: dict[str, dict[str, bool | None]] = {}
        for a in self.adapters:
            table[a.library] = {}
            for m in self.methods:
                table[a.library][m] = check_dominance(a, m).passed
        return table

    # -- main loop -------------------------------------------------------- #
    def run(self, problems: list[Problem], with_properties: bool = True) -> EngineReport:
        dominance = self.validate()
        report = EngineReport(
            adapters={a.library: a.version for a in self.adapters},
            dominance=dominance,
        )
        report.coverage = {
            a.library: [m for m in self.methods
                        if a.run(problems[0], m).ok] if problems else []
            for a in self.adapters
        }

        for problem in problems:
            for method in self.methods:
                for a, b in itertools.combinations(self.adapters, 2):
                    ra, rb = a.run(problem, method), b.run(problem, method)
                    if not (ra.ok and rb.ok):
                        continue
                    met = summarise(ra.ranking, rb.ranking)
                    if met["identical"]:
                        att = Attribution(method, a.library, b.library, AGREE)
                    else:
                        att = attribute(a, b, method, problem,
                                        dominance_a=dominance[a.library].get(method))
                        if (att.verdict != DEFECT
                                and dominance[b.library].get(method) is False):
                            att.verdict = DEFECT
                            att.explanation = (
                                f"{b.library} violates the dominance property for "
                                f"{method}: a strictly dominant alternative is not "
                                "ranked first"
                            )
                    report.outcomes.append(
                        PairOutcome(
                            case=problem.name,
                            method=method,
                            library_a=a.library,
                            library_b=b.library,
                            identical=bool(met["identical"]),
                            winner_agrees=bool(met["winner_agrees"]),
                            kendall_tau=float(met["kendall_tau"]),
                            ws=float(met["ws"]),
                            verdict=att.verdict,
                            explanation=att.explanation,
                            matching_config=att.matching_config,
                            ranking_a=[int(x) for x in ra.ranking],
                            ranking_b=[int(x) for x in rb.ranking],
                        )
                    )

        if with_properties and problems:
            for a in self.adapters:
                for m in self.methods:
                    for out in run_all(a, m, problems[0]):
                        report.properties.append(
                            {
                                "library": out.library,
                                "method": out.method,
                                "property": out.property,
                                "passed": out.passed,
                                "detail": out.detail,
                            }
                        )
        return report


def summary_table(report: EngineReport) -> dict[str, Any]:
    """Aggregate an EngineReport into the headline numbers."""
    out = report.outcomes
    n = len(out)
    if n == 0:
        return {"comparisons": 0}
    by_verdict: dict[str, int] = {}
    for o in out:
        by_verdict[o.verdict] = by_verdict.get(o.verdict, 0) + 1
    per_method: dict[str, dict[str, Any]] = {}
    for o in out:
        d = per_method.setdefault(
            o.method, {"n": 0, "identical": 0, "winner_agrees": 0, "verdicts": {}}
        )
        d["n"] += 1
        d["identical"] += int(o.identical)
        d["winner_agrees"] += int(o.winner_agrees)
        d["verdicts"][o.verdict] = d["verdicts"].get(o.verdict, 0) + 1
    for d in per_method.values():
        d["identical_pct"] = round(100 * d["identical"] / d["n"], 1)
        d["winner_agree_pct"] = round(100 * d["winner_agrees"] / d["n"], 1)
    return {
        "comparisons": n,
        "identical_pct": round(100 * sum(o.identical for o in out) / n, 1),
        "winner_agree_pct": round(100 * sum(o.winner_agrees for o in out) / n, 1),
        "mean_kendall_tau": round(float(np.mean([o.kendall_tau for o in out])), 4),
        "by_verdict": by_verdict,
        "per_method": per_method,
    }
