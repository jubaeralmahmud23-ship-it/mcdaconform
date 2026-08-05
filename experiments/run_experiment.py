"""End-to-end conformance experiment. Produces every number quoted in the paper.

    python experiments/run_experiment.py [--synthetic N] [--out DIR]

Writes results.json, plus the LaTeX/markdown tables and the figures.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from mcdaconform.adapters import available_adapters  # noqa: E402
from mcdaconform.contract import DIRECTION  # noqa: E402
from mcdaconform.corpus import default_corpus, problems  # noqa: E402
from mcdaconform.engine import Engine, summary_table  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", type=int, default=500)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    adapters = available_adapters()
    print(f"adapters: {[(a.library, a.version) for a in adapters]}")
    cases = default_corpus(args.synthetic)
    print(f"corpus: {len(cases)} cases "
          f"({sum(c.family == 'textbook' for c in cases)} textbook, "
          f"{sum(c.family == 'synthetic' for c in cases)} synthetic, "
          f"{sum(c.family == 'structured' for c in cases)} structured)")

    engine = Engine(adapters)

    print("\n=== stage 1: adapter validation (dominance gate) ===")
    dom = engine.validate()
    fails = [(lib, m) for lib, d in dom.items() for m, v in d.items() if v is False]
    for lib, d in dom.items():
        p = sum(1 for v in d.values() if v is True)
        f = sum(1 for v in d.values() if v is False)
        na = sum(1 for v in d.values() if v is None)
        print(f"  {lib:16} pass={p:2}  FAIL={f:2}  unavailable={na:2}")
    if fails:
        print("  dominance violations (treated as DEFECT, excluded from variant search):")
        for lib, m in fails:
            print(f"    {lib} / {m}")

    print("\n=== stage 2: differential run ===")
    report = engine.run(problems(cases))
    summ = summary_table(report)
    print(f"  pairwise comparisons: {summ['comparisons']}")
    print(f"  identical rankings  : {summ['identical_pct']}%")
    print(f"  same winner         : {summ['winner_agree_pct']}%")
    print(f"  mean Kendall tau    : {summ['mean_kendall_tau']}")
    print(f"  verdicts            : {summ['by_verdict']}")

    print("\n=== stage 3: per-method breakdown ===")
    print(f'  {"method":8} {"n":>6} {"identical%":>11} {"sameWinner%":>12}  verdicts')
    rows = []
    for m, d in sorted(summ["per_method"].items(),
                       key=lambda kv: kv[1]["identical_pct"]):
        vs = ",".join(f"{k[:4]}:{v}" for k, v in sorted(d["verdicts"].items()))
        print(f'  {m:8} {d["n"]:>6} {d["identical_pct"]:>11} {d["winner_agree_pct"]:>12}  {vs}')
        rows.append((m, d))

    # environment provenance
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "libraries": {a.library: a.version for a in adapters},
        "corpus": {
            "textbook": sum(c.family == "textbook" for c in cases),
            "synthetic": sum(c.family == "synthetic" for c in cases),
            "structured": sum(c.family == "structured" for c in cases),
        },
        "methods": list(DIRECTION),
    }

    payload = {"environment": env, "summary": summ, "report": report.to_dict()}
    (args.out / "results.json").write_text(json.dumps(payload, indent=1, default=str),
                                           encoding="utf-8")
    print(f"\nwrote {args.out / 'results.json'}")

    # ---- markdown table for the paper ---------------------------------- #
    lines = ["| Method | Comparisons | Identical ranking | Same winner | Dominant verdict |",
             "|---|---|---|---|---|"]
    for m, d in rows:
        top = max(d["verdicts"].items(), key=lambda kv: kv[1])[0]
        lines.append(f'| {m} | {d["n"]} | {d["identical_pct"]}% | '
                     f'{d["winner_agree_pct"]}% | {top} |')
    (args.out / "per_method_table.md").write_text("\n".join(lines), encoding="utf-8")

    # ---- unexplained / defect casebook --------------------------------- #
    interesting = [o for o in report.outcomes if o.verdict in ("DEFECT", "UNEXPLAINED")]
    seen = set()
    book = []
    for o in interesting:
        key = (o.method, o.library_a, o.library_b, o.verdict)
        if key in seen:
            continue
        seen.add(key)
        book.append({
            "method": o.method, "a": o.library_a, "b": o.library_b,
            "verdict": o.verdict, "case": o.case,
            "ranking_a": o.ranking_a, "ranking_b": o.ranking_b,
            "explanation": o.explanation,
        })
    (args.out / "casebook.json").write_text(json.dumps(book, indent=1), encoding="utf-8")
    print(f"wrote {args.out / 'casebook.json'} ({len(book)} distinct defect/unexplained signatures)")

    # ---- explained-variant catalogue ----------------------------------- #
    var: dict[str, int] = {}
    for o in report.outcomes:
        if o.verdict == "EXPLAINED_VARIANT" and o.matching_config:
            k = f'{o.method}: {o.library_a} vs {o.library_b} -> ' \
                f'{",".join(f"{a}={b}" for a, b in sorted(o.matching_config.items()))}'
            var[k] = var.get(k, 0) + 1
    (args.out / "variants.json").write_text(json.dumps(var, indent=1), encoding="utf-8")
    print(f"wrote {args.out / 'variants.json'} ({len(var)} distinct explanations)")

    print("\n=== stage 4: property outcomes (non-dominance) ===")
    props: dict[tuple, list] = {}
    for p in report.properties:
        if p["property"] == "dominance":
            continue
        props.setdefault((p["property"], p["library"]), []).append(p["passed"])
    for (prop, lib), vals in sorted(props.items()):
        ok = sum(1 for v in vals if v is True)
        bad = sum(1 for v in vals if v is False)
        print(f"  {prop:14} {lib:16} pass={ok:2} fail={bad:2}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
