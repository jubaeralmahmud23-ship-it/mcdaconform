"""Re-analysis of published MCDA studies: does software choice change the conclusion?

Consumes a corpus of decision matrices extracted from published applied MCDA
papers (results/published_cases.json) and asks three questions:

  Q1  Do independent implementations of the method the paper used agree on the
      published problem, and does the TOP-RANKED ALTERNATIVE change? In an
      applied MCDA paper the top-ranked alternative is the conclusion.
  Q2  Which implementation, if any, reproduces the ranking the paper reported?
      Since applied papers almost never name their software, this is the only
      way to ask whether the published number is even recoverable.
  Q3  Do REAL published matrices diverge at the same rate as random matrices?
      Divergence rates measured on synthetic problems are a property of the
      sampling distribution; this is the check on whether they transfer.

    python experiments/reanalysis.py [--cases PATH] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from mcdaconform.adapters import available_adapters  # noqa: E402
from mcdaconform.attribution import attribute  # noqa: E402
from mcdaconform.contract import DIRECTION, Problem, ProblemError  # noqa: E402
from mcdaconform.corpus import synthetic_cases  # noqa: E402
from mcdaconform.engine import Engine  # noqa: E402
from mcdaconform.metrics import kendall_tau  # noqa: E402

METHOD_ALIASES = {
    "topsis": "TOPSIS", "f-topsis": "TOPSIS", "fuzzy topsis": "TOPSIS",
    "vikor": "VIKOR", "fuzzy vikor": "VIKOR",
    "copras": "COPRAS", "aras": "ARAS", "waspas": "WASPAS", "edas": "EDAS",
    "mabac": "MABAC", "moora": "MOORA", "codas": "CODAS", "marcos": "MARCOS",
    "mairca": "MAIRCA", "spotis": "SPOTIS", "cocoso": "COCOSO", "ocra": "OCRA",
    "rafsi": "RAFSI",
}


def canonical_methods(text: str) -> list[str]:
    """Map a paper's free-text method description onto methods we can run."""
    t = (text or "").lower()
    found = []
    for alias, canon in METHOD_ALIASES.items():
        if alias in t and canon not in found:
            found.append(canon)
    return found


def load_cases(path: Path) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw["cases"] if isinstance(raw, dict) else raw


def to_problem(case: dict) -> Problem | None:
    try:
        m = np.asarray(case["matrix"], dtype=float)
        w = np.asarray(case["weights"], dtype=float)
        t = np.asarray(case["types"], dtype=int)
        if w.sum() <= 0:
            return None
        w = w / w.sum()  # printed weights sometimes sum to 100 or to 0.999
        return Problem(m, w, t, name=case["case_id"])
    except (ProblemError, KeyError, ValueError, TypeError):
        return None


def ranks_of(seq) -> np.ndarray:
    return np.asarray(seq, dtype=int)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=ROOT / "results" / "published_cases.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--synthetic", type=int, default=300)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if not args.cases.exists():
        print(f"no case file at {args.cases}")
        return 2

    cases = load_cases(args.cases)
    adapters = available_adapters()
    print(f"adapters : {[(a.library, a.version) for a in adapters]}")
    print(f"raw cases: {len(cases)}")

    usable, skipped = [], []
    for c in cases:
        p = to_problem(c)
        if p is None:
            skipped.append((c.get("case_id", "?"), "malformed matrix/weights/types"))
            continue
        methods = canonical_methods(c.get("method_used", ""))
        methods = [m for m in methods if m in DIRECTION]
        # A case whose own method we cannot run still tests whether the libraries
        # agree with EACH OTHER on a real published matrix; it just cannot test
        # whether the published ranking is reproducible. Keep it, flagged.
        reproducible_check = bool(methods)
        if not methods:
            methods = ["TOPSIS", "VIKOR", "COPRAS", "ARAS", "WASPAS", "EDAS"]
            skipped.append((c.get("case_id", "?"),
                            f"own method not runnable ({c.get('method_used')}) -- "
                            f"used for library agreement only"))
        usable.append((c, p, methods, reproducible_check))

    print(f"usable   : {len(usable)}  (skipped {len(skipped)})")
    for cid, why in skipped:
        print(f"   skip {cid}: {why}")
    if not usable:
        return 1

    rows = []
    # ---------------------------------------------------------------- Q1/Q2 --
    print("\n=== Q1/Q2: per published case, using the method the paper applied ===")
    hdr = (f'{"case":26}{"method":8}{"libs":5}{"identical":10}'
           f'{"sameWinner":11}{"reproducesPaper":18}')
    print(hdr)
    print("-" * len(hdr))

    for c, p, methods, reproducible_check in usable:
        for method in methods:
            results = {}
            for a in adapters:
                r = a.run(p, method)
                if r.ok:
                    results[a.library] = r
            if len(results) < 2:
                continue

            rankings = {k: tuple(int(x) for x in v.ranking) for k, v in results.items()}
            uniq = set(rankings.values())
            winners = {k: int(np.argmin(v.ranking)) for k, v in results.items()}
            same_winner = len(set(winners.values())) == 1

            pub = (c.get("published_ranking") or []) if reproducible_check else []
            reproduces = []
            if pub and len(pub) == p.n_alternatives:
                pub_t = tuple(int(x) for x in pub)
                reproduces = [k for k, v in rankings.items() if v == pub_t]

            # attribution for the first disagreeing pair
            verdict = "AGREE"
            explanation = ""
            if len(uniq) > 1:
                libs = list(results)
                for i in range(len(libs)):
                    for j in range(i + 1, len(libs)):
                        if rankings[libs[i]] != rankings[libs[j]]:
                            aa = next(a for a in adapters if a.library == libs[i])
                            bb = next(a for a in adapters if a.library == libs[j])
                            dom = Engine([aa]).validate()[libs[i]].get(method)
                            att = attribute(aa, bb, method, p, dominance_a=dom)
                            verdict, explanation = att.verdict, att.explanation
                            break
                    if verdict != "AGREE":
                        break

            taus = []
            libs = list(rankings)
            for i in range(len(libs)):
                for j in range(i + 1, len(libs)):
                    taus.append(kendall_tau(rankings[libs[i]], rankings[libs[j]]))

            rows.append({
                "case_id": c["case_id"],
                "domain": c.get("domain", ""),
                "doi": c.get("doi", ""),
                "year": c.get("year"),
                "n_alternatives": p.n_alternatives,
                "n_criteria": p.n_criteria,
                "method": method,
                "libraries": libs,
                "rankings": {k: list(v) for k, v in rankings.items()},
                "identical": len(uniq) == 1,
                "same_winner": same_winner,
                "mean_kendall_tau": float(np.mean(taus)) if taus else 1.0,
                "published_ranking": list(pub) if pub else None,
                "own_method": reproducible_check,
                "reproduces_published": reproduces,
                "verdict": verdict,
                "explanation": explanation,
            })
            rep = ",".join(reproduces) if reproduces else ("none" if pub else "n/a")
            print(f'{c["case_id"][:25]:26}{method:8}{len(libs):<5}'
                  f'{("YES" if len(uniq)==1 else "no"):10}'
                  f'{("YES" if same_winner else "NO"):11}{rep:18}')

    n = len(rows)
    if n == 0:
        print("\nno runnable (case, method) pairs")
        return 1

    ident = sum(r["identical"] for r in rows)
    winner = sum(r["same_winner"] for r in rows)
    with_pub = [r for r in rows if r["published_ranking"]]
    reproduced = [r for r in with_pub if r["reproduces_published"]]

    print(f"\n=== headline ===")
    print(f"  (case, method) pairs analysed        : {n}")
    print(f"  all libraries identical ranking      : {ident}/{n} = {100*ident/n:.1f}%")
    print(f"  all libraries same top alternative   : {winner}/{n} = {100*winner/n:.1f}%")
    print(f"  CONCLUSION IS LIBRARY-DEPENDENT      : {n-winner}/{n} = {100*(n-winner)/n:.1f}%")
    if with_pub:
        print(f"  cases with a usable published ranking: {len(with_pub)}")
        print(f"    reproduced by >=1 library          : {len(reproduced)}/{len(with_pub)}"
              f" = {100*len(reproduced)/len(with_pub):.1f}%")
        which = Counter(k for r in reproduced for k in r["reproduces_published"])
        for lib, ct in which.most_common():
            print(f"      {lib:18} reproduced {ct}")
        orphans = [r["case_id"] for r in with_pub if not r["reproduces_published"]]
        if orphans:
            print(f"    reproduced by NO library           : {len(orphans)} -> {orphans[:6]}")

    print(f"\n  attributed causes of divergence:")
    for v, ct in Counter(r["verdict"] for r in rows).most_common():
        print(f"    {v:22} {ct}")

    # ------------------------------------------------------------------ Q3 --
    print("\n=== Q3: real published matrices vs random matrices ===")
    shared = [m for m in ("TOPSIS", "VIKOR", "COPRAS", "ARAS", "WASPAS", "EDAS")
              if any(r["method"] == m for r in rows)]
    syn = [c.problem for c in synthetic_cases(args.synthetic, seed=20260726)]
    print(f'  {"method":8}{"real n":>8}{"real same-winner":>19}{"random n":>10}{"random same-winner":>20}')
    comp = {}
    for m in shared:
        rr = [r for r in rows if r["method"] == m]
        real_pct = 100 * sum(r["same_winner"] for r in rr) / len(rr)
        agree = 0
        tot = 0
        for p in syn:
            res = {}
            for a in adapters:
                x = a.run(p, m)
                if x.ok:
                    res[a.library] = int(np.argmin(x.ranking))
            if len(res) >= 2:
                tot += 1
                agree += len(set(res.values())) == 1
        rand_pct = 100 * agree / tot if tot else float("nan")
        comp[m] = {"real_n": len(rr), "real_same_winner_pct": round(real_pct, 1),
                   "random_n": tot, "random_same_winner_pct": round(rand_pct, 1)}
        print(f'  {m:8}{len(rr):>8}{real_pct:>18.1f}%{tot:>10}{rand_pct:>19.1f}%')

    payload = {
        "n_cases": len({r["case_id"] for r in rows}),
        "n_pairs": n,
        "identical_pct": round(100 * ident / n, 1),
        "same_winner_pct": round(100 * winner / n, 1),
        "conclusion_library_dependent_pct": round(100 * (n - winner) / n, 1),
        "published_ranking_reproduced": {
            "n_with_published": len(with_pub),
            "n_reproduced": len(reproduced),
        },
        "verdicts": dict(Counter(r["verdict"] for r in rows)),
        "real_vs_random": comp,
        "rows": rows,
        "skipped": skipped,
    }
    (args.out / "reanalysis.json").write_text(json.dumps(payload, indent=1, default=str),
                                              encoding="utf-8")
    print(f"\nwrote {args.out / 'reanalysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
