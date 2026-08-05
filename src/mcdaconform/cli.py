"""Command line interface.

    mcdaconform validate                 # adapter validation gate only
    mcdaconform run --synthetic 300      # full differential run
    mcdaconform certify pymcdm           # self-certification for one library
"""
from __future__ import annotations

import argparse
import json
import sys

from .adapters import available_adapters
from .contract import DIRECTION
from .corpus import default_corpus, problems
from .engine import Engine, summary_table


def _validate(args) -> int:
    engine = Engine()
    table = engine.validate()
    print(f'{"library":18}{"pass":>6}{"FAIL":>6}{"n/a":>6}')
    bad = 0
    for lib, d in table.items():
        p = sum(1 for v in d.values() if v is True)
        f = sum(1 for v in d.values() if v is False)
        n = sum(1 for v in d.values() if v is None)
        bad += f
        print(f"{lib:18}{p:>6}{f:>6}{n:>6}")
    for lib, d in table.items():
        for m, v in d.items():
            if v is False:
                print(f"  DOMINANCE VIOLATION: {lib} / {m}")
    return 1 if bad else 0


def _run(args) -> int:
    cases = default_corpus(args.synthetic)
    report = Engine().run(problems(cases))
    summ = summary_table(report)
    print(json.dumps(summ, indent=1))
    if args.json:
        args.json.write_text(json.dumps(report.to_dict(), indent=1, default=str),
                             encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


def _certify(args) -> int:
    ads = {a.library: a for a in available_adapters()}
    if args.library not in ads:
        print(f"unknown library {args.library!r}; available: {sorted(ads)}")
        return 2
    adapter = ads[args.library]
    engine = Engine([adapter])
    table = engine.validate()[args.library]
    ok = [m for m, v in table.items() if v is True]
    bad = [m for m, v in table.items() if v is False]
    na = [m for m, v in table.items() if v is None]
    print(f"{args.library} {adapter.version}")
    print(f"  dominance passed : {len(ok)}/{len(DIRECTION)}  {', '.join(ok)}")
    if bad:
        print(f"  DOMINANCE FAILED : {', '.join(bad)}")
    if na:
        print(f"  unavailable      : {', '.join(na)}")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mcdaconform", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="run the dominance gate on every adapter")
    v.set_defaults(func=_validate)

    r = sub.add_parser("run", help="full differential run over the corpus")
    r.add_argument("--synthetic", type=int, default=200)
    r.add_argument("--json", type=__import__("pathlib").Path, default=None)
    r.set_defaults(func=_run)

    c = sub.add_parser("certify", help="self-certification report for one library")
    c.add_argument("library")
    c.set_defaults(func=_certify)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
