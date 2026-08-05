"""Adapters wrapping each MCDA library behind the canonical driver contract.

Each adapter is deliberately thin. It translates the canonical Problem into the
library's own calling convention, recovers a score vector or a ranking, and
returns a MethodResult. It never decides ranking direction -- see contract.DIRECTION.

Adapters must pass the dominance property test (properties.check_dominance)
before their output is trusted: if an alternative dominates every other on every
criterion, every correct implementation must rank it first. An adapter that
fails that test is wrong, and the engine refuses to use it.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from .contract import DIRECTION, MethodResult, Problem, ranks_from_scores

warnings.filterwarnings("ignore")


class Adapter:
    """Base adapter."""

    library = "abstract"
    version = "0"

    def methods(self) -> list[str]:
        raise NotImplementedError

    def run(self, problem: Problem, method: str, **config: Any) -> MethodResult:
        raise NotImplementedError

    def _fail(self, method: str, exc: BaseException, config: dict) -> MethodResult:
        return MethodResult(
            library=self.library,
            method=method,
            scores=None,
            ranking=None,
            config=config,
            error=f"{type(exc).__name__}: {exc}",
        )


# --------------------------------------------------------------------------- #
# pymcdm
# --------------------------------------------------------------------------- #
class PymcdmAdapter(Adapter):
    library = "pymcdm"

    #: methods whose constructor needs problem-derived arguments
    _NEEDS_BOUNDS = {"SPOTIS"}
    _NEEDS_REFPOINTS = {"RAFSI"}

    def __init__(self) -> None:
        import pymcdm
        import pymcdm.methods as pmm
        from pymcdm import normalizations as nrm

        self._pmm = pmm
        self._nrm = nrm
        try:
            from importlib.metadata import version as _v

            self.version = _v("pymcdm")
        except Exception:
            self.version = getattr(pymcdm, "__version__", "unknown")

    def methods(self) -> list[str]:
        return [m for m in DIRECTION if hasattr(self._pmm, m)]

    def normalizations(self) -> dict[str, Any]:
        return {
            n: getattr(self._nrm, n)
            for n in dir(self._nrm)
            if n.endswith("normalization")
        }

    def run(self, problem: Problem, method: str, **config: Any) -> MethodResult:
        try:
            cls = getattr(self._pmm, method)
            ctor: dict[str, Any] = {}
            call: dict[str, Any] = {}

            if "normalization" in config and config["normalization"] is not None:
                ctor["normalization_function"] = getattr(self._nrm, config["normalization"])
            if "v" in config and config["v"] is not None:
                ctor["v"] = config["v"]

            m, t = problem.matrix, problem.types
            if method in self._NEEDS_BOUNDS:
                lo = m.min(axis=0)
                hi = m.max(axis=0)
                pad = np.where(hi > lo, 0.1 * (hi - lo), 1.0)
                ctor["bounds"] = np.column_stack([lo - pad, hi + pad])
            if method in self._NEEDS_REFPOINTS:
                ideal = np.where(t == 1, m.max(axis=0), m.min(axis=0))
                anti = np.where(t == 1, m.min(axis=0), m.max(axis=0))
                # RAFSI requires strictly distinct reference points
                same = np.isclose(ideal, anti)
                if np.any(same):
                    ideal = ideal + np.where(same, 1.0, 0.0)
                ctor["ideal"] = ideal
                ctor["anti_ideal"] = anti

            inst = cls(**ctor)
            pref = np.asarray(inst(m, problem.weights, t, **call), dtype=float).ravel()
            if pref.shape[0] != problem.n_alternatives:
                raise ValueError(f"got {pref.shape[0]} scores for {problem.n_alternatives} alternatives")
            return MethodResult(
                library=self.library,
                method=method,
                scores=pref,
                ranking=ranks_from_scores(pref, DIRECTION[method]),
                config=dict(config),
            )
        except Exception as exc:  # noqa: BLE001 - adapters must never crash the engine
            return self._fail(method, exc, dict(config))


# --------------------------------------------------------------------------- #
# pyDecision
# --------------------------------------------------------------------------- #
class PyDecisionAdapter(Adapter):
    """Adapter for pyDecision.

    Two library-specific hazards are handled here, and both would silently
    corrupt a comparison if ignored:

    1. Positional argument order is NOT consistent across methods --
       ``topsis_method(dataset, weights, criterion_type)`` but
       ``cocoso_method(dataset, criterion_type, weights)``. We therefore call
       every function by keyword only.
    2. Return conventions are NOT consistent either. ``topsis_method`` returns a
       plain vector in alternative order, while ``vikor_method`` returns
       (index, value) tables *sorted by value*. Reading column 1 positionally
       would assign scores to the wrong alternatives. ``_coerce`` detects an
       index column and scatters values back to alternative order.

    ``mabac_method`` accepts no ``weights`` argument at all, so user weights
    cannot be honoured. That is recorded as a semantic limitation
    (``weights_ignored``) rather than reported as a numerical divergence.
    """

    library = "pyDecision"

    _FN = {
        "ARAS": "aras_method",
        "COCOSO": "cocoso_method",
        "CODAS": "codas_method",
        "COPRAS": "copras_method",
        "EDAS": "edas_method",
        "MABAC": "mabac_method",
        "MAIRCA": "mairca_method",
        "MARCOS": "marcos_method",
        "MOORA": "moora_method",
        "OCRA": "ocra_method",
        "RAFSI": "rafsi_method",
        "SPOTIS": "spotis_method",
        "TOPSIS": "topsis_method",
        "VIKOR": "vikor_method",
        "WASPAS": "waspas_method",
    }
    #: for methods returning several arrays, which one carries the score
    _PICK = {"VIKOR": 2}  # (S, R, Q, sorted-Q) -> Q
    #: methods that do not accept user weights
    WEIGHTS_IGNORED = {"MABAC"}

    def __init__(self) -> None:
        import inspect

        import pyDecision.algorithm as pda

        self._pda = pda
        self._inspect = inspect
        try:
            from importlib.metadata import version as _v

            self.version = _v("pyDecision")
        except Exception:
            self.version = "unknown"

    def methods(self) -> list[str]:
        return [m for m, fn in self._FN.items() if hasattr(self._pda, fn)]

    def run(self, problem: Problem, method: str, **config: Any) -> MethodResult:
        cfg = dict(config)
        try:
            fn = getattr(self._pda, self._FN[method])
            params = set(self._inspect.signature(fn).parameters)
            m, t = problem.matrix, problem.types

            kw: dict[str, Any] = {"dataset": m.copy()}
            if "criterion_type" in params:
                kw["criterion_type"] = ["max" if x == 1 else "min" for x in t]
            if "weights" in params:
                kw["weights"] = problem.weights.copy()
            else:
                cfg["weights_ignored"] = True
            if "graph" in params:
                kw["graph"] = False
            if "verbose" in params:
                kw["verbose"] = False

            # required or semantically important extras
            if "lambda_value" in params:
                kw["lambda_value"] = config.get("lambda_value", 0.5)
            if "L" in params:
                kw["L"] = config.get("L", 0.5)
            if "lmbd" in params:
                kw["lmbd"] = config.get("lmbd", 0.02)
            if "strategy_coefficient" in params and config.get("v") is not None:
                kw["strategy_coefficient"] = config["v"]
            if "s_min" in params:
                lo, hi = m.min(axis=0), m.max(axis=0)
                pad = np.where(hi > lo, 0.1 * (hi - lo), 1.0)
                kw["s_min"] = lo - pad
                kw["s_max"] = hi + pad
            if "ideal" in params:
                ideal = np.where(t == 1, m.max(axis=0), m.min(axis=0))
                anti = np.where(t == 1, m.min(axis=0), m.max(axis=0))
                same = np.isclose(ideal, anti)
                if np.any(same):
                    ideal = ideal + np.where(same, 1.0, 0.0)
                kw["ideal"] = ideal
                kw["anti_ideal"] = anti

            out = fn(**kw)
            scores = self._coerce(out, problem.n_alternatives, method)
            return MethodResult(
                library=self.library,
                method=method,
                scores=scores,
                ranking=ranks_from_scores(scores, DIRECTION[method]),
                config=cfg,
            )
        except Exception as exc:  # noqa: BLE001
            return self._fail(method, exc, cfg)

    def _coerce(self, out: Any, n: int, method: str) -> np.ndarray:
        """Recover an (n,) score vector in ALTERNATIVE order."""
        if isinstance(out, (tuple, list)) and len(out) and not np.isscalar(out[0]):
            arrays = [np.asarray(o, dtype=float) for o in out]
            pick = self._PICK.get(method)
            if pick is not None and pick < len(arrays):
                return self._one(arrays[pick], n)
            for a in reversed(arrays):
                try:
                    return self._one(a, n)
                except ValueError:
                    continue
            raise ValueError(f"no usable array among {len(arrays)} returned")
        return self._one(np.asarray(out, dtype=float), n)

    @staticmethod
    def _one(arr: np.ndarray, n: int) -> np.ndarray:
        """Normalise a single returned array to (n,) in alternative order."""
        if arr.ndim == 1:
            if arr.shape[0] != n:
                raise ValueError(f"1-D output length {arr.shape[0]} != {n}")
            return arr
        if arr.ndim == 2 and arr.shape == (n, 2):
            idx = arr[:, 0]
            # a permutation of 1..n in column 0 means rows are sorted by value
            if np.array_equal(np.sort(idx), np.arange(1, n + 1, dtype=float)):
                scores = np.empty(n, dtype=float)
                scores[idx.astype(int) - 1] = arr[:, 1]
                return scores
            return arr[:, 1]
        raise ValueError(f"cannot coerce shape {arr.shape} to {n} scores")


# --------------------------------------------------------------------------- #
# scikit-criteria
# --------------------------------------------------------------------------- #
class SkcriteriaAdapter(Adapter):
    library = "scikit-criteria"

    _CLS = {
        "ARAS": ("aras", "ARAS"),
        "COCOSO": ("cocoso", "CoCoSo"),
        "CODAS": ("codas", "CODAS"),
        "COPRAS": ("copras", "COPRAS"),
        "EDAS": ("edas", "EDAS"),
        "MABAC": ("mabac", "MABAC"),
        "MOORA": ("moora", "RatioMOORA"),
        "OCRA": ("ocra", "OCRA"),
        "SPOTIS": ("spotis", "SPOTIS"),
        "TOPSIS": ("topsis", "TOPSIS"),
        "VIKOR": ("vikor", "VIKOR"),
        "WASPAS": ("waspas", "WASPAS"),
    }

    #: scikit-criteria aggregators do NOT normalise internally -- the caller
    #: builds the pipeline. The correct pipeline differs per method, and an
    #: incorrect one either raises or silently returns a different ranking.
    #: Each entry below is the pipeline that passes the dominance gate on
    #: mixed-criteria problems; it is recorded in MethodResult.config so that
    #: every reported number is reproducible.
    PIPELINE = {
        "COPRAS": {"invert": False, "matrix": "sum"},   # needs cost criteria natively
        "OCRA": {"invert": False, "matrix": "sum"},
        "EDAS": {"invert": False, "matrix": "sum"},
        "MOORA": {"invert": False, "matrix": "vector"},
        "SPOTIS": {"invert": False, "matrix": None},    # operates on raw values + bounds
        "VIKOR": {"invert": False, "matrix": None},     # normalises internally
        "TOPSIS": {"invert": True, "matrix": "vector"},  # Hwang & Yoon
        "ARAS": {"invert": True, "matrix": "sum"},
        "COCOSO": {"invert": True, "matrix": "sum"},
        "CODAS": {"invert": True, "matrix": "vector"},
        "MABAC": {"invert": True, "matrix": "minmax"},
        "WASPAS": {"invert": True, "matrix": "sum"},
    }

    def __init__(self) -> None:
        import skcriteria as skc
        from skcriteria.preprocessing import invert_objectives, scalers

        self._skc = skc
        self._inv = invert_objectives
        self._scalers = scalers
        try:
            from importlib.metadata import version as _v

            self.version = _v("scikit-criteria")
        except Exception:
            self.version = "unknown"

    def methods(self) -> list[str]:
        out = []
        for m, (mod, cls) in self._CLS.items():
            try:
                __import__(f"skcriteria.agg.{mod}", fromlist=[cls])
                out.append(m)
            except Exception:
                pass
        return out

    def run(self, problem: Problem, method: str, **config: Any) -> MethodResult:
        if method not in self._CLS:
            return MethodResult(
                library=self.library, method=method, scores=None, ranking=None,
                config=dict(config), error="Unsupported: not implemented in this library",
            )
        try:
            mod, clsname = self._CLS[method]
            agg_mod = __import__(f"skcriteria.agg.{mod}", fromlist=[clsname])
            cls = getattr(agg_mod, clsname)

            dm = self._skc.mkdm(
                problem.matrix,
                objectives=[max if x == 1 else min for x in problem.types],
                weights=problem.weights,
            )

            ctor: dict[str, Any] = {}
            if method == "VIKOR" and config.get("v") is not None:
                ctor["v"] = config["v"]

            spec = dict(self.PIPELINE.get(method, {"invert": True, "matrix": "vector"}))
            if "skc_invert" in config:
                spec["invert"] = config["skc_invert"]
            if "skc_scaling" in config:
                spec["matrix"] = config["skc_scaling"]

            rank = cls(**ctor).evaluate(self._prepare(dm, spec))

            cfg = dict(config)
            cfg["skc_pipeline"] = f"{'invert+' if spec['invert'] else ''}{spec['matrix'] or 'raw'}"
            ranking = np.asarray(rank.rank_, dtype=int).ravel()
            scores = self._extract_scores(rank, problem.n_alternatives)
            return MethodResult(
                library=self.library,
                method=method,
                scores=scores,
                ranking=ranking,  # rank_ is authoritative: 1 = best
                config=cfg,
            )
        except Exception as exc:  # noqa: BLE001
            return self._fail(method, exc, dict(config))

    def _prepare(self, dm, spec: dict):
        d = dm
        if spec.get("invert"):
            d = self._inv.InvertMinimize().transform(d)
        scaling = spec.get("matrix")
        if scaling == "vector":
            d = self._scalers.VectorScaler(target="matrix").transform(d)
        elif scaling == "sum":
            d = self._scalers.SumScaler(target="matrix").transform(d)
        elif scaling == "minmax":
            d = self._scalers.MinMaxScaler(target="matrix").transform(d)
        elif scaling == "max":
            d = self._scalers.MaxScaler(target="matrix").transform(d)
        return self._scalers.SumScaler(target="weights").transform(d)

    @staticmethod
    def _extract_scores(rank, n: int) -> np.ndarray | None:
        extra = getattr(rank, "e_", None)
        if extra is None:
            return None
        for key in ("similarity", "score", "q_k", "q", "Q", "assessment",
                    "ratio", "utility", "closeness", "appraisal"):
            v = getattr(extra, key, None)
            if v is not None:
                a = np.asarray(v, dtype=float).ravel()
                if a.shape == (n,):
                    return a
        return None


def available_adapters() -> list[Adapter]:
    """Instantiate every adapter whose library is importable."""
    out: list[Adapter] = []
    for cls in (PymcdmAdapter, PyDecisionAdapter, SkcriteriaAdapter):
        try:
            out.append(cls())
        except Exception:
            pass
    return out
