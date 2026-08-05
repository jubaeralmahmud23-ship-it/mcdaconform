"""Figures for the paper. Reads results/results.json written by run_experiment.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

# matplotlib's Path.__deepcopy__ recurses deeply on Python 3.14
sys.setrecursionlimit(100000)
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

data = json.loads((RES / "results.json").read_text(encoding="utf-8"))
summ = data["summary"]
outcomes = data["report"]["outcomes"]

ORDER = ["AGREE", "EXPLAINED_VARIANT", "REPORTING_CONVENTION",
         "SEMANTIC_LIMITATION", "DEFECT", "UNEXPLAINED"]
COLOR = {
    "AGREE": "#4C9F70",
    "EXPLAINED_VARIANT": "#8FBF6F",
    "REPORTING_CONVENTION": "#E3C567",
    "SEMANTIC_LIMITATION": "#E08E45",
    "DEFECT": "#C0392B",
    "UNEXPLAINED": "#7F8C8D",
}
LABEL = {
    "AGREE": "Agree",
    "EXPLAINED_VARIANT": "Explained variant",
    "REPORTING_CONVENTION": "Reporting convention",
    "SEMANTIC_LIMITATION": "Semantic limitation",
    "DEFECT": "Defect",
    "UNEXPLAINED": "Unexplained",
}

# ---------------------------------------------------------------- figure 1 --
per = summ["per_method"]
methods = sorted(per, key=lambda m: -per[m]["verdicts"].get("AGREE", 0) / per[m]["n"])
fig, ax = plt.subplots(figsize=(9.2, 4.6))
bottom = np.zeros(len(methods))
for v in ORDER:
    vals = np.array([100 * per[m]["verdicts"].get(v, 0) / per[m]["n"] for m in methods])
    ax.bar(methods, vals, bottom=bottom, color=COLOR[v], label=LABEL[v],
           edgecolor="white", linewidth=0.6)
    bottom += vals
ax.set_ylabel("share of pairwise comparisons (%)")
ax.set_xlabel("MCDA method")
ax.set_title("Cross-implementation agreement and attributed causes of divergence\n"
             f"{summ['comparisons']:,} pairwise comparisons, 3 libraries, 463 problems")
ax.set_ylim(0, 100)
ax.legend(ncol=3, fontsize=8, loc="lower left", framealpha=0.95)
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(FIG / "fig1_agreement_by_method.png", dpi=200)
plt.close()

# ---------------------------------------------------------------- figure 2 --
pairs = sorted({(o["library_a"], o["library_b"]) for o in outcomes})
grid = np.full((len(methods), len(pairs)), np.nan)
for i, m in enumerate(methods):
    for j, pr in enumerate(pairs):
        sel = [o for o in outcomes
               if o["method"] == m and (o["library_a"], o["library_b"]) == pr]
        if sel:
            grid[i, j] = 100 * sum(o["identical"] for o in sel) / len(sel)
fig, ax = plt.subplots(figsize=(6.4, 5.6))
im = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(len(pairs)))
ax.set_xticklabels([f"{a}\nvs {b}" for a, b in pairs], fontsize=8)
ax.set_yticks(range(len(methods)))
ax.set_yticklabels(methods, fontsize=8)
for i in range(len(methods)):
    for j in range(len(pairs)):
        if not np.isnan(grid[i, j]):
            ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center",
                    fontsize=7.5,
                    color="black" if 25 < grid[i, j] < 85 else "white")
ax.set_title("Identical rankings (%) by method and library pair", fontsize=10)
fig.colorbar(im, ax=ax, label="% identical")
plt.tight_layout()
plt.savefig(FIG / "fig2_agreement_heatmap.png", dpi=200)
plt.close()

# ---------------------------------------------------------------- figure 3 --
sys.path.insert(0, str(ROOT / "src"))
from mcdaconform.properties import _dominant_problem  # noqa: E402

def copras_ref(M, w, t):
    N = M / M.sum(axis=0)
    D = N * w
    Sp = D[:, t == 1].sum(axis=1)
    Sm = D[:, t == -1].sum(axis=1)
    smin = Sm.min()
    return Sp + (smin * Sm.sum()) / (Sm * np.sum(smin / Sm))

import pymcdm.methods as pmm  # noqa: E402

p, _ = _dominant_problem(seed=0)
ref = copras_ref(p.matrix, p.weights, p.types)
ref = ref / ref.max()
got = np.asarray(pmm.COPRAS()(p.matrix, p.weights, p.types), dtype=float)
N = p.matrix / p.matrix.sum(axis=0)
D = N * p.weights
Sm = D[:, p.types == -1].sum(axis=1)

x = np.arange(len(ref))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.9))
w = 0.38
a1.bar(x - w / 2, ref, w, label="published formula", color="#4C9F70")
a1.bar(x + w / 2, got, w, label="pymcdm 1.4.0", color="#C0392B")
a1.set_xticks(x)
a1.set_xticklabels([f"A{i+1}" for i in x])
a1.set_ylabel("COPRAS utility $Q_i$ (normalised)")
a1.set_title("A1 strictly dominates on every criterion", fontsize=9.5)
a1.set_ylim(0, 1.22)
a1.text(0, ref[0] + 0.04, "A1 should win", ha="center", fontsize=8, color="#4C9F70")
a1.text(1 + w / 2, got[1] + 0.04, "pymcdm ranks\nA2 first", ha="center",
        fontsize=8, color="#C0392B")
a1.legend(fontsize=8, loc="upper right")

a2.scatter(Sm, got, c="#C0392B", label="pymcdm $Q_i$", zorder=3)
a2.scatter(Sm, ref, c="#4C9F70", label="published $Q_i$", zorder=3)
for xi, yi, lab in zip(Sm, got, [f"A{i+1}" for i in x]):
    a2.text(xi, yi + 0.02, lab, fontsize=7.5, ha="center")
a2.set_xlabel("cost-criteria sum $S_{-i}$  (lower is better)")
a2.set_ylabel("utility $Q_i$")
a2.set_title("pymcdm rewards high cost: $Q$ increases with $S_-$", fontsize=9.5)
a2.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "fig3_copras_defect.png", dpi=200)
plt.close()

print("wrote:")
for f in sorted(FIG.glob("*.png")):
    print(" ", f.relative_to(ROOT), f"{f.stat().st_size//1024} KB")
