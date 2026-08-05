"""Figure 4 for the paper. Reads results/reanalysis.json written by reanalysis.py.

Deliberately separate from make_figures.py, which imports pymcdm to recompute the
COPRAS reference formula for figure 3. Everything drawn here comes out of the
recorded JSON, so this figure regenerates from the shipped results alone, with no
MCDA library installed. That is the point: the re-analysis is auditable by a
reader who has the repository and nothing else.

    python experiments/make_reanalysis_figure.py
"""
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
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

from mcdaconform.metrics import kendall_tau  # noqa: E402

# Same palette as make_figures.py, so verdict colour means the same thing
# in figure 1 and figure 4.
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

# case_id -> the [S#] key used in the paper's "Sources re-analysed" table
SOURCE_KEY = {
    "zhang_entropy_ahp_topsis_2020": "S1",
    "pcm_material_selection_srp_2023": "S2",
    "vendor_medical_equipment_topsis_2023": "S3",
    "covid_wave4_copras_2022": "S4",
    "biodegradable_polymer_packaging_2023": "S5",
    "biomass_burkina_ahp_topsis_2023": "S6",
    "smartphone_topsis_normalization_2023": "S7",
}

data = json.loads((RES / "reanalysis.json").read_text(encoding="utf-8"))
rows = data["rows"]

fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.4, 4.9),
                             gridspec_kw={"width_ratios": [1.35, 1.0]})

# ------------------------------------------------------------------ panel A --
# One row per (case, method) pair: mean pairwise Kendall tau between the
# libraries, coloured by attributed verdict, with the two facts that decide
# whether the published conclusion survives shown as glyphs.
order = sorted(range(len(rows)), key=lambda i: rows[i]["mean_kendall_tau"])
y = np.arange(len(order))
labels, taus, colors = [], [], []
for k, i in enumerate(order):
    r = rows[i]
    labels.append(f'{SOURCE_KEY.get(r["case_id"], "?")} · {r["method"]}')
    taus.append(r["mean_kendall_tau"])
    colors.append(COLOR.get(r["verdict"], "#7F8C8D"))

ax.barh(y, taus, color=colors, edgecolor="white", linewidth=0.6, height=0.72)
ax.axvline(0, color="#333333", linewidth=0.8)
ax.axvline(1.0, color="#999999", linewidth=0.8, linestyle=":")
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=8)
ax.set_xlim(-0.35, 1.52)
ax.set_xticks([-0.25, 0, 0.25, 0.5, 0.75, 1.0])
ax.set_xlabel("mean pairwise Kendall $\\tau$ between libraries")
ax.set_title("Every published (case, method) pair re-analysed\n"
             f'{data["n_pairs"]} pairs from {data["n_cases"]} studies',
             fontsize=9.5)

# glyph columns: same winner, and whether any library reproduced the paper
for k, i in enumerate(order):
    r = rows[i]
    ax.text(1.16, k, "●" if r["same_winner"] else "○",
            ha="center", va="center", fontsize=9,
            color="#4C9F70" if r["same_winner"] else "#C0392B")
    if not r["published_ranking"]:
        mark, col = "–", "#999999"
    elif r["reproduces_published"]:
        mark, col = "✓", "#4C9F70"
    else:
        mark, col = "✗", "#C0392B"
    ax.text(1.38, k, mark, ha="center", va="center", fontsize=9, color=col)
ax.text(1.16, len(order) - 0.35, "same\nwinner", ha="center", va="bottom",
        fontsize=7.2, color="#333333")
ax.text(1.38, len(order) - 0.35, "repro-\nduces", ha="center", va="bottom",
        fontsize=7.2, color="#333333")

seen, handles = [], []
for v in ("AGREE", "EXPLAINED_VARIANT", "REPORTING_CONVENTION",
          "DEFECT", "UNEXPLAINED"):
    if any(r["verdict"] == v for r in rows) and v not in seen:
        seen.append(v)
        handles.append(Line2D([], [], marker="s", linestyle="none",
                              markersize=6, color=COLOR[v], label=LABEL[v]))
handles += [
    Line2D([], [], marker="o", linestyle="none", markersize=6, color="#4C9F70",
           label="all libraries pick the same winner"),
    Line2D([], [], marker="o", linestyle="none", markersize=6,
           markerfacecolor="none", markeredgecolor="#C0392B",
           label="winner is library-dependent"),
]

# ------------------------------------------------------------------ panel B --
# The COVID-19 case: the COPRAS defect on a real published matrix.
cov = next(r for r in rows if r["case_id"] == "covid_wave4_copras_2022")
pub = np.asarray(cov["published_ranking"], dtype=float)
COUNTRY = ["AT", "BE", "BG", "CZ", "FR", "DE", "IT", "RO", "RS", "SK", "ES", "CH"]
STYLE = {
    "pymcdm": ("#C0392B", "o", 44),
    "pyDecision": ("#4C9F70", "s", 30),
    "scikit-criteria": ("#2E86C1", "x", 42),
}
n = len(pub)
bx.plot([1, n], [1, n], color="#999999", linestyle=":", linewidth=1.0, zorder=1)
for lib, ranks in cov["rankings"].items():
    col, mk, sz = STYLE[lib]
    tau = kendall_tau(pub, np.asarray(ranks, dtype=float))
    bx.scatter(pub, ranks, c=col, marker=mk, s=sz, zorder=3,
               label=f"{lib}  ($\\tau$ = {tau:+.2f} vs paper)",
               linewidths=1.4 if mk == "x" else 0.6,
               edgecolors="white" if mk != "x" else col)

pm = np.asarray(cov["rankings"]["pymcdm"], dtype=float)
# label the two countries pymcdm displaces furthest from the published result
for idx in np.argsort(-np.abs(pub - pm))[:2]:
    idx = int(idx)
    bx.annotate(f"{COUNTRY[idx]}: {int(pub[idx])}→{int(pm[idx])}",
                (pub[idx], pm[idx]), textcoords="offset points",
                xytext=(9, 6), fontsize=7.5, color="#C0392B")

tau_pm_pyd = kendall_tau(np.asarray(cov["rankings"]["pymcdm"], dtype=float),
                         np.asarray(cov["rankings"]["pyDecision"], dtype=float))
bx.set_xlabel("rank reported by the published study [S4]  (1 = best)")
bx.set_ylabel("rank returned by the library  (1 = best)")
bx.set_title("The COPRAS defect on a real published matrix\n"
             "12 countries, 4 cost criteria and 1 benefit criterion",
             fontsize=9.5)
bx.set_xticks(range(1, n + 1, 2))
bx.set_yticks(range(1, n + 1, 2))
bx.set_xlim(n + 1.1, -0.1)          # inverted: rank 1 at the right
bx.set_ylim(n + 3.4, -0.1)          # extra room at the bottom for the legend
bx.legend(fontsize=7.4, loc="lower center", ncol=1, framealpha=0.95,
          title=f"pymcdm vs pyDecision: $\\tau$ = {tau_pm_pyd:+.2f}",
          title_fontsize=7.6)

fig.legend(handles=handles, fontsize=7.6, loc="lower center", ncol=4,
           framealpha=0.95, bbox_to_anchor=(0.5, -0.005))
plt.tight_layout(rect=(0, 0.10, 1, 1))
out = FIG / "fig4_published_reanalysis.png"
plt.savefig(out, dpi=200)
plt.close()

print(f"wrote {out.relative_to(ROOT)}  {out.stat().st_size // 1024} KB")
print(f"  panel A: {data['n_pairs']} pairs, "
      f"identical {data['identical_pct']}%, same winner {data['same_winner_pct']}%")
print(f"  panel B: covid COPRAS, pymcdm vs pyDecision tau = {tau_pm_pyd:+.3f}")
