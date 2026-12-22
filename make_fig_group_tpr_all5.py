"""Group TPR figure with all five configurations A-E.
Run:  python3 make_fig_group_tpr_all5.py   -> results/fig_group_tpr_all5.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
SURFACE, TEXT, TEXT2, GRID = "#1f2a26", "#efefef", "#a9b5b0", "#3d4b46"
SERIES = ["#c9a0ff", "#338ced", "#e8b400", "#e76624", "#00a888"]
MARKERS = ["v", "o", "^", "s", "D"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13,
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": GRID, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
})

exp = json.loads((RESULTS / "experiment_results.json").read_text())
labels = exp["labels"]
shown = list(labels)  # A..E
first = exp["test"][shown[0]]
groups = [("tpr_by_sex", g) for g in first["tpr_by_sex"]] + \
         [("tpr_by_race", g) for g in first["tpr_by_race"]]

fig, ax = plt.subplots(figsize=(10, 6.6))
y = np.arange(len(groups))[::-1].astype(float)
y[:2] += 0.6
offsets = np.linspace(0.32, -0.32, len(shown))
for s, c in enumerate(shown):
    m = exp["test"][c]
    tprs = [m[t][g]["tpr"] for t, g in groups]
    ax.scatter(tprs, y + offsets[s], s=70, color=SERIES[s], marker=MARKERS[s],
               edgecolors=SURFACE, linewidths=1.2, zorder=3,
               label=f"{labels[c]}  (EOD sex {m['eod_sex']:.2f}, race {m['eod_race']:.2f})")
ax.set_yticks(y, [f"{g}  (positives={first[t][g]['positives']})" for t, g in groups])
ax.set_xlim(-0.04, 1.04)
ax.set_xlabel("True positive rate on the held-out test set")
ax.grid(axis="y", visible=False)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.11), ncol=1, fontsize=12)
fig.tight_layout()
fig.savefig(RESULTS / "fig_group_tpr_all5.png", dpi=200)
print("saved results/fig_group_tpr_all5.png")
