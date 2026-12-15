# -*- coding: utf-8 -*-
"""Fig 3 (4.2): grouped bars of absolute MAE, real-duplicated baseline (hatched) vs real+synthetic."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np, os, sys
OUT = sys.argv[1] if len(sys.argv) > 1 else "results/figs"

for f in ["Malgun Gothic", "Noto Sans CJK KR", "NanumGothic"]:
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f; break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 9
plt.rcParams["hatch.linewidth"] = 0.6

# columns: PatchTST 2주, PatchTST 전체, GRU 2주, GRU 전체
rows = {"실제 데이터 복제": [2.10, 1.48, 2.35, 1.30],
        "실제 + 조건부 확산": [2.11, 1.42, 2.41, 1.25],
        "실제 + 무조건부 확산": [2.10, 1.36, 2.43, 1.22],
        "실제 + GAN": [2.23, 1.55, 2.69, 1.36]}
style = {"실제 데이터 복제": dict(color="white", edgecolor="0.15", hatch="////"),
         "실제 + 조건부 확산": dict(color="0.2", edgecolor="0.15"),
         "실제 + 무조건부 확산": dict(color="0.55", edgecolor="0.15"),
         "실제 + GAN": dict(color="0.85", edgecolor="0.15")}
panels = [("실제 데이터 2주", [0, 2]), ("실제 데이터 겨울 전체", [1, 3])]
models = ["PatchTST", "GRU"]

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
w = 0.19
for ax, (title, cols) in zip(axes, panels):
    x = np.arange(len(models))
    for k, (name, vals) in enumerate(rows.items()):
        v = [vals[c] for c in cols]
        b = ax.bar(x + (k - 1.5) * w, v, w, label=name, linewidth=0.8, **style[name])
        base = [rows["실제 데이터 복제"][c] for c in cols]
        for xi, vi, bi in zip(x + (k - 1.5) * w, v, base):
            if name != "실제 데이터 복제":
                ax.text(xi, vi + 0.02, "%+d%%" % round((vi / bi - 1) * 100), ha="center", va="bottom", fontsize=7)
            else:
                ax.text(xi, vi + 0.02, "%.2f" % vi, ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(models)
    ax.set_title(title, fontsize=9.5)
    lo = min(min(vals[c] for c in cols) for vals in rows.values())
    hi = max(max(vals[c] for c in cols) for vals in rows.values())
    ax.set_ylim(lo - 0.25, hi + 0.18)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="0.9", lw=0.6); ax.set_axisbelow(True)
axes[0].set_ylabel("MAE (°C)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, -0.03), fontsize=8)
fig.tight_layout(rect=(0, 0.08, 1, 1))
os.makedirs(OUT, exist_ok=True)
fig.savefig(OUT + "/fig3_addition.png", dpi=300, bbox_inches="tight")
print(OUT + "/fig3_addition.png")
