# -*- coding: utf-8 -*-
"""Fig. 2: MAE change of synthetic-only training relative to real-only training (values of Table 4)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np, os, sys
OUT = sys.argv[1] if len(sys.argv) > 1 else "results/figs"

for f in ["Malgun Gothic", "Noto Sans CJK KR", "NanumGothic"]:
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f; break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 9

conds = ["PatchTST\n2주", "PatchTST\n전체", "GRU\n2주", "GRU\n전체"]
real = np.array([2.06, 1.48, 2.34, 1.30])
syn = {"조건부 확산": np.array([2.15, 1.39, 2.47, 1.24]),
       "무조건부 확산": np.array([2.17, 1.48, 2.53, 1.28]),
       "GAN": np.array([4.22, 1.92, 4.14, 1.69])}
styles = [dict(ls="-", marker="o", color="0.1"),
          dict(ls="--", marker="s", color="0.4"),
          dict(ls=":", marker="^", color="0.6")]
os.makedirs(OUT, exist_ok=True)

cstyles = [dict(ls="-", marker="o", color="0.1"), dict(ls="-", marker="o", color="0.6"),
           dict(ls="--", marker="s", color="0.1"), dict(ls="--", marker="s", color="0.6")]

# lollipop on a log ratio axis, band = +/-5%
fig, ax = plt.subplots(figsize=(6.4, 2.9))
names = list(syn.keys()); n = len(conds); gap = 0.22
ax.axvspan(0.95, 1.05, color="0.88", zorder=0); ax.axvline(1, color="0.15", lw=1.2)
ypos = []
for j, name in enumerate(names):
    for i in range(n):
        y = j * (n + 1) + i
        rr = syn[name][i] / real[i]
        ax.plot([1, rr], [y, y], color="0.15", lw=1.2, zorder=2)
        ax.plot(rr, y, marker=cstyles[i]["marker"], ms=6, color=cstyles[i]["color"],
                mfc=cstyles[i]["color"], mew=1.3, zorder=3)
        ax.text(rr * (1.03 if rr >= 1 else 0.97), y, "%+d%%" % round((rr - 1) * 100),
                va="center", ha="left" if rr >= 1 else "right", fontsize=7.5)
    ypos.append(j * (n + 1) + (n - 1) / 2)
ax.set_xscale("log"); ax.set_xlim(0.85, 2.4)
ax.set_xticks([0.9, 1.0, 1.2, 1.5, 2.0]); ax.set_xticklabels(["−10%", "0%", "+20%", "+50%", "+100%"])
ax.set_yticks(ypos); ax.set_yticklabels(names); ax.invert_yaxis()
for j in range(1, len(names)): ax.axhline(j * (n + 1) - 1, color="0.8", lw=0.6)
ax.set_xlabel("실제 데이터 학습 대비 MAE 변화율")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
h = [Line2D([], [], marker=cstyles[i]["marker"], ls="", color=cstyles[i]["color"],
            mfc=cstyles[i]["color"], mew=1.3, ms=6,
            label=conds[i].replace("\n", " ")) for i in range(n)]
h.append(Patch(facecolor="0.88", label="대체 가능성 판단 기준 (±5%)"))
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, fontsize=8, ncol=5)
fig.tight_layout(); fig.savefig(OUT + "/fig2_substitution.png", dpi=300, bbox_inches="tight")
print("done")
