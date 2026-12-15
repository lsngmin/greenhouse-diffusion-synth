"""Fig. 4 (4.3): (a) within-day autocorrelation of indoor temperature, (b) distribution of indoor-outdoor temperature difference.
Real (full-winter train) vs Diffusion uncond./cond. vs GAN. Grayscale-safe, optional Korean labels."""
import argparse, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../src")
from forecast import load_real, load_synth
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/figs/fig4_fidelity.png"); ap.add_argument("--ko", action="store_true")
a = ap.parse_args()
if a.ko:
    import matplotlib.font_manager as fm
    names = {f.name for f in fm.fontManager.ttflist}
    for cand in ["Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"]:
        if cand in names: plt.rcParams["font.family"] = cand; break
    plt.rcParams["axes.unicode_minus"] = False
R = os.path.dirname(os.path.abspath(__file__)) + "/.."
npz = [f"{R}/data/processed/cartagena_comp{i}.npz" for i in range(3)]
real, ch = load_real(npz, "train"); ti, to = ch.index("T_in"), ch.index("T_out")
sets = [("실제 데이터" if a.ko else "real", real, "-", "black", 2.2),
        ("확산 무조건부" if a.ko else "Diffusion uncond.", load_synth(f"{R}/results/synth/dts_full_uncond.npz", 1.0, len(real)), "--", "black", 1.4),
        ("확산 조건부" if a.ko else "Diffusion cond.", load_synth(f"{R}/results/synth/dts_full_cond.npz", 1.0, len(real)), ":", "black", 1.6),
        ("GAN", load_synth(f"{R}/results/synth/dgan_full_uncond.npz", 1.0, len(real)), "-.", "#7a7a7a", 1.4)]
def kde(x, grid):
    x = np.asarray(x, np.float64).ravel()
    if len(x) > 20000: x = np.random.default_rng(0).choice(x, 20000, replace=False)
    bw = 1.06 * x.std() * len(x) ** (-0.2); d = (grid[:, None] - x[None, :]) / bw
    return np.exp(-0.5 * d * d).sum(1) / (len(x) * bw * np.sqrt(2 * np.pi))
def acf(x, max_lag=48):
    x = x - x.mean(1, keepdims=True); den = (x * x).mean()
    return np.array([1.0] + [(x[:, :-k] * x[:, k:]).mean() / den for k in range(1, max_lag + 1)])
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3))
lags_h = np.arange(49) * 0.25
for lab, X, ls, c, lw in sets:
    axes[0].plot(lags_h, acf(X[:, :, ti]), ls, color=c, lw=lw, label=lab)
axes[0].set_xlabel("시차 (시간)" if a.ko else "lag (h)"); axes[0].set_ylabel("실내온도 자기상관" if a.ko else "autocorrelation of indoor temperature")
axes[0].set_xticks([0, 3, 6, 9, 12]); axes[0].grid(alpha=.3); axes[0].set_title("(a)", loc="left", fontsize=10)
dr = (real[:, :, ti] - real[:, :, to]).ravel(); grid = np.linspace(np.percentile(dr, 0.5), np.percentile(dr, 99.5), 240)
for lab, X, ls, c, lw in sets:
    d = X[:, :, ti] - X[:, :, to]
    axes[1].plot(grid, kde(d, grid), ls, color=c, lw=lw, label=lab)
axes[1].set_xlabel("실내온도 − 외부온도 (°C)" if a.ko else "indoor − outdoor temperature (°C)"); axes[1].set_ylabel("밀도" if a.ko else "density")
axes[1].set_yticks([]); axes[1].grid(alpha=.3); axes[1].set_title("(b)", loc="left", fontsize=10); axes[1].legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(a.out, dpi=200); print("saved", a.out)
