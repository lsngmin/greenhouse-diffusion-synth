"""Fidelity (5.1) and discriminative score (5.2) for synthetic window sets vs real windows.

5.1 [core]: per-channel descriptive stats (mean, std, quartiles, skew, kurtosis) real vs synthetic,
            cross-correlation matrices + Frobenius gap, within-window ACF of T_in (lags 1..48),
            dT = T_in - T_out distribution (mean/sd/quantiles), Rad->T_in lag of max cross-corr.
5.2 [core]: post-hoc 2-layer GRU classifier real-vs-synthetic, |acc - 0.5| on held-out 30%, 3 seeds.

Usage:
  python eval_fidelity.py --real <npz...> --split train [--max_days N] --synth <file.npz> --ratio 1 --tag NAME --out results.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../src")
from forecast import load_real, load_synth, Norm  # noqa: E402


def desc(X):
    f = X.reshape(-1, X.shape[-1])
    q = np.percentile(f, [25, 50, 75], axis=0)
    m, s = f.mean(0), f.std(0)
    z = (f - m) / np.where(s > 0, s, 1)
    return {"mean": m.tolist(), "std": s.tolist(), "q25": q[0].tolist(), "median": q[1].tolist(), "q75": q[2].tolist(),
            "skew": (z ** 3).mean(0).tolist(), "kurt": ((z ** 4).mean(0) - 3).tolist()}


def corr_matrix(X):
    f = X.reshape(-1, X.shape[-1])
    c = np.corrcoef(f.T)
    return np.nan_to_num(c, nan=0.0)  # constant channels (e.g. VentSP in scarcity subsets) -> 0 instead of NaN


def acf_within(x, k):
    x = x - x.mean(1, keepdims=True)
    return float((x[:, :-k] * x[:, k:]).mean() / (x * x).mean())


def xcorr_lag(X, i, j, max_lag=16):
    a, b = X[:, :, i], X[:, :, j]
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    out = {}
    for k in range(0, max_lag + 1, 2):
        num = (a[:, :a.shape[1] - k] * b[:, k:]).mean()
        den = np.sqrt((a ** 2).mean() * (b ** 2).mean())
        out[k] = float(num / den)
    best = max(out, key=out.get)
    return best, out[best]


class Disc(nn.Module):
    def __init__(self, c, h=32):
        super().__init__(); self.gru = nn.GRU(c, h, 2, batch_first=True); self.fc = nn.Linear(h, 1)
    def forward(self, x):
        _, hh = self.gru(x); return self.fc(hh[-1]).squeeze(-1)


def discriminative_score(real, fake, seed, channels, epochs=20, device="cuda"):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    n = min(len(real), len(fake))
    r = real[rng.permutation(len(real))[:n]]; f = fake[rng.permutation(len(fake))[:n]]
    X = np.concatenate([r, f]); y = np.concatenate([np.ones(n), np.zeros(n)]).astype(np.float32)
    X = Norm(X, channels)(X)  # fixed physical ranges: a near-constant channel cannot become a trivial giveaway
    idx = rng.permutation(len(X)); cut = int(0.7 * len(X)); tr, te = idx[:cut], idx[cut:]
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    net = Disc(X.shape[2]).to(device); opt = torch.optim.Adam(net.parameters(), 1e-3)
    for ep in range(epochs):
        net.train(); p = rng.permutation(tr)
        for i in range(0, len(p), 64):
            b = p[i:i + 64]; loss = nn.functional.binary_cross_entropy_with_logits(net(Xt[b].to(device)), yt[b].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        acc = ((net(Xt[te].to(device)) > 0).float().cpu().numpy() == y[te]).mean()
    return float(abs(acc - 0.5)), float(acc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", nargs="+", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--max_days", type=int, default=None)
    ap.add_argument("--synth", required=True)
    ap.add_argument("--ratio", type=float, default=1.0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    real, ch = load_real(a.real, a.split, a.max_days)
    fake = load_synth(a.synth, a.ratio, len(real))
    ti, to, ra = ch.index("T_in"), ch.index("T_out"), ch.index("Rad")
    rec = {"tag": a.tag, "synth": a.synth, "ratio": a.ratio, "n_real": int(len(real)), "n_fake": int(len(fake)), "channels": ch}
    rec["desc_real"], rec["desc_fake"] = desc(real), desc(fake)
    cr, cf = corr_matrix(real), corr_matrix(fake)
    rec["corr_real"], rec["corr_fake"] = cr.tolist(), cf.tolist()
    rec["corr_frobenius_gap"] = float(np.linalg.norm(cr - cf))
    rec["acf_Tin_real"] = {k: acf_within(real[:, :, ti], k) for k in (1, 4, 12, 24, 48)}
    rec["acf_Tin_fake"] = {k: acf_within(fake[:, :, ti], k) for k in (1, 4, 12, 24, 48)}
    dr, df = real[:, :, ti] - real[:, :, to], fake[:, :, ti] - fake[:, :, to]
    rec["dT_real"] = {"mean": float(dr.mean()), "sd": float(dr.std()), "q10": float(np.percentile(dr, 10)), "q90": float(np.percentile(dr, 90))}
    rec["dT_fake"] = {"mean": float(df.mean()), "sd": float(df.std()), "q10": float(np.percentile(df, 10)), "q90": float(np.percentile(df, 90))}
    rec["rad_to_Tin_lag_real"], rec["rad_to_Tin_lag_fake"] = xcorr_lag(real, ra, ti), xcorr_lag(fake, ra, ti)
    ds = [discriminative_score(real, fake, s, ch, device=device) for s in a.seeds]
    rec["disc_score"] = {"mean": float(np.mean([d[0] for d in ds])), "std": float(np.std([d[0] for d in ds])), "acc": [d[1] for d in ds]}
    print(f"[{a.tag}] n_real={len(real)} n_fake={len(fake)} | corr gap={rec['corr_frobenius_gap']:.3f} | "
          f"ACF48 {rec['acf_Tin_real'][48]:.2f}/{rec['acf_Tin_fake'][48]:.2f} | dT mean {rec['dT_real']['mean']:.2f}/{rec['dT_fake']['mean']:.2f} "
          f"sd {rec['dT_real']['sd']:.2f}/{rec['dT_fake']['sd']:.2f} | Rad->Tin lag {rec['rad_to_Tin_lag_real'][0]}/{rec['rad_to_Tin_lag_fake'][0]} | "
          f"disc {rec['disc_score']['mean']:.3f}±{rec['disc_score']['std']:.3f}  FID_OK")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    all_ = json.load(open(a.out)) if os.path.exists(a.out) else []
    json.dump([x for x in all_ if x["tag"] != a.tag] + [rec], open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
