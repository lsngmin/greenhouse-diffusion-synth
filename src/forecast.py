"""Forecasting utility experiment: PatchTST and GRU predictors, TRTR / TSTR / TSRTR.

Sample construction (identical for real and synthetic L-step windows):
  input  = steps [0, look)  of all C channels
  target = channel `target` at steps look .. look+hor-1 ; metrics at +1h (4 steps), +3h (12), +6h (24)
Default look=72, hor=24 for 96-step windows (18 h lookback). For 336-step windows use --look 312.
Training uses stride-6h windows of the chosen set(s); testing uses all stride-6h TEST windows.
Normalization: fixed physical ranges per channel (PHYS_RANGE), identical across all conditions.

Usage:
  python forecast.py --real <npz...> --split train [--max_days N] [--synth file.npz --synth_ratio 1]
                     --model patchtst|gru --seeds 0 1 2 --out results.json --tag NAME [--look 72 --hor 24 --target T_in]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

# Fixed physical normalization ranges per channel (2026-09-11). Data-driven min/max broke down in scarcity
# subsets where VentSP is constant (range ~0.01 -> test values normalized to hundreds -> MAE 500 C).
PHYS_RANGE = {"T_in": (-10.0, 50.0), "T_out": (-10.0, 50.0), "RH_in": (0.0, 100.0), "RH_out": (0.0, 100.0),
              "Rad": (0.0, 1200.0), "Wind": (0.0, 100.0), "VentSP": (0.0, 40.0), "Window": (0.0, 100.0),
              "PIPE_TEMP": (0.0, 90.0), "HEAT_SP": (0.0, 40.0), "DEST": (0.0, 1.0), "HEATERS": (0.0, 1.0), "SHADE_SCREEN": (0.0, 100.0)}


# ------------------------------------------------------------------ data
def load_real(npz_paths, split, max_days=None, mask_key=None):
    Xs, starts = [], []
    for p in npz_paths:
        d = np.load(p)
        sel = d[mask_key].astype(bool) if mask_key else (d["split"].astype(str) == split)
        Xs.append(d["X"][sel]); starts.append(d["start"][sel])
        ch = [str(c) for c in d["channels"]]
    X, st = np.concatenate(Xs), np.concatenate(starts)
    o = np.argsort(st, kind="stable"); X, st = X[o], st[o]
    if max_days is not None:
        X = X[st < st.min() + np.int64(max_days) * 86_400_000_000_000]
    return X.astype(np.float32), ch


def load_synth(path, ratio, n_real):
    d = np.load(path)
    X = d["X"].astype(np.float32)
    if "day" in d.files:                      # conditional: k samples per window; rows are sample-major (all windows of sample 1, then sample 2, ...)
        k = int(d["k_per_day"]); per = len(X) // k
        X = X[: int(round(ratio * per))]      # ratio 0.5 -> half of the windows (sample 1), 2 -> samples 1-2
    else:                                     # unconditional: first ratio * n_real windows
        X = X[: int(round(ratio * n_real))]
    return X


class Norm:
    def __init__(self, X, channels=None, target_idx=0):
        self.ti = target_idx
        if channels is not None and all(c in PHYS_RANGE for c in channels):
            lo = np.array([PHYS_RANGE[c][0] for c in channels], np.float32); hi = np.array([PHYS_RANGE[c][1] for c in channels], np.float32)
            self.mn, self.rg = lo, hi - lo
        else:
            self.mn = X.min(axis=(0, 1)); rg = X.max(axis=(0, 1)) - self.mn; self.rg = np.where(rg > 1.0, rg, 1.0)
    def __call__(self, X): return ((X - self.mn) / self.rg).astype(np.float32)
    def inv_t(self, z): return z * self.rg[self.ti] + self.mn[self.ti]


def to_xy(Xn, look, hor, ti):
    return torch.from_numpy(Xn[:, :look, :]), torch.from_numpy(Xn[:, look:look + hor, ti])


# ------------------------------------------------------------------ models
class GRUNet(nn.Module):
    def __init__(self, c, look, hor, hidden=64, layers=2):
        super().__init__()
        self.gru = nn.GRU(c, hidden, layers, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden, hor)
    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1])


class PatchTST(nn.Module):
    """Compact channel-independent PatchTST (Nie et al., ICLR 2023): patching + Transformer encoder + flatten head."""
    def __init__(self, c, look, hor, patch=8, stride=4, d_model=64, heads=4, layers=3, dropout=0.1):
        super().__init__()
        self.c, self.patch, self.stride = c, patch, stride
        n_patch = (look - patch) // stride + 1
        self.embed = nn.Linear(patch, d_model)
        self.pos = nn.Parameter(torch.zeros(1, n_patch, d_model))
        enc = nn.TransformerEncoderLayer(d_model, heads, d_model * 2, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c * n_patch * d_model, hor))
    def forward(self, x):                      # x [B, L, C]
        B = x.shape[0]
        x = x.permute(0, 2, 1)
        p = x.unfold(2, self.patch, self.stride)
        z = self.embed(p).reshape(B * self.c, -1, self.embed.out_features) + self.pos
        z = self.encoder(z).reshape(B, self.c, -1, self.embed.out_features)
        return self.head(z)


class LSTMNet(nn.Module):
    """2-layer LSTM (as in the prior greenhouse study), hidden 64."""
    def __init__(self, c, look, hor, hidden=64, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(c, hidden, layers, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden, hor)
    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.head(h[-1])


class CNNNet(nn.Module):
    """1D-CNN: two conv blocks + fully connected head (prior-study style)."""
    def __init__(self, c, look, hor, ch=32, k=5):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(c, ch, k, padding=k // 2), nn.ReLU(), nn.MaxPool1d(2),
                                 nn.Conv1d(ch, ch * 2, k, padding=k // 2), nn.ReLU(), nn.MaxPool1d(2), nn.Flatten())
        with torch.no_grad():
            n = self.net(torch.zeros(1, c, look)).shape[1]
        self.head = nn.Sequential(nn.Linear(n, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, hor))
    def forward(self, x):                      # x [B, L, C]
        return self.head(self.net(x.permute(0, 2, 1)))


def build(model, c, look, hor):
    return {"patchtst": PatchTST, "gru": GRUNet, "lstm": LSTMNet, "cnn": CNNNet}[model](c, look, hor)


# ------------------------------------------------------------------ train / eval
def _fit(net, xtr, ytr, epochs, lr, device, batch=64):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n = len(xtr); steps = max(1, math.ceil(n / batch))
    for ep in range(epochs):
        net.train(); perm = torch.randperm(n)
        for i in range(steps):
            idx = perm[i * batch:(i + 1) * batch]
            xb, yb = xtr[idx].to(device), ytr[idx].to(device)
            loss = nn.functional.mse_loss(net(xb), yb)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        sch.step()


def train_eval(model_name, Xtr, Xte, seed, epochs, device, channels, ti, look, hor, batch=64, lr=1e-3,
               Xpre=None, ft_epochs=20, ft_lr=1e-4):
    """Xpre given -> pretrain on Xpre (synthetic) for `epochs`, then fine-tune on Xtr (real) for `ft_epochs` at `ft_lr`
    (prior-study strategy 'synthetic pretraining -> real fine-tuning')."""
    torch.manual_seed(seed); np.random.seed(seed)
    norm = Norm(Xtr, channels, ti)
    xtr, ytr = to_xy(norm(Xtr), look, hor, ti); xte, yte = to_xy(norm(Xte), look, hor, ti)
    net = build(model_name, Xtr.shape[2], look, hor).to(device)
    if Xpre is not None:
        xpre, ypre = to_xy(norm(Xpre), look, hor, ti)
        _fit(net, xpre, ypre, epochs, lr, device, batch)
        _fit(net, xtr, ytr, ft_epochs, ft_lr, device, batch)
    else:
        _fit(net, xtr, ytr, epochs, lr, device, batch)
    net.eval(); preds = []
    with torch.no_grad():
        for i in range(0, len(xte), 512):
            preds.append(net(xte[i:i + 512].to(device)).cpu())
    P = norm.inv_t(torch.cat(preds).numpy()); Y = norm.inv_t(yte.numpy())
    out = {}
    for h, j in {"1h": 3, "3h": 11, "6h": min(23, hor - 1)}.items():
        e = P[:, j] - Y[:, j]
        out[f"MAE_{h}"] = float(np.abs(e).mean()); out[f"RMSE_{h}"] = float(np.sqrt((e ** 2).mean()))
    out["MAE_all"] = float(np.abs(P - Y).mean())
    out["MAE_steps"] = np.abs(P - Y).mean(0).tolist()  # per-step MAE over the 24-step horizon
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", nargs="+", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--mask_key", default=None)
    ap.add_argument("--max_days", type=int, default=None)
    ap.add_argument("--synth", default=None)
    ap.add_argument("--synth_ratio", type=float, default=1.0)
    ap.add_argument("--no_real", action="store_true", help="TSTR: train on synthetic only")
    ap.add_argument("--real_repeat", type=int, default=1, help="control: replicate the real training set N times (same sample count as adding synthetic, no new content)")
    ap.add_argument("--pretrain_ft", action="store_true", help="pretrain on synthetic, then fine-tune on real (prior-study strategy)")
    ap.add_argument("--ft_epochs", type=int, default=20)
    ap.add_argument("--model", choices=["patchtst", "gru", "lstm", "cnn"], required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=None, help="fix the total number of optimizer steps (overrides --epochs; equal compute across data sizes)")
    ap.add_argument("--look", type=int, default=72)
    ap.add_argument("--hor", type=int, default=24)
    ap.add_argument("--target", default="T_in")
    ap.add_argument("--eval_split", default="test", help="split used for evaluation (test | val) — val is used only to choose the training budget")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    Xtr_real, ch = load_real(a.real, a.split, a.max_days, a.mask_key)
    Xte, _ = load_real(a.real, a.eval_split)
    ti = ch.index(a.target)
    assert Xtr_real.shape[1] >= a.look + a.hor, f"window {Xtr_real.shape[1]} < look+hor {a.look + a.hor}"
    n_real = len(Xtr_real)
    parts, desc, Xpre = [], [], None
    if a.pretrain_ft:
        assert a.synth, "--pretrain_ft needs --synth"
        Xpre = load_synth(a.synth, a.synth_ratio, n_real); Xtr = Xtr_real
        desc.append(f"pretrain synth={len(Xpre)}({os.path.basename(a.synth)} x{a.synth_ratio}) -> finetune real={n_real} ({a.ft_epochs} ep)")
    else:
        if not a.no_real:
            for _ in range(a.real_repeat): parts.append(Xtr_real)
            desc.append(f"real={n_real}" + (f" x{a.real_repeat}" if a.real_repeat > 1 else ""))
        if a.synth:
            Xs = load_synth(a.synth, a.synth_ratio, n_real); parts.append(Xs); desc.append(f"synth={len(Xs)}({os.path.basename(a.synth)} x{a.synth_ratio})")
        Xtr = np.concatenate(parts)
    if a.steps:
        a.epochs = max(1, round(a.steps / math.ceil(len(Xtr) / 64)))
    print(f"[{a.tag}] model={a.model} target={a.target} look={a.look} train: {' + '.join(desc)} -> {len(Xtr)} windows | test={len(Xte)}", flush=True)

    runs = []
    for s in a.seeds:
        t0 = time.time(); r = train_eval(a.model, Xtr, Xte, s, a.epochs, device, ch, ti, a.look, a.hor, Xpre=Xpre, ft_epochs=a.ft_epochs); r["seed"] = s; r["sec"] = round(time.time() - t0, 1)
        runs.append(r); print(f"  seed {s}: " + " ".join(f"{k}={v:.3f}" for k, v in r.items() if k.startswith("MAE") and not isinstance(v, list)) + f" ({r['sec']}s)", flush=True)
    agg = {k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs]))}
           for k in runs[0] if k not in ("seed", "sec") and not isinstance(runs[0][k], list)}
    rec = {"tag": a.tag, "model": a.model, "target": a.target, "look": a.look, "hor": a.hor, "split": a.split, "max_days": a.max_days,
           "synth": a.synth, "synth_ratio": a.synth_ratio, "no_real": a.no_real, "pretrain_ft": a.pretrain_ft, "n_train": int(len(Xtr)), "n_real": n_real,
           "n_test": int(len(Xte)), "epochs": a.epochs, "steps": a.steps, "real_repeat": a.real_repeat, "eval_split": a.eval_split, "runs": runs, "agg": agg}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    all_ = json.load(open(a.out)) if os.path.exists(a.out) else []
    all_ = [x for x in all_ if x["tag"] != a.tag] + [rec]
    json.dump(all_, open(a.out, "w"), indent=1)
    print(f"[{a.tag}] MAE 1h/3h/6h = {agg['MAE_1h']['mean']:.3f}±{agg['MAE_1h']['std']:.3f} / "
          f"{agg['MAE_3h']['mean']:.3f}±{agg['MAE_3h']['std']:.3f} / {agg['MAE_6h']['mean']:.3f}±{agg['MAE_6h']['std']:.3f}  FORECAST_OK")


if __name__ == "__main__":
    main()
