"""DoppelGANger baseline (prior work's generator; gretel-synthetics PyTorch implementation).

Trains on the same real windows as Diffusion-TS (split=train, optional scarcity subset), in chunks of epochs.
After each chunk, unconditional samples are compared with VAL windows (mean/std gap per channel in fixed
physical units, dT gap) and the best chunk is kept -> epoch selection on val.
With --fixed_epochs N the schedule is skipped and the model is trained for exactly N epochs (scarcity runs).

Output: <out>/<tag>_uncond.npz with X [ratio_max * n_real, 96, C] in physical units (same format as gen_synth.py).

Usage (env `dgan`):
  python train_dgan.py --npz <npz...> --tag dgan_full --out results/synth [--max_days 14] [--fixed_epochs 1200]
                       --chunk_epochs 200 --n_chunks 10 --sample_len 24
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../src")
from forecast import load_real, PHYS_RANGE  # noqa: E402
from gretel_synthetics.timeseries_dgan.dgan import DGAN  # noqa: E402
from gretel_synthetics.timeseries_dgan.config import DGANConfig  # noqa: E402


def val_score(fake, real, ch):
    rg = np.array([PHYS_RANGE[c][1] - PHYS_RANGE[c][0] for c in ch], np.float32)
    mg = np.abs(fake.mean((0, 1)) - real.mean((0, 1))) / rg
    sg = np.abs(fake.std((0, 1)) - real.std((0, 1))) / rg
    ti, to = ch.index("T_in"), ch.index("T_out")
    dtg = abs((fake[:, :, ti] - fake[:, :, to]).mean() - (real[:, :, ti] - real[:, :, to]).mean()) / 10.0
    return float(mg.sum() + sg.sum() + dtg), {"mean_gap": mg.tolist(), "std_gap": sg.tolist(), "dT_gap": float(dtg)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", nargs="+", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_days", type=int, default=None)
    ap.add_argument("--fixed_epochs", type=int, default=None)
    ap.add_argument("--chunk_epochs", type=int, default=200)
    ap.add_argument("--n_chunks", type=int, default=10)
    ap.add_argument("--sample_len", type=int, default=24)
    ap.add_argument("--ratio_max", type=int, default=2)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)

    Xtr, ch = load_real(a.npz, "train", a.max_days)
    Xval, _ = load_real(a.npz, "val")
    n_real, L, C = Xtr.shape
    print(f"[{a.tag}] train windows={n_real} val={len(Xval)} channels={ch}", flush=True)

    cfg = DGANConfig(max_sequence_len=L, sample_len=a.sample_len, batch_size=min(a.batch, n_real),
                     epochs=a.chunk_epochs if a.fixed_epochs is None else a.fixed_epochs,
                     apply_feature_scaling=True, apply_example_scaling=False,
                     generator_learning_rate=1e-4, discriminator_learning_rate=1e-4, cuda=torch.cuda.is_available())
    model = DGAN(cfg)

    best = None; history = []
    if a.fixed_epochs is not None:
        t0 = time.time(); model.train_numpy(features=Xtr.astype(np.float32))
        _, fake = model.generate_numpy(a.ratio_max * n_real)
        s, det = val_score(fake, Xval, ch)
        history.append({"epochs": a.fixed_epochs, "score": s, **det, "sec": round(time.time() - t0)})
        best = {"epochs": a.fixed_epochs, "score": s, "fake": fake}
        print(f"[{a.tag}] fixed {a.fixed_epochs} epochs -> val score {s:.4f} ({history[-1]['sec']}s)", flush=True)
    else:
        total = 0
        for k in range(a.n_chunks):
            t0 = time.time(); model.train_numpy(features=Xtr.astype(np.float32)); total += a.chunk_epochs
            _, fake = model.generate_numpy(a.ratio_max * n_real)
            s, det = val_score(fake, Xval, ch)
            history.append({"epochs": total, "score": s, **det, "sec": round(time.time() - t0)})
            print(f"[{a.tag}] epochs={total} val score={s:.4f} mean_gap={np.round(det['mean_gap'],3).tolist()} "
                  f"std_gap={np.round(det['std_gap'],3).tolist()} dT_gap={det['dT_gap']:.3f} ({history[-1]['sec']}s)", flush=True)
            if best is None or s < best["score"]:
                best = {"epochs": total, "score": s, "fake": fake}
        print(f"[{a.tag}] BEST_EPOCHS {best['epochs']} (val score {best['score']:.4f})", flush=True)

    fake = best["fake"].astype(np.float32)
    # clip to physical ranges (GAN output can overshoot)
    for i, c in enumerate(ch):
        fake[:, :, i] = np.clip(fake[:, :, i], *PHYS_RANGE[c])
    np.savez_compressed(os.path.join(a.out, f"{a.tag}_uncond.npz"), X=fake, channels=np.array(ch),
                        n_real_train=n_real, ratio_max=a.ratio_max, epochs=best["epochs"])
    json.dump({"tag": a.tag, "best_epochs": best["epochs"], "history": history, "sample_len": a.sample_len},
              open(os.path.join(a.out, f"{a.tag}_train.json"), "w"), indent=1)
    print(f"[{a.tag}] saved {fake.shape} T_in mean={fake[:,:,0].mean():.2f}  DGAN_OK", flush=True)


if __name__ == "__main__":
    main()
