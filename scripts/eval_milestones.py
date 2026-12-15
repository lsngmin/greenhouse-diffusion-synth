"""Milestone (epoch) selection for a trained Diffusion-TS model:
for each checkpoint, (a) conditional infill on VAL days -> T_in MAE vs real,
(b) unconditional samples -> distribution/structure gaps vs VAL windows.
Selects the milestone with the lowest conditional val MAE and writes a summary.

Usage (from Diffusion-TS dir, PYTHONPATH set):
  python eval_milestones.py --config <yaml> --name gh_winter --output <OUTPUT dir> --milestones 1 2 ... --gpu 0
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../src")
from gh_dataset import GreenhouseNpzDataset  # noqa: E402


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"command failed: {cmd[1:4]}")


def acf_within(X, k):
    x = X - X.mean(1, keepdims=True)
    return float((x[:, :-k] * x[:, k:]).mean() / (x * x).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--milestones", nargs="+", type=int, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--npz", nargs="+", required=True)
    ap.add_argument("--val_split", default="val")
    a = ap.parse_args()
    save_dir = os.path.join(a.output, a.name)
    keep = os.path.join(save_dir, "milestones"); os.makedirs(keep, exist_ok=True)

    ds_tr = GreenhouseNpzDataset(a.npz, split="train", window=96, period="train")
    ds_val = GreenhouseNpzDataset(a.npz, split=a.val_split, window=96, period="test", midnight_only=True, target_channels=("T_in",))
    real_val = ds_val.unnormalize(ds_val.samples)
    ch = ds_tr.channels; ti, to = ch.index("T_in"), ch.index("T_out")
    print(f"val windows (midnight): {real_val.shape}")

    results = {}
    for m in a.milestones:
        # (a) conditional infill on val
        run([sys.executable, "main.py", "--name", a.name, "--config_file", a.config, "--gpu", str(a.gpu),
             "--sample", "1", "--mode", "infill", "--milestone", str(m), "--output", a.output])
        src = os.path.join(save_dir, f"ddpm_infill_{a.name}.npy")
        cond = np.load(src) * ds_tr._rng + ds_tr.min
        shutil.copy(src, os.path.join(keep, f"infill_val_m{m}.npy"))
        n = min(len(cond), len(real_val))
        mae = float(np.abs(cond[:n, :, ti] - real_val[:n, :, ti]).mean())
        mae_dT = float(np.abs((cond[:n, :, ti] - cond[:n, :, to]) - (real_val[:n, :, ti] - real_val[:n, :, to])).mean())
        # (b) unconditional samples
        run([sys.executable, "main.py", "--name", a.name, "--config_file", a.config, "--gpu", str(a.gpu),
             "--sample", "0", "--milestone", str(m), "--output", a.output])
        src2 = os.path.join(save_dir, f"ddpm_fake_{a.name}.npy")
        fake = np.load(src2) * ds_tr._rng + ds_tr.min
        shutil.copy(src2, os.path.join(keep, f"fake_m{m}.npy"))
        mean_gap = float(np.abs(fake.mean((0, 1)) - real_val.mean((0, 1))).sum())
        std_gap = float(np.abs(fake.std((0, 1)) - real_val.std((0, 1))).sum())
        dT_fake, dT_real = fake[:, :, ti] - fake[:, :, to], real_val[:, :, ti] - real_val[:, :, to]
        r = {"cond_val_MAE_Tin": mae, "cond_val_MAE_dT": mae_dT,
             "uncond_mean_gap_sum": mean_gap, "uncond_std_gap_sum": std_gap,
             "dT_mean_fake": float(dT_fake.mean()), "dT_mean_real": float(dT_real.mean()),
             "dT_sd_fake": float(dT_fake.std()), "dT_sd_real": float(dT_real.std()),
             "acf48_Tin_fake": acf_within(fake[:, :, ti], 48), "acf48_Tin_real": acf_within(real_val[:, :, ti], 48),
             "acf1_Tin_fake": acf_within(fake[:, :, ti], 1), "acf1_Tin_real": acf_within(real_val[:, :, ti], 1)}
        results[m] = r
        print(f"[m{m}] cond MAE T_in={mae:.3f} dT={mae_dT:.3f} | uncond mean_gap={mean_gap:.2f} std_gap={std_gap:.2f} "
              f"dT {r['dT_mean_fake']:.2f}/{r['dT_mean_real']:.2f} acf48 {r['acf48_Tin_fake']:.2f}/{r['acf48_Tin_real']:.2f}", flush=True)

    best = min(results, key=lambda k: results[k]["cond_val_MAE_Tin"])
    out = {"best_milestone": best, "criterion": "cond_val_MAE_Tin", "results": results}
    json.dump(out, open(os.path.join(save_dir, "milestone_eval.json"), "w"), indent=2)
    print(f"BEST_MILESTONE {best} (val T_in MAE {results[best]['cond_val_MAE_Tin']:.3f})")


if __name__ == "__main__":
    main()
