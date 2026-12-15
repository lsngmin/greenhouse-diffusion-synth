"""Generate synthetic window sets from a trained Diffusion-TS checkpoint.

Outputs (physical units, [N, 96, C], same channel order as the npz):
  <out>/<tag>_uncond.npz : unconditional samples, N = ratio_max * n_real_train
  <out>/<tag>_cond.npz   : conditional samples (exogenous channels fixed to TRAIN-split real days,
                           T_in generated), k = ratio_max samples per real day.  'day' index saved for
                           ratio sub-selection (ratio 1x = first sample per day, 2x = first two ...).
Only TRAIN-split weather is ever used as a condition (never val/test) -> no test leakage.

Usage (from Diffusion-TS dir, PYTHONPATH=<DTS>:<code/src>):
  python gen_synth.py --config <yaml> --name <name> --output <OUTPUT dir> --milestone 5 --tag dts_full \
      --npz <npz...> --out <dir> --ratio_max 2 [--max_days 14] [--sampling_steps 500]
"""
import argparse
import os
import sys
import types

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../src")
from gh_dataset import GreenhouseNpzDataset  # noqa: E402
from engine.solver import Trainer  # noqa: E402
from Utils.io_utils import load_yaml_config, instantiate_from_config, seed_everything  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--milestone", type=int, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--npz", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ratio_max", type=int, default=2)
    ap.add_argument("--max_days", type=int, default=None)
    ap.add_argument("--sampling_steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--cond_all_windows", action="store_true",
                    help="condition on ALL stride-6h train windows (anchors 00/06/12/18h) instead of midnight-only days; "
                         "matches the forecasting test anchors (2026-09-11 fix)")
    ap.add_argument("--skip_uncond", action="store_true")
    ap.add_argument("--targets", nargs="+", default=["T_in"], help="channels generated in conditional mode (others fixed)")
    ap.add_argument("--window", type=int, default=96)
    a = ap.parse_args()
    seed_everything(a.seed)
    os.makedirs(a.out, exist_ok=True)

    cfg = load_yaml_config(a.config)
    # real train set under the same scarcity subset -> normalization identical to training
    ds_tr = GreenhouseNpzDataset(a.npz, split="train", window=a.window, period="train", max_days=a.max_days)
    ds_cond = GreenhouseNpzDataset(a.npz, split="train", window=a.window, period="test", max_days=a.max_days,
                                   midnight_only=not a.cond_all_windows, target_channels=tuple(a.targets))
    # conditional dataset must use the SAME normalization as training (train-subset stats)
    ds_cond.min, ds_cond.max, ds_cond._rng = ds_tr.min, ds_tr.max, ds_tr._rng
    ds_cond.samples = ds_cond.normalize(ds_cond.unnormalize(ds_cond.samples))  # no-op if stats equal; keeps API explicit
    n_real = len(ds_tr); n_days = len(ds_cond)
    print(f"[{a.tag}] real train windows={n_real}, condition days={n_days}, channels={ds_tr.channels}")

    model = instantiate_from_config(cfg["model"]).cuda()
    args = types.SimpleNamespace(name=a.name, save_dir=os.path.join(a.output, a.name), gpu=0)
    dl = torch.utils.data.DataLoader(ds_tr, batch_size=a.batch, shuffle=True, drop_last=True)
    trainer = Trainer(config=cfg, args=args, model=model, dataloader={"dataloader": dl, "dataset": ds_tr}, logger=None)
    trainer.load(a.milestone)
    L, C = ds_tr.window, ds_tr.var_num

    # ---- unconditional ----
    if not a.skip_uncond:
        n_unc = a.ratio_max * n_real
        fake = trainer.sample(num=n_unc, size_every=min(2001, n_unc), shape=[L, C])[:n_unc]
        fake_phys = ds_tr.unnormalize(fake)
        np.savez_compressed(os.path.join(a.out, f"{a.tag}_uncond.npz"), X=fake_phys.astype(np.float32),
                            channels=np.array(ds_tr.channels), n_real_train=n_real, ratio_max=a.ratio_max)
        print(f"[{a.tag}] uncond {fake_phys.shape} T_in mean={fake_phys[:,:,0].mean():.2f}")

    # ---- conditional: k samples per train day ----
    cond_dl = torch.utils.data.DataLoader(ds_cond, batch_size=a.batch, shuffle=False, drop_last=False)
    outs, days = [], []
    for k in range(a.ratio_max):
        seed_everything(a.seed + 1000 + k)
        s, _, _ = trainer.restore(cond_dl, [L, C], coef=cfg["dataloader"]["test_dataset"]["coefficient"],
                                  stepsize=cfg["dataloader"]["test_dataset"]["step_size"], sampling_steps=a.sampling_steps)
        outs.append(ds_tr.unnormalize(s)); days.append(np.arange(n_days))
    cond_phys = np.concatenate(outs, 0).astype(np.float32); day_idx = np.concatenate(days, 0)
    real_days = ds_cond.unnormalize(ds_cond.samples)
    tix = ds_tr.channels.index(a.targets[0]); mae = np.abs(cond_phys[:n_days, :, tix] - real_days[:, :, tix]).mean()
    np.savez_compressed(os.path.join(a.out, f"{a.tag}_cond.npz"), X=cond_phys, day=day_idx, start=ds_cond.start,
                        channels=np.array(ds_tr.channels), n_real_train=n_real, ratio_max=a.ratio_max, k_per_day=a.ratio_max)
    print(f"[{a.tag}] cond {cond_phys.shape} (k={a.ratio_max}/day) same-day T_in MAE(sample1 vs real)={mae:.2f}")
    print("GEN_OK", a.tag)


if __name__ == "__main__":
    main()
