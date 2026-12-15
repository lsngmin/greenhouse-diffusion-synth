"""Greenhouse windowed-npz dataset for Diffusion-TS.

Loads one or more `data/processed/<site>_<comp>.npz` files produced by src/preprocess.py,
selects windows by split, normalizes with min/max computed on the *training* windows
(shared across the listed files), and returns tensors in [-1, 1] as Diffusion-TS expects.

Modes
  period='train' : __getitem__ -> x  [L, C]                     (unconditional training)
  period='test'  : __getitem__ -> (x, mask) with mask True = observed/kept channel
                   (conditional generation via Diffusion-TS `restore` / infill;
                    observed = exogenous channels, generated = target channels)

Scarcity subsets: `max_days` keeps only windows starting within the first `max_days`
days of the split (measured from the earliest window start).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class GreenhouseNpzDataset(Dataset):
    def __init__(
        self,
        npz_paths,
        split="train",
        window=96,
        period="train",
        neg_one_to_one=True,
        norm_from="train",          # 'train' -> compute min/max on train windows of npz_paths; or path to json
        max_days=None,              # scarcity: keep windows starting within first N days of the split
        midnight_only=False,        # keep only midnight-aligned windows (evaluation sets)
        target_channels=("T_in",),  # channels to generate in conditional mode
        cond_channels=None,         # channels kept as observed in conditional mode (default: all non-target)
        mask_key=None,              # use an extra boolean mask from the npz (e.g. 'mask_train_allseason') instead of split
        save2npy=False,
        output_dir=None,
        name="gh",
        seed=123,
        **kwargs,
    ):
        assert period in ("train", "test")
        if isinstance(npz_paths, str):
            npz_paths = [npz_paths]
        self.npz_paths = [str(p) for p in npz_paths]
        self.window, self.period, self.auto_norm = window, period, neg_one_to_one
        self.name = name

        Xs, starts, splits, chans = [], [], [], None
        Xtr = []
        for p in self.npz_paths:
            d = np.load(p, allow_pickle=False)
            X, st, sp = d["X"], d["start"], d["split"].astype(str)
            ch = [str(c) for c in d["channels"]]
            chans = ch if chans is None else chans
            assert ch == chans, f"channel mismatch in {p}: {ch} vs {chans}"
            assert X.shape[1] == window, f"window mismatch: npz has {X.shape[1]}, config says {window}"
            sel = d[mask_key].astype(bool) if mask_key else (sp == split)
            Xs.append(X[sel]); starts.append(st[sel]); splits.append(sp[sel])
            Xtr.append(X[sp == "train"])
        self.channels = chans
        self.var_num = len(chans)
        X = np.concatenate(Xs, 0).astype(np.float32)
        start = np.concatenate(starts, 0)

        # ordering & subset selection
        order = np.argsort(start, kind="stable")
        X, start = X[order], start[order]
        if max_days is not None:
            t0 = start.min()
            keep = start < t0 + np.int64(max_days) * 86_400_000_000_000  # ns
            X, start = X[keep], start[keep]
        if midnight_only:
            hrs = ((start // 10**9) % 86400) == 0  # start ns -> seconds-of-day == 0 (UTC-naive timestamps)
            X, start = X[hrs], start[hrs]
        self.start = start

        # normalization stats from TRAIN windows (all listed files), or from a json.
        # Scarcity subsets (max_days) use stats of the subset itself so no information from the
        # unavailable days leaks in (the subset *is* the only real data in that scenario).
        if norm_from == "train":
            tr = X if (max_days is not None and split == "train") else np.concatenate(Xtr, 0)
            self.min = tr.min(axis=(0, 1)).astype(np.float32)
            self.max = tr.max(axis=(0, 1)).astype(np.float32)
        else:
            j = json.load(open(norm_from))
            self.min, self.max = np.asarray(j["min"], np.float32), np.asarray(j["max"], np.float32)
        rng = np.where(self.max - self.min > 0, self.max - self.min, 1.0).astype(np.float32)
        self._rng = rng
        self.samples = self.normalize(X)
        self.sample_num = len(self.samples)

        # conditional mask (True = observed / kept)
        self.target_idx = [chans.index(c) for c in target_channels]
        if cond_channels is None:
            cond_channels = [c for c in chans if c not in target_channels]
        self.cond_idx = [chans.index(c) for c in cond_channels]
        m = np.zeros((window, self.var_num), dtype=bool)
        m[:, self.cond_idx] = True
        self.masking = np.broadcast_to(m, self.samples.shape).copy()

        if save2npy and output_dir:
            os.makedirs(output_dir, exist_ok=True)
            np.save(os.path.join(output_dir, f"{name}_ground_truth_{window}_{period}.npy"), self.unnormalize(self.samples))
            np.save(os.path.join(output_dir, f"{name}_start_{window}_{period}.npy"), self.start)

    # ---- normalization -------------------------------------------------------------
    def normalize(self, x):
        z = (x - self.min) / self._rng          # [0, 1] on train range
        if self.auto_norm:
            z = z * 2.0 - 1.0                   # [-1, 1]
        return z.astype(np.float32)

    def unnormalize(self, z):
        z = np.asarray(z, dtype=np.float32)
        if self.auto_norm:
            z = (z + 1.0) / 2.0
        return z * self._rng + self.min

    # ---- torch Dataset -------------------------------------------------------------
    def __len__(self):
        return self.sample_num

    def __getitem__(self, ind):
        x = torch.from_numpy(self.samples[ind]).float()
        if self.period == "test":
            return x, torch.from_numpy(self.masking[ind])
        return x

    def shift_period(self, period):
        assert period in ("train", "test")
        self.period = period
