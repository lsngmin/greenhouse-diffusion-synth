"""NUTRICONTROL preprocessing: raw 15-min CSV -> windowed npz per compartment.

Rules:
  - radiation: night gaps bounded by ~0 on both sides -> 0
  - environment channels: linear interpolation up to env_max_gap_steps, else window invalid
  - RH_in (Cartagena): reconstruct from absolute humidity + T_in (Magnus) where missing
  - actuators (VentSP, Window, extended): forward-fill, window invalid if staleness > actuator_max_stale_steps
  - windows: 96 steps (24 h) with stride train_stride_steps; split by window start date with a gap after boundaries
  - normalization stats (min/max) computed on train windows only and saved separately; X is stored unnormalized

Usage:
  python src/preprocess.py --config configs/nutricontrol.json [--sites cartagena navarra alava]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# column discovery
# --------------------------------------------------------------------------------------
COMMON_PREFIX = {
    "T_in": "DB_TEMP_INT_",
    "RH_in": "REL_HUM_INT_",
    "T_out": "DB_TEMP_EXT_",
    "RH_out": "REL_HUM_EXT_",
    "Rad": "RADIATION_MEAN_",
    "Wind": "WIND_VELOCITY_MEAN_",
    "VentSP": "VENTIL_TEMP_",
}
# Gap/staleness flags are computed for ALL of these; which ones make a window invalid is decided by the
# channel list actually selected for the site (cfg common_channels or site "channels" override).
ENV_CHANNELS = ["T_in", "RH_in", "T_out", "RH_out", "Rad", "Wind"]
ACT_CHANNELS = ["VentSP", "Window"]


def find_col(df: pd.DataFrame, prefix: str, required: bool = True) -> str | None:
    cands = [c for c in df.columns if c.startswith(prefix)]
    if not cands:
        if required:
            raise KeyError(f"no column starts with {prefix!r}; columns={list(df.columns)[:10]}...")
        return None
    if len(cands) > 1:
        # prefer the plain (non-MIN/MAX) one
        plain = [c for c in cands if "_MIN_" not in c and "_MAX_" not in c]
        cands = plain or cands
    return cands[0]


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["dateTime"])
    df = df.set_index("dateTime").sort_index()
    df = df[~df.index.duplicated(keep="first")]
    return df


# --------------------------------------------------------------------------------------
# physics helpers
# --------------------------------------------------------------------------------------
def rh_from_abs_humidity(T: pd.Series, hum_gm3: pd.Series) -> pd.Series:
    """Relative humidity (%) from air temperature (degC) and absolute humidity (g/m3), Magnus formula."""
    es = 6.112 * np.exp(17.62 * T / (243.12 + T))  # hPa
    rho_s = 216.7 * es / (T + 273.15)  # g/m3 at saturation
    return 100.0 * hum_gm3 / rho_s


def zero_fill_bounded(s: pd.Series, thr: float) -> pd.Series:
    """Fill NaN runs whose nearest observed neighbours on both sides are <= thr with 0."""
    s = s.copy()
    isna = s.isna()
    if not isna.any():
        return s
    prev_val = s.ffill()
    next_val = s.bfill()
    fill = isna & (prev_val <= thr) & (next_val <= thr)
    s[fill] = 0.0
    return s


def gap_run_length(isna: pd.Series) -> np.ndarray:
    """For each position, length of the NaN run it belongs to (0 if observed)."""
    a = isna.to_numpy().astype(np.int64)
    n = len(a)
    out = np.zeros(n, dtype=np.int64)
    i = 0
    while i < n:
        if a[i]:
            j = i
            while j < n and a[j]:
                j += 1
            out[i:j] = j - i
            i = j
        else:
            i += 1
    return out


def staleness(isna: pd.Series) -> np.ndarray:
    """Steps since last observation (0 at observed positions; large value before the first)."""
    a = isna.to_numpy()
    n = len(a)
    out = np.empty(n, dtype=np.int64)
    last = -10**9
    for i in range(n):
        if not a[i]:
            last = i
        out[i] = i - last
    return out


# --------------------------------------------------------------------------------------
# per-compartment pipeline
# --------------------------------------------------------------------------------------
def build_frame(site_cfg: dict, comp: str, raw_dir: Path, freq: str) -> tuple[pd.DataFrame, dict]:
    comp_path = raw_dir / site_cfg["comp_file"].format(comp=comp)
    df = load_csv(comp_path)
    if site_cfg.get("meteo_file"):
        met = load_csv(raw_dir / site_cfg["meteo_file"])
        df = df.join(met, how="outer")
    # regular grid
    full_index = pd.date_range(df.index.min().floor(freq), df.index.max().ceil(freq), freq=freq)
    df = df.reindex(full_index)

    out = pd.DataFrame(index=df.index)
    for ch, prefix in COMMON_PREFIX.items():
        out[ch] = df[find_col(df, prefix)]
    win_cols = [c for c in df.columns if c.startswith("WINDOW_")]
    if not win_cols:
        raise KeyError("no WINDOW_* columns")
    out["Window"] = df[win_cols].mean(axis=1, skipna=True)  # mean of available vents
    hum_col = find_col(df, "HUM_", required=False) if site_cfg.get("has_abs_humidity") else None
    if hum_col is not None:
        out["_HUM"] = df[hum_col]
    ext = {}
    for name, prefix in site_cfg.get("extended_channels", {}).items():
        col = find_col(df, prefix, required=False)
        if col is not None:
            out[name] = df[col]
            ext[name] = col
    meta = {"comp_path": str(comp_path), "window_cols": win_cols, "hum_col": hum_col, "extended": ext,
            "n_rows_grid": int(len(out)), "start": str(out.index[0]), "end": str(out.index[-1])}
    return out, meta


def apply_rules(df: pd.DataFrame, rules: dict, ext_channels: list[str], trim: list | None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (filled frame, per-step invalidity flags frame, stats)."""
    stats = {}
    if trim:
        df = df.loc[pd.Timestamp(trim[0]):pd.Timestamp(trim[1])]
    df = df.copy()
    flags = pd.DataFrame(index=df.index)

    # 1) radiation night zero-fill
    before = df["Rad"].isna().mean()
    df["Rad"] = zero_fill_bounded(df["Rad"], rules["rad_zero_fill_threshold"])
    stats["rad_missing_before"] = float(before)
    stats["rad_missing_after"] = float(df["Rad"].isna().mean())

    # 2) RH_in reconstruction from absolute humidity
    if "_HUM" in df.columns:
        miss = df["RH_in"].isna()
        rec = rh_from_abs_humidity(df["T_in"], df["_HUM"])
        can = miss & rec.notna()
        df.loc[can, "RH_in"] = rec[can]
        stats["rh_missing_before"] = float(miss.mean())
        stats["rh_reconstructed"] = int(can.sum())
        stats["rh_missing_after"] = float(df["RH_in"].isna().mean())
        df = df.drop(columns=["_HUM"])

    # 3) environment channels: gap length flags, then interpolate short gaps
    max_gap = rules["env_max_gap_steps"]
    for ch in ENV_CHANNELS:
        flags[f"gap_{ch}"] = gap_run_length(df[ch].isna()) > max_gap
        df[ch] = df[ch].interpolate(method="linear", limit=max_gap, limit_area="inside")

    # 4) actuators: staleness flags, then forward-fill
    max_stale = rules["actuator_max_stale_steps"]
    for ch in ACT_CHANNELS + ext_channels:
        if ch not in df.columns:
            continue
        flags[f"stale_{ch}"] = staleness(df[ch].isna()) > max_stale
        df[ch] = df[ch].ffill()

    # 5) physical clipping
    for ch, (lo, hi) in rules["clip"].items():
        if ch in df.columns:
            df[ch] = df[ch].clip(lo, hi)

    return df, flags, stats


def make_windows(df: pd.DataFrame, flags: pd.DataFrame, channels: list[str], L: int, stride: int,
                 required_flag_cols: list[str]) -> tuple[np.ndarray, np.ndarray, dict]:
    X = df[channels].to_numpy(dtype=np.float32)
    nan_any = np.isnan(X).any(axis=1)
    bad = flags[required_flag_cols].to_numpy().any(axis=1) | nan_any
    # cumulative sum trick for window validity
    cs = np.concatenate([[0], np.cumsum(bad)])
    starts = np.arange(0, len(df) - L + 1, stride)
    valid = (cs[starts + L] - cs[starts]) == 0
    # attribute failures
    reasons = {}
    for col in required_flag_cols:
        b = flags[col].to_numpy()
        c = np.concatenate([[0], np.cumsum(b)])
        reasons[col] = int(((c[starts + L] - c[starts]) > 0).sum())
    c = np.concatenate([[0], np.cumsum(nan_any)])
    reasons["nan_after_fill"] = int(((c[starts + L] - c[starts]) > 0).sum())
    sel = starts[valid]
    idx = sel[:, None] + np.arange(L)[None, :]
    W = X[idx]  # [N, L, C]
    ts = df.index.to_numpy()[sel]
    info = {"n_candidate": int(len(starts)), "n_valid": int(len(sel)), "fail_by_reason": reasons}
    return W, ts, info


PRIMARY_SPLITS = ("train", "val", "test")


def split_mask(ts: np.ndarray, rng: list, gap_hours: int, L_minutes: int) -> np.ndarray:
    """Windows whose [start, end] lies inside [rng[0] + gap, rng[1] end-of-day]."""
    ts = pd.DatetimeIndex(ts)
    ends = ts + pd.Timedelta(minutes=L_minutes)
    a = pd.Timestamp(rng[0]) + pd.Timedelta(hours=gap_hours)
    b = pd.Timestamp(rng[1]) + pd.Timedelta(days=1)  # inclusive end date
    return np.asarray((ts >= a) & (ends <= b), dtype=bool)


def assign_splits(ts: np.ndarray, splits: dict, gap_hours: int, L_minutes: int) -> tuple[np.ndarray, dict]:
    """Primary label (train/val/test, mutually exclusive by config) + extra boolean masks
    for any additional split keys (e.g. 'train_allseason'), which may overlap the primary ones."""
    out = np.array([""] * len(ts), dtype=object)
    extra = {}
    for name, rng in splits.items():
        m = split_mask(ts, rng, gap_hours, L_minutes)
        if name in PRIMARY_SPLITS:
            out[m] = name
        else:
            extra[name] = m
    return out, extra


def process_site(site: str, cfg: dict, only_comps: list[str] | None = None) -> list[dict]:
    site_cfg = cfg["sites"][site]
    raw_dir = Path(cfg["raw_dir"])
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    freq = f"{cfg['freq_minutes']}min"
    L = cfg["window_steps"]
    stride = cfg["train_stride_steps"]
    common = site_cfg.get("channels", cfg["common_channels"])  # per-site override (e.g. Navarra with RH_in)
    reports = []
    for comp in site_cfg["compartments"]:
        if only_comps and comp not in only_comps:
            continue
        df, meta = build_frame(site_cfg, comp, raw_dir, freq)
        ext = [c for c in site_cfg.get("extended_channels", {}) if c in df.columns]
        df, flags, stats = apply_rules(df, cfg["rules"], ext, site_cfg.get("trim"))

        # validity flags for the selected channels: environment -> gap flag, actuator/extended -> staleness flag
        req_common = [f"gap_{c}" for c in common if c in ENV_CHANNELS] + [f"stale_{c}" for c in common if (c in ACT_CHANNELS or c in ext)]
        W, ts, info = make_windows(df, flags, common, L, stride, req_common)
        split, extra = assign_splits(ts, site_cfg["splits"], site_cfg.get("gap_hours", 24), L * cfg["freq_minutes"])

        # extended set (site-internal experiments): common + ext, stricter validity
        W_ext, ts_ext, info_ext = (None, None, None)
        if ext:
            req_ext = req_common + [f"stale_{c}" for c in ext]
            W_ext, ts_ext, info_ext = make_windows(df, flags, common + ext, L, stride, req_ext)
            split_ext, extra_ext = assign_splits(ts_ext, site_cfg["splits"], site_cfg.get("gap_hours", 24), L * cfg["freq_minutes"])

        # normalization stats from train windows (common set)
        tr = W[split == "train"]
        norm = {"min": tr.min(axis=(0, 1)).tolist(), "max": tr.max(axis=(0, 1)).tolist(), "channels": common,
                "n_train_windows": int(len(tr))} if len(tr) else None

        tag = f"{site}_{comp}"
        np.savez_compressed(out_dir / f"{tag}.npz", X=W, start=ts.astype("datetime64[ns]").astype(np.int64),
                            split=split.astype(str), channels=np.array(common),
                            **{f"mask_{k}": v for k, v in extra.items()})
        if W_ext is not None:
            np.savez_compressed(out_dir / f"{tag}_ext.npz", X=W_ext, start=ts_ext.astype("datetime64[ns]").astype(np.int64),
                                split=split_ext.astype(str), channels=np.array(common + ext),
                                **{f"mask_{k}": v for k, v in extra_ext.items()})
        with open(out_dir / f"{tag}_norm.json", "w") as f:
            json.dump(norm, f, indent=2)

        aligned = (pd.DatetimeIndex(ts).hour == 0) & (pd.DatetimeIndex(ts).minute == 0)
        rep = {
            "tag": tag, "meta": meta, "rule_stats": stats,
            "grid_rows": int(len(df)), "grid_days": float(len(df) / L),
            "common": {"windows": info, "per_split": {s: int((split == s).sum()) for s in ["train", "val", "test", ""]},
                        "extra_masks": {k: int(v.sum()) for k, v in extra.items()},
                        "midnight_aligned_valid_days": int(aligned.sum()),
                        "midnight_aligned_per_split": {s: int(((split == s) & aligned).sum()) for s in ["train", "val", "test"]}},
            "extended": None if W_ext is None else {"channels": ext, "windows": info_ext,
                                                     "per_split": {s: int((split_ext == s).sum()) for s in ["train", "val", "test", ""]}},
        }
        reports.append(rep)
        print(f"[{tag}] grid_days={rep['grid_days']:.0f} valid_windows={info['n_valid']}/{info['n_candidate']} "
              f"aligned_days={rep['common']['midnight_aligned_valid_days']} splits={rep['common']['per_split']}", flush=True)
    return reports


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/nutricontrol.json")
    ap.add_argument("--sites", nargs="*", default=None)
    ap.add_argument("--comps", nargs="*", default=None)
    args = ap.parse_args(argv)
    with open(args.config) as f:
        cfg = json.load(f)
    sites = args.sites or list(cfg["sites"].keys())
    all_reports = []
    for s in sites:
        all_reports += process_site(s, cfg, args.comps)
    rep_path = Path(cfg["out_dir"]) / "preprocess_report.json"
    with open(rep_path, "w") as f:
        json.dump(all_reports, f, indent=2, default=str)
    print(f"report -> {rep_path}")


if __name__ == "__main__":
    main()
