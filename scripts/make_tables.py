# -*- coding: utf-8 -*-
"""Rebuild Tables 1, 3, 4, 5 and 6 of the paper from the result files (markdown to stdout). No training.

Usage (from the repository root):  python scripts/make_tables.py [--res results]

MAE = mean absolute error over the whole 6-hour horizon ("MAE_all"), mean +/- sample standard deviation (n-1)
over 5 seeds. Percent changes printed here use unrounded means; the paper text and Figs. 2-3 derive them from the
rounded table values, so a few differ by 1 percentage point.
"""
import argparse, io, json, os, sys
import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ap = argparse.ArgumentParser(); ap.add_argument("--res", default="results"); a = ap.parse_args()

R = {}
for f in ["exp_final_patchtst", "exp_final_gru", "exp_steps", "exp_final_sites", "exp_val_curve"]:
    p = os.path.join(a.res, "forecast", f + ".json")
    if os.path.exists(p):
        for x in json.load(open(p, encoding="utf-8")): R[x["tag"]] = x
def vals(t): return np.array([r["MAE_all"] for r in R[t]["runs"]])
def mean(t): return float(vals(t).mean())
def cell(t): return "%.2f ± %.2f" % (vals(t).mean(), vals(t).std(ddof=1)) if t in R else "–"
def pct(t, b): return "%+.1f" % (100 * (mean(t) / mean(b) - 1)) if t in R and b in R else "–"

MODELS, PERIODS = ["patchtst", "gru"], ["14d", "full"]
def tag(m, x, cfg):
    """Runs at the validation-selected number of gradient updates: 2 weeks = 760; full winter = 3,040 (PatchTST) / 6,080 (GRU)."""
    if x == "14d":
        return {"real": f"S_TRTR_14d_{m}", "rep": f"S_REP2_14d_{m}", "u_only": f"S_TSTR_14d_uncond_{m}", "c_only": f"S_TSTR_14d_cond_{m}",
                "g_only": f"S_TSTR_14d_dgan_{m}", "u_mix": f"S_TSRTR_14d_uncond_1x_{m}", "c_mix": f"S_TSRTR_14d_cond_1x_{m}", "g_mix": f"S_TSRTR_14d_dgan_1x_{m}"}[cfg]
    p = "F_" if m == "patchtst" else "F6080_"
    return {"real": f"{p}TRTR_full_{m}", "rep": f"{p}REP2_full_{m}", "u_only": f"{p}TSTR_full_uncond_{m}", "c_only": f"{p}TSTR_full_cond_{m}",
            "g_only": f"{p}TSTR_full_dgan_{m}", "u_mix": f"{p}TSRTR_full_uncond_1x_{m}", "c_mix": f"{p}TSRTR_full_cond_1x_{m}", "g_mix": f"{p}TSRTR_full_dgan_1x_{m}"}[cfg]
def stag(name, x, t, cfg):
    p = "G760_" if x == "14d" else "G_"
    return {"real": f"{p}TRTR_{name}_{x}_{t}", "c_only": f"{p}TSTR_{name}_{x}_cond_{t}", "u_only": f"{p}TSTR_{name}_{x}_uncond_{t}"}[cfg]
SITES = [("summer", "Cartagena summer", ["T_in"]), ("navarra", "Navarra winter", ["T_in", "RH_in"]), ("alava", "Álava winter", ["T_in", "RH_in"])]
TN = {"T_in": "temperature", "RH_in": "humidity"}

# ---------------- Table 1
print("## Table 1. Training and test windows\n\n| Greenhouse | Train windows (2-week / full) | Test windows |\n|---|---|---|")
t14, tf = tag("patchtst", "14d", "real"), tag("patchtst", "full", "real")
if t14 in R and tf in R: print(f"| Cartagena winter | {R[t14]['n_train']:,} / {R[tf]['n_train']:,} | {R[tf]['n_test']:,} |")
for name, label, ts in SITES:
    a14, af = stag(name, "14d", "T_in", "real"), stag(name, "full", "T_in", "real")
    if a14 in R and af in R: print(f"| {label} | {R[a14]['n_train']:,} / {R[af]['n_train']:,} | {R[af]['n_test']:,} |")

# ---------------- Table 2 (descriptive, no numbers)
print("\n## Table 2. Generation and forecasting I/O (fixed by scripts/gen_synth.py and src/forecast.py)\n\n| Stage | Input | Output |\n|---|---|---|\n| Unconditional generation | – | External variables, indoor temperature |\n| Conditional generation | External variables | Indoor temperature |\n| Forecasting | External variables, indoor temperature | Indoor temperature |")

# ---------------- Table 3 (gradient updates)
print("\n## Table 3. Gradient updates selected on the validation split (real data only, validation MAE in °C)\n")
ST = [380, 760, 1520, 3040, 6080]
print("| Model | Period | " + " | ".join(f"{s:,}" for s in ST) + " | Selected |\n|---|---|" + "---|" * (len(ST) + 1))
for m in MODELS:
    for x in PERIODS:
        ts = [f"V_TRTR_{x}_{m}_s{s}" for s in ST]
        if all(t in R for t in ts):
            v = [mean(t) for t in ts]
            print(f"| {m} | {x} | " + " | ".join("%.3f" % q for q in v) + f" | {ST[int(np.argmin(v))]:,} |")

print("\nTraining settings as in the paper (fixed in src/forecast.py and scripts/04_forecast.sh)\n\n| Setting | PatchTST | GRU |\n|---|---|---|\n| Gradient updates (2-week / full) | 760 / 3,040 | 760 / 6,080 |\n| Loss, optimizer | MSE, Adam | MSE, Adam |\n| Learning rate, batch size | 0.001 (cosine decay), 64 | 0.001 (cosine decay), 64 |\n| Dropout | 0.1 | 0.1 |\n| Seeds | 5 | 5 |")

# ---------------- Table 4
ROWS = [("Real data", "real"), ("Unconditional diffusion", "u_only"), ("Conditional diffusion", "c_only"), ("GAN", "g_only"),
        ("Real data duplicated", "rep"), ("Real + unconditional diffusion", "u_mix"), ("Real + conditional diffusion", "c_mix"), ("Real + GAN", "g_mix")]
hdr = "| Training data | PatchTST 2-week | PatchTST full | GRU 2-week | GRU full |\n|---|---|---|---|---|"
print("\n## Table 4. Indoor temperature forecast MAE by training data (°C)\n\n" + hdr)
for lab, cfg in ROWS:
    print(f"| {lab} | " + " | ".join(cell(tag(m, x, cfg)) for m in MODELS for x in PERIODS) + " |")
print("\nChange (%) of synthetic-only training vs. real data (Fig. 2)\n\n" + hdr)
for lab, cfg in ROWS[1:4]:
    print(f"| {lab} | " + " | ".join(pct(tag(m, x, cfg), tag(m, x, "real")) for m in MODELS for x in PERIODS) + " |")
print("\nChange (%) of real + synthetic vs. real data duplicated (Fig. 3)\n\n" + hdr)
for lab, cfg in ROWS[5:]:
    print(f"| {lab} | " + " | ".join(pct(tag(m, x, cfg), tag(m, x, "rep")) for m in MODELS for x in PERIODS) + " |")

# ---------------- Table 5
print("\n## Table 5. PatchTST MAE under other conditions\n\n| Condition, target | Period | Real | Conditional | Unconditional |\n|---|---|---|---|---|")
for name, label, ts in SITES:
    for t in ts:
        for x in PERIODS:
            print(f"| {label}, {TN[t]} | {'2-week' if x == '14d' else 'full'} | " + " | ".join(cell(stag(name, x, t, c)) for c in ["real", "c_only", "u_only"]) + " |")

# ---------------- Table 6
p = os.path.join(a.res, "fidelity", "exp.json")
if os.path.exists(p):
    F = {x["tag"]: x for x in json.load(open(p, encoding="utf-8"))}
    cols = [("Unconditional diffusion", "fid_full_uncond"), ("Conditional diffusion", "fid_full_cond"), ("GAN", "fid_full_dgan")]
    cols = [(l, F[t]) for l, t in cols if t in F]
    if cols:
        r0 = cols[0][1]
        print("\n## Table 6. Statistical similarity and discriminative score, full-winter synthetic data\n")
        print("| Metric | Real | " + " | ".join(l for l, _ in cols) + " |\n|---|---|" + "---|" * len(cols))
        print("| Correlation difference | – | " + " | ".join("%.3f" % f["corr_frobenius_gap"] for _, f in cols) + " |")
        print("| 12-h autocorrelation | %.2f | " % r0["acf_Tin_real"]["48"] + " | ".join("%.2f" % f["acf_Tin_fake"]["48"] for _, f in cols) + " |")
        print("| ΔT mean (°C) | %.2f | " % r0["dT_real"]["mean"] + " | ".join("%.2f" % f["dT_fake"]["mean"] for _, f in cols) + " |")
        print("| ΔT standard deviation (°C) | %.2f | " % r0["dT_real"]["sd"] + " | ".join("%.2f" % f["dT_fake"]["sd"] for _, f in cols) + " |")
        print("| Discriminative score | – | " + " | ".join("%.3f" % f["disc_score"]["mean"] for _, f in cols) + " |")
        print("\nDiscriminative score per seed, |accuracy − 0.5|: " + "; ".join(l + " " + ", ".join("%.3f" % abs(q - 0.5) for q in f["disc_score"]["acc"]) for l, f in cols))
