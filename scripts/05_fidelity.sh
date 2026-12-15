#!/usr/bin/env bash
# Table 6: statistical similarity and discriminative score of the full-winter synthetic sets (conda env: gh-diff).
# SYNTH_DIR defaults to the shipped sets; set SYNTH_DIR=$OUT_DIR/synth to evaluate regenerated ones.
source "$(dirname "$0")/common.sh"; cd "$ROOT"
SYNTH_DIR="${SYNTH_DIR:-results/synth}"; E="python scripts/eval_fidelity.py --real $CART --split train --out $OUT_DIR/fidelity/exp.json"
$E --synth "$SYNTH_DIR/dts_full_uncond.npz"  --ratio 1 --tag fid_full_uncond
$E --synth "$SYNTH_DIR/dts_full_cond.npz"    --ratio 1 --tag fid_full_cond
$E --synth "$SYNTH_DIR/dgan_full_uncond.npz" --ratio 1 --tag fid_full_dgan
