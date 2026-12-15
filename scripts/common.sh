#!/usr/bin/env bash
# Shared settings. Source from the repository root:  source scripts/common.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DTS="${DTS:-$ROOT/third_party/Diffusion-TS}"      # clone of https://github.com/Y-debug-sys/Diffusion-TS (commit 566307e)
GPU="${GPU:-0}"
OUT_DIR="${OUT_DIR:-$ROOT/results/rerun}"         # re-run outputs go here; the shipped results/ files are not overwritten
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$DTS:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT_DIR"/{forecast,fidelity,synth,dts,cfg,logs}
CART="$ROOT/data/processed/cartagena_comp0.npz $ROOT/data/processed/cartagena_comp1.npz $ROOT/data/processed/cartagena_comp2.npz"
SUMMER="$ROOT/data/processed_summer/cartagena_comp0.npz $ROOT/data/processed_summer/cartagena_comp1.npz $ROOT/data/processed_summer/cartagena_comp2.npz"
NAVARRA="$ROOT/data/processed_navarra/navarra_comp0.npz $ROOT/data/processed_navarra/navarra_comp1.npz"
ALAVA="$ROOT/data/processed_alava/alava_single.npz"
