#!/usr/bin/env bash
# DoppelGANger (gretel-synthetics) baseline (conda env: dgan). Writes $OUT_DIR/synth/dgan_{full,14d}_uncond.npz.
source "$(dirname "$0")/common.sh"; cd "$ROOT"
S="$OUT_DIR/synth"
# full winter: validate every 200 epochs up to 2000, keep the best (1000 epochs in the paper)
python scripts/train_dgan.py --npz $CART --tag dgan_full --out "$S" --chunk_epochs 200 --n_chunks 10 --sample_len 24
EP=$(python -c "import json; print(json.load(open('$S/dgan_full_train.json'))['best_epochs'])")
# first 2 weeks: the same number of epochs, no validation
python scripts/train_dgan.py --npz $CART --tag dgan_14d --out "$S" --max_days 14 --fixed_epochs "$EP" --sample_len 24
