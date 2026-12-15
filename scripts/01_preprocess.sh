#!/usr/bin/env bash
# Raw 15-min CSV (data/raw/nutricontrol, see data/README.md) -> windowed npz. CPU only.
# The npz files shipped in data/processed* are the output of this step.
source "$(dirname "$0")/common.sh"; cd "$ROOT"
python src/preprocess.py --config configs/nutricontrol.json         --sites cartagena
python src/preprocess.py --config configs/nutricontrol_summer.json  --sites cartagena
python src/preprocess.py --config configs/nutricontrol_navarra.json --sites navarra
python src/preprocess.py --config configs/nutricontrol_alava.json   --sites alava
