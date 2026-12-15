#!/usr/bin/env bash
# Tables 1, 3-6 and Figs. 2-4 from result files. CPU only, no training.
# RES defaults to the shipped results; set RES=$OUT_DIR to use re-run outputs.
# Output: $OUT_DIR/tables.md and $OUT_DIR/figs/.
source "$(dirname "$0")/common.sh"; cd "$ROOT"
RES="${RES:-results}"; mkdir -p "$OUT_DIR/figs"
python scripts/make_tables.py --res "$RES" | tee "$OUT_DIR/tables.md"
python scripts/plot_fig2_substitution.py "$OUT_DIR/figs"
python scripts/plot_fig3_addition.py "$OUT_DIR/figs"
python scripts/plot_fig4_fidelity.py --ko --out "$OUT_DIR/figs/fig4_fidelity.png"
