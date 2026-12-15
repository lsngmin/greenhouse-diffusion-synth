#!/usr/bin/env bash
# Diffusion-TS: train and sample the unconditional / conditional synthetic sets (conda env: gh-diff).
# Writes $OUT_DIR/synth/dts_*_{uncond,cond}.npz. Sampling is not bit-reproducible across GPUs/drivers;
# the sets actually used in the paper are shipped in results/synth/.
source "$(dirname "$0")/common.sh"; cd "$ROOT"
S="$OUT_DIR/synth"; CFG="$OUT_DIR/cfg"
BASE="$CFG/dts_winter.yaml"
sed "s|__ROOT__/results/dts_winter/ckpt|$OUT_DIR/dts/dts_winter/ckpt|; s|__ROOT__|$ROOT|g" configs/dts_winter.yaml > "$BASE"
mk(){ python scripts/make_dts_cfg.py --base "$BASE" "$@"; }
train(){ # cfg name
  (cd "$DTS" && python main.py --name "$2" --config_file "$1" --gpu 0 --train --output "$OUT_DIR/dts/$2/OUTPUT") > "$OUT_DIR/logs/train_$2.log" 2>&1 || echo "TRAIN_FAIL $2"; }
gen(){ # cfg name milestone tag npz... ; extra args via GEN_EXTRA
  local cfg=$1 name=$2 ms=$3 tag=$4; shift 4
  (cd "$DTS" && python "$ROOT/scripts/gen_synth.py" --config "$cfg" --name "$name" --output "$OUT_DIR/dts/$name/OUTPUT" --milestone "$ms" \
      --tag "$tag" --npz "$@" --out "$S" --ratio_max 2 ${GEN_EXTRA:-}) >> "$OUT_DIR/logs/gen_$tag.log" 2>&1 || echo "GEN_FAIL $tag"; }

# ---- Cartagena winter, full training period: 20k steps, checkpoint every 2k, milestone 5 (10k steps) selected on validation
train "$BASE" dts_winter
(cd "$DTS" && python "$ROOT/scripts/eval_milestones.py" --config "$BASE" --name dts_winter --output "$OUT_DIR/dts/dts_winter/OUTPUT" --gpu 0 \
    --milestones 1 2 3 4 5 6 7 8 9 10 --npz $CART) > "$OUT_DIR/logs/milestones_dts_winter.log" 2>&1
GEN_EXTRA="" gen "$BASE" dts_winter 5 dts_full $CART                                   # unconditional set
GEN_EXTRA="--cond_all_windows --skip_uncond" gen "$BASE" dts_winter 5 dts_full $CART   # conditional set (all 6-h-stride windows)

# ---- Cartagena winter, first 2 weeks: fixed 10k steps, no validation
mk --out "$CFG/dts_winter_14d.yaml" --name dts_winter_14d --npz $CART --results_folder "$OUT_DIR/dts/dts_winter_14d/ckpt" --max_days 14
train "$CFG/dts_winter_14d.yaml" dts_winter_14d
GEN_EXTRA="--max_days 14" gen "$CFG/dts_winter_14d.yaml" dts_winter_14d 1 dts_14d $CART
GEN_EXTRA="--max_days 14 --cond_all_windows --skip_uncond" gen "$CFG/dts_winter_14d.yaml" dts_winter_14d 1 dts_14d $CART

# ---- other conditions (Table 5): fixed 10k steps; Navarra and Alava have 6 channels and generate T_in and RH_in conditionally
site(){ # name feature_args... -- npz...
  local name=$1 fa=$2; shift 2
  for d in "" 14; do
    local n=dts_${name}$([ -n "$d" ] && echo _${d}d); local md=$([ -n "$d" ] && echo "--max_days $d")
    mk --out "$CFG/$n.yaml" --name "$n" --npz "$@" --results_folder "$OUT_DIR/dts/$n/ckpt" $fa $md
    # Alava 2-week subset has 56 windows (< batch 64 with drop_last), so batch 32 was used
    [ "$n" = dts_alava_14d ] && sed -i 's/^  batch_size: 64/  batch_size: 32/' "$CFG/$n.yaml"
    train "$CFG/$n.yaml" "$n"
    local tg=""; [ -n "$fa" ] && tg="--targets T_in RH_in"
    GEN_EXTRA="--cond_all_windows $tg $md" gen "$CFG/$n.yaml" "$n" 1 "$n" "$@"
  done; }
site summer  "" $SUMMER
site navarra "--feature_size 6 --targets T_in RH_in" $NAVARRA
site alava   "--feature_size 6 --targets T_in RH_in" $ALAVA
echo "02_generate_diffusion done"
