#!/usr/bin/env bash
# Forecasting runs behind Tables 3, 4 and 5 (conda env: gh-diff). 5 seeds each, input 18 h -> output 6 h.
# Generated from the argument records stored in results/forecast/*.json, so every line repeats a run of the paper.
# Outputs go to $OUT_DIR/forecast/ under the same file names. SYNTH_DIR defaults to the shipped synthetic sets.
source "$(dirname "$0")/common.sh"; cd "$ROOT"
SYNTH_DIR="${SYNTH_DIR:-results/synth}"
fc(){ local out=$1; shift; python src/forecast.py --seeds 0 1 2 3 4 --split train --out "$OUT_DIR/forecast/$out" "$@" >> "$OUT_DIR/logs/forecast.log" 2>&1 || echo "FAILED $*" | tee -a "$OUT_DIR/logs/forecast_failed.log"; }

# ---- Table 3: number of gradient updates chosen on the validation split (real data only)
fc exp_val_curve.json --real $CART --model patchtst --steps 380 --max_days 14 --eval_split val --tag V_TRTR_14d_patchtst_s380
fc exp_val_curve.json --real $CART --model patchtst --steps 760 --max_days 14 --eval_split val --tag V_TRTR_14d_patchtst_s760
fc exp_val_curve.json --real $CART --model patchtst --steps 1520 --max_days 14 --eval_split val --tag V_TRTR_14d_patchtst_s1520
fc exp_val_curve.json --real $CART --model patchtst --steps 3040 --max_days 14 --eval_split val --tag V_TRTR_14d_patchtst_s3040
fc exp_val_curve.json --real $CART --model patchtst --steps 6080 --max_days 14 --eval_split val --tag V_TRTR_14d_patchtst_s6080
fc exp_val_curve.json --real $CART --model patchtst --steps 380 --eval_split val --tag V_TRTR_full_patchtst_s380
fc exp_val_curve.json --real $CART --model patchtst --steps 760 --eval_split val --tag V_TRTR_full_patchtst_s760
fc exp_val_curve.json --real $CART --model patchtst --steps 1520 --eval_split val --tag V_TRTR_full_patchtst_s1520
fc exp_val_curve.json --real $CART --model patchtst --steps 3040 --eval_split val --tag V_TRTR_full_patchtst_s3040
fc exp_val_curve.json --real $CART --model patchtst --steps 6080 --eval_split val --tag V_TRTR_full_patchtst_s6080
fc exp_val_curve.json --real $CART --model gru --steps 380 --max_days 14 --eval_split val --tag V_TRTR_14d_gru_s380
fc exp_val_curve.json --real $CART --model gru --steps 760 --max_days 14 --eval_split val --tag V_TRTR_14d_gru_s760
fc exp_val_curve.json --real $CART --model gru --steps 1520 --max_days 14 --eval_split val --tag V_TRTR_14d_gru_s1520
fc exp_val_curve.json --real $CART --model gru --steps 3040 --max_days 14 --eval_split val --tag V_TRTR_14d_gru_s3040
fc exp_val_curve.json --real $CART --model gru --steps 6080 --max_days 14 --eval_split val --tag V_TRTR_14d_gru_s6080
fc exp_val_curve.json --real $CART --model gru --steps 380 --eval_split val --tag V_TRTR_full_gru_s380
fc exp_val_curve.json --real $CART --model gru --steps 760 --eval_split val --tag V_TRTR_full_gru_s760
fc exp_val_curve.json --real $CART --model gru --steps 1520 --eval_split val --tag V_TRTR_full_gru_s1520
fc exp_val_curve.json --real $CART --model gru --steps 3040 --eval_split val --tag V_TRTR_full_gru_s3040
fc exp_val_curve.json --real $CART --model gru --steps 6080 --eval_split val --tag V_TRTR_full_gru_s6080

# ---- Table 4: Cartagena winter, 8 training-data compositions x 2 models x 2 periods
fc exp_steps.json --real $CART --model patchtst --steps 760 --max_days 14 --tag S_TRTR_14d_patchtst
fc exp_final_patchtst.json --real $CART --model patchtst --steps 3040 --tag F_TRTR_full_patchtst
fc exp_steps.json --real $CART --model gru --steps 760 --max_days 14 --tag S_TRTR_14d_gru
fc exp_final_gru.json --real $CART --model gru --steps 6080 --tag F6080_TRTR_full_gru
fc exp_steps.json --real $CART --model patchtst --steps 760 --max_days 14 --synth $SYNTH_DIR/dts_14d_uncond.npz --synth_ratio 1 --no_real --tag S_TSTR_14d_uncond_patchtst
fc exp_final_patchtst.json --real $CART --model patchtst --steps 3040 --synth $SYNTH_DIR/dts_full_uncond.npz --synth_ratio 1 --no_real --tag F_TSTR_full_uncond_patchtst
fc exp_steps.json --real $CART --model gru --steps 760 --max_days 14 --synth $SYNTH_DIR/dts_14d_uncond.npz --synth_ratio 1 --no_real --tag S_TSTR_14d_uncond_gru
fc exp_final_gru.json --real $CART --model gru --steps 6080 --synth $SYNTH_DIR/dts_full_uncond.npz --synth_ratio 1 --no_real --tag F6080_TSTR_full_uncond_gru
fc exp_steps.json --real $CART --model patchtst --steps 760 --max_days 14 --synth $SYNTH_DIR/dts_14d_cond.npz --synth_ratio 1 --no_real --tag S_TSTR_14d_cond_patchtst
fc exp_final_patchtst.json --real $CART --model patchtst --steps 3040 --synth $SYNTH_DIR/dts_full_cond.npz --synth_ratio 1 --no_real --tag F_TSTR_full_cond_patchtst
fc exp_steps.json --real $CART --model gru --steps 760 --max_days 14 --synth $SYNTH_DIR/dts_14d_cond.npz --synth_ratio 1 --no_real --tag S_TSTR_14d_cond_gru
fc exp_final_gru.json --real $CART --model gru --steps 6080 --synth $SYNTH_DIR/dts_full_cond.npz --synth_ratio 1 --no_real --tag F6080_TSTR_full_cond_gru
fc exp_steps.json --real $CART --model patchtst --steps 760 --max_days 14 --synth $SYNTH_DIR/dgan_14d_uncond.npz --synth_ratio 1 --no_real --tag S_TSTR_14d_dgan_patchtst
fc exp_final_patchtst.json --real $CART --model patchtst --steps 3040 --synth $SYNTH_DIR/dgan_full_uncond.npz --synth_ratio 1 --no_real --tag F_TSTR_full_dgan_patchtst
fc exp_steps.json --real $CART --model gru --steps 760 --max_days 14 --synth $SYNTH_DIR/dgan_14d_uncond.npz --synth_ratio 1 --no_real --tag S_TSTR_14d_dgan_gru
fc exp_final_gru.json --real $CART --model gru --steps 6080 --synth $SYNTH_DIR/dgan_full_uncond.npz --synth_ratio 1 --no_real --tag F6080_TSTR_full_dgan_gru
fc exp_final_patchtst.json --real $CART --model patchtst --steps 760 --max_days 14 --real_repeat 2 --tag S_REP2_14d_patchtst
fc exp_final_patchtst.json --real $CART --model patchtst --steps 3040 --real_repeat 2 --tag F_REP2_full_patchtst
fc exp_final_gru.json --real $CART --model gru --steps 760 --max_days 14 --real_repeat 2 --tag S_REP2_14d_gru
fc exp_final_gru.json --real $CART --model gru --steps 6080 --real_repeat 2 --tag F6080_REP2_full_gru
fc exp_steps.json --real $CART --model patchtst --steps 760 --max_days 14 --synth $SYNTH_DIR/dts_14d_uncond.npz --synth_ratio 1 --tag S_TSRTR_14d_uncond_1x_patchtst
fc exp_final_patchtst.json --real $CART --model patchtst --steps 3040 --synth $SYNTH_DIR/dts_full_uncond.npz --synth_ratio 1 --tag F_TSRTR_full_uncond_1x_patchtst
fc exp_steps.json --real $CART --model gru --steps 760 --max_days 14 --synth $SYNTH_DIR/dts_14d_uncond.npz --synth_ratio 1 --tag S_TSRTR_14d_uncond_1x_gru
fc exp_final_gru.json --real $CART --model gru --steps 6080 --synth $SYNTH_DIR/dts_full_uncond.npz --synth_ratio 1 --tag F6080_TSRTR_full_uncond_1x_gru
fc exp_final_patchtst.json --real $CART --model patchtst --steps 760 --max_days 14 --synth $SYNTH_DIR/dts_14d_cond.npz --synth_ratio 1 --tag S_TSRTR_14d_cond_1x_patchtst
fc exp_final_patchtst.json --real $CART --model patchtst --steps 3040 --synth $SYNTH_DIR/dts_full_cond.npz --synth_ratio 1 --tag F_TSRTR_full_cond_1x_patchtst
fc exp_final_gru.json --real $CART --model gru --steps 760 --max_days 14 --synth $SYNTH_DIR/dts_14d_cond.npz --synth_ratio 1 --tag S_TSRTR_14d_cond_1x_gru
fc exp_final_gru.json --real $CART --model gru --steps 6080 --synth $SYNTH_DIR/dts_full_cond.npz --synth_ratio 1 --tag F6080_TSRTR_full_cond_1x_gru
fc exp_final_patchtst.json --real $CART --model patchtst --steps 760 --max_days 14 --synth $SYNTH_DIR/dgan_14d_uncond.npz --synth_ratio 1 --tag S_TSRTR_14d_dgan_1x_patchtst
fc exp_final_patchtst.json --real $CART --model patchtst --steps 3040 --synth $SYNTH_DIR/dgan_full_uncond.npz --synth_ratio 1 --tag F_TSRTR_full_dgan_1x_patchtst
fc exp_final_gru.json --real $CART --model gru --steps 760 --max_days 14 --synth $SYNTH_DIR/dgan_14d_uncond.npz --synth_ratio 1 --tag S_TSRTR_14d_dgan_1x_gru
fc exp_final_gru.json --real $CART --model gru --steps 6080 --synth $SYNTH_DIR/dgan_full_uncond.npz --synth_ratio 1 --tag F6080_TSRTR_full_dgan_1x_gru

# ---- Table 5: other conditions, PatchTST (real / conditional only / unconditional only)
fc exp_final_sites.json --real $SUMMER --model patchtst --steps 760 --max_days 14 --tag G760_TRTR_summer_14d_T_in
fc exp_final_sites.json --real $SUMMER --model patchtst --steps 760 --max_days 14 --synth $SYNTH_DIR/dts_summer_14d_cond.npz --synth_ratio 1 --no_real --tag G760_TSTR_summer_14d_cond_T_in
fc exp_final_sites.json --real $SUMMER --model patchtst --steps 760 --max_days 14 --synth $SYNTH_DIR/dts_summer_14d_uncond.npz --synth_ratio 1 --no_real --tag G760_TSTR_summer_14d_uncond_T_in
fc exp_final_sites.json --real $SUMMER --model patchtst --steps 3040 --tag G_TRTR_summer_full_T_in
fc exp_final_sites.json --real $SUMMER --model patchtst --steps 3040 --synth $SYNTH_DIR/dts_summer_cond.npz --synth_ratio 1 --no_real --tag G_TSTR_summer_full_cond_T_in
fc exp_final_sites.json --real $SUMMER --model patchtst --steps 3040 --synth $SYNTH_DIR/dts_summer_uncond.npz --synth_ratio 1 --no_real --tag G_TSTR_summer_full_uncond_T_in
fc exp_final_sites.json --real $NAVARRA --model patchtst --steps 760 --max_days 14 --tag G760_TRTR_navarra_14d_T_in
fc exp_final_sites.json --real $NAVARRA --model patchtst --steps 760 --max_days 14 --synth $SYNTH_DIR/dts_navarra_14d_cond.npz --synth_ratio 1 --no_real --tag G760_TSTR_navarra_14d_cond_T_in
fc exp_final_sites.json --real $NAVARRA --model patchtst --steps 760 --max_days 14 --synth $SYNTH_DIR/dts_navarra_14d_uncond.npz --synth_ratio 1 --no_real --tag G760_TSTR_navarra_14d_uncond_T_in
fc exp_final_sites.json --real $NAVARRA --model patchtst --steps 3040 --tag G_TRTR_navarra_full_T_in
fc exp_final_sites.json --real $NAVARRA --model patchtst --steps 3040 --synth $SYNTH_DIR/dts_navarra_cond.npz --synth_ratio 1 --no_real --tag G_TSTR_navarra_full_cond_T_in
fc exp_final_sites.json --real $NAVARRA --model patchtst --steps 3040 --synth $SYNTH_DIR/dts_navarra_uncond.npz --synth_ratio 1 --no_real --tag G_TSTR_navarra_full_uncond_T_in
fc exp_final_sites.json --real $NAVARRA --model patchtst --steps 760 --max_days 14 --target RH_in --tag G760_TRTR_navarra_14d_RH_in
fc exp_final_sites.json --real $NAVARRA --model patchtst --steps 760 --max_days 14 --target RH_in --synth $SYNTH_DIR/dts_navarra_14d_cond.npz --synth_ratio 1 --no_real --tag G760_TSTR_navarra_14d_cond_RH_in
fc exp_final_sites.json --real $NAVARRA --model patchtst --steps 760 --max_days 14 --target RH_in --synth $SYNTH_DIR/dts_navarra_14d_uncond.npz --synth_ratio 1 --no_real --tag G760_TSTR_navarra_14d_uncond_RH_in
fc exp_final_sites.json --real $NAVARRA --model patchtst --steps 3040 --target RH_in --tag G_TRTR_navarra_full_RH_in
fc exp_final_sites.json --real $NAVARRA --model patchtst --steps 3040 --target RH_in --synth $SYNTH_DIR/dts_navarra_cond.npz --synth_ratio 1 --no_real --tag G_TSTR_navarra_full_cond_RH_in
fc exp_final_sites.json --real $NAVARRA --model patchtst --steps 3040 --target RH_in --synth $SYNTH_DIR/dts_navarra_uncond.npz --synth_ratio 1 --no_real --tag G_TSTR_navarra_full_uncond_RH_in
fc exp_final_sites.json --real $ALAVA --model patchtst --steps 760 --max_days 14 --tag G760_TRTR_alava_14d_T_in
fc exp_final_sites.json --real $ALAVA --model patchtst --steps 760 --max_days 14 --synth $SYNTH_DIR/dts_alava_14d_cond.npz --synth_ratio 1 --no_real --tag G760_TSTR_alava_14d_cond_T_in
fc exp_final_sites.json --real $ALAVA --model patchtst --steps 760 --max_days 14 --synth $SYNTH_DIR/dts_alava_14d_uncond.npz --synth_ratio 1 --no_real --tag G760_TSTR_alava_14d_uncond_T_in
fc exp_final_sites.json --real $ALAVA --model patchtst --steps 3040 --tag G_TRTR_alava_full_T_in
fc exp_final_sites.json --real $ALAVA --model patchtst --steps 3040 --synth $SYNTH_DIR/dts_alava_cond.npz --synth_ratio 1 --no_real --tag G_TSTR_alava_full_cond_T_in
fc exp_final_sites.json --real $ALAVA --model patchtst --steps 3040 --synth $SYNTH_DIR/dts_alava_uncond.npz --synth_ratio 1 --no_real --tag G_TSTR_alava_full_uncond_T_in
fc exp_final_sites.json --real $ALAVA --model patchtst --steps 760 --max_days 14 --target RH_in --tag G760_TRTR_alava_14d_RH_in
fc exp_final_sites.json --real $ALAVA --model patchtst --steps 760 --max_days 14 --target RH_in --synth $SYNTH_DIR/dts_alava_14d_cond.npz --synth_ratio 1 --no_real --tag G760_TSTR_alava_14d_cond_RH_in
fc exp_final_sites.json --real $ALAVA --model patchtst --steps 760 --max_days 14 --target RH_in --synth $SYNTH_DIR/dts_alava_14d_uncond.npz --synth_ratio 1 --no_real --tag G760_TSTR_alava_14d_uncond_RH_in
fc exp_final_sites.json --real $ALAVA --model patchtst --steps 3040 --target RH_in --tag G_TRTR_alava_full_RH_in
fc exp_final_sites.json --real $ALAVA --model patchtst --steps 3040 --target RH_in --synth $SYNTH_DIR/dts_alava_cond.npz --synth_ratio 1 --no_real --tag G_TSTR_alava_full_cond_RH_in
fc exp_final_sites.json --real $ALAVA --model patchtst --steps 3040 --target RH_in --synth $SYNTH_DIR/dts_alava_uncond.npz --synth_ratio 1 --no_real --tag G_TSTR_alava_full_uncond_RH_in
echo "04_forecast done"
